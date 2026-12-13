"""DeepSeek API backend. Same extraction as the OpenRouter backend: thinking is switched off with
``thinking: {"type": "disabled"}`` and the top-k log-probs of the first generated token are mapped
onto the option letters.

The API reports token counts but not cost, so spend is computed here from ``prices`` (USD per
million tokens: cached input, uncached input, output) and checked against the cap.
"""

from __future__ import annotations

import math
import re
from concurrent.futures import ThreadPoolExecutor

from ..core.backends.base import Backend, Response
from ..core.prompt import OPTION_LETTERS, build_prompt
from ..core.registry import slug as _slug
from . import _common
from ._common import ANSWER_INSTRUCTION, ApiError, CostCapExceeded, CostTracker

URL = "https://api.deepseek.com/chat/completions"
MAX_TOP_LOGPROBS = 20
_CAP_RE = re.compile(r"top_logprobs.*?\[0,\s*(\d+)\]", re.IGNORECASE)


class DeepSeekBackend(Backend):
    def __init__(self, model: str, prices: tuple[float, float, float] = (0.0, 0.0, 0.0),
                 cost_cap: float | None = None, concurrency: int = 8):
        self.ds_model = model
        self.concurrency = max(1, concurrency)
        self.key = _common.load_key("deepseek")
        self.tracker = CostTracker(cap=cost_cap)
        self.in_hit, self.in_miss, self.out_price = prices
        self.top_logprobs = MAX_TOP_LOGPROBS
        self._n_api_err = 0
        self._capped = False
        self._topk_miss = 0
        self.max_ctx = None
        self.name = _slug(model)
        self._self_check()
        self.meta = {
            "open_source": False, "api": self.ds_model, "backend": "deepseek",
            "n_params": None, "variant": "instruct", "prompt_format": "chat",
            "answer_instruction": ANSWER_INSTRUCTION.strip(),
            "top_logprobs": self.top_logprobs, "reasoning_mode": "disable",
        }

    def _message_text(self, question: str, options: list[str]) -> str:
        return build_prompt(question, options, prefix="") + ANSWER_INSTRUCTION

    def _body(self, text: str, top_logprobs: int) -> dict:
        return {
            "model": self.ds_model, "messages": [{"role": "user", "content": text}],
            "max_tokens": 1, "temperature": 1.0,
            "logprobs": True, "top_logprobs": top_logprobs,
            "thinking": {"type": "disabled"},
        }

    def _cost(self, usage: dict) -> float:
        if not usage:
            return 0.0
        hit = usage.get("prompt_cache_hit_tokens")
        miss = usage.get("prompt_cache_miss_tokens")
        if miss is None:
            hit = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)
            miss = usage.get("prompt_tokens", 0) - hit
        ct = usage.get("completion_tokens", 0)
        return ((miss or 0) * self.in_miss + (hit or 0) * self.in_hit + ct * self.out_price) / 1e6

    def _call(self, body: dict) -> dict:
        j = _common.chat_completion(URL, self.key, body)
        self.tracker.add(self._cost(j.get("usage") or {}))
        return j

    def _self_check(self) -> None:
        """Check that log-probs come back with thinking off and that an option letter is among
        them; lower ``top_logprobs`` if the API rejects the requested value."""
        toy = self._message_text("What is 2 + 2?", ["3", "4", "5", "6"])
        top = self.top_logprobs
        for _ in range(5):
            try:
                j = self._call(self._body(toy, top))
            except ApiError as e:
                m = _CAP_RE.search(e.message)
                if m and int(m.group(1)) < top:
                    top = int(m.group(1))
                    continue
                raise RuntimeError(f"{self.ds_model}: self-check failed: {e.message}") from e
            lp = j["choices"][0].get("logprobs")
            if not lp or not lp.get("content"):
                raise RuntimeError(f"{self.ds_model}: no logprobs returned (thinking still on?)")
            tl = lp["content"][0].get("top_logprobs") or []
            if not any(_common._letter_of(e["token"], 4) is not None for e in tl):
                raise RuntimeError(f"{self.ds_model}: no option letter in the top-{top} tokens "
                                   f"{[t['token'] for t in tl[:5]]}")
            self.top_logprobs = top
            print(f"[self-check] {self.ds_model}: top_logprobs={top} thinking=disabled "
                  f"first token {tl[0]['token']!r}", flush=True)
            return
        raise RuntimeError(f"{self.ds_model}: self-check did not converge")

    def _extract_one(self, item) -> Response | None:
        K = item.n_options
        j = self._call(self._body(self._message_text(item.question, item.options), self.top_logprobs))
        lp = j["choices"][0].get("logprobs")
        if not lp or not lp.get("content"):
            self._n_api_err += 1
            return None
        tl = lp["content"][0].get("top_logprobs") or []
        opt, missing, top5, top1 = _common.topk_to_option_logprobs(tl, K)
        self._topk_miss += len(missing)
        finite = [k for k in range(K) if math.isfinite(opt[k])]
        mass = sum(math.exp(opt[k]) for k in finite)
        pred = max(finite, key=lambda k: opt[k]) if finite else -1
        return Response(
            option_logprobs=[round(opt[k], 4) if math.isfinite(opt[k]) else float("-inf")
                             for k in range(K)],
            answer=OPTION_LETTERS[item.gold_index],
            correct=bool(finite and pred == item.gold_index),
            letter_mass=round(mass, 4),
            top1_is_option=top1,
            availability="topk",
            top5=top5,
        )

    def extract(self, item) -> Response | None:
        if self._capped:
            return None
        try:
            return self._extract_one(item)
        except CostCapExceeded:
            self._capped = True
            return None
        except ApiError:
            self._n_api_err += 1
            return None

    def extract_many(self, items) -> list:
        start = self.tracker.spent
        with ThreadPoolExecutor(max_workers=self.concurrency) as ex:
            results = list(ex.map(self.extract, items))
        self.meta["cost_usd"] = round(self.tracker.spent - start, 6)
        if self._n_api_err:
            print(f"  [warn] {self._n_api_err} items failed after retries (left missing)", flush=True)
        if self._capped:
            print(f"  [warn] budget of ${self.tracker.cap} reached; the remaining items are left "
                  f"missing (delete the response file to run this benchmark again)", flush=True)
        return results
