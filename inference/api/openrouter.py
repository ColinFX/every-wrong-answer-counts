"""OpenRouter backend. Reads the top-k log-probs of the first generated token and maps every token
that strips to a bare option letter onto that option.

Whether log-probs are returned, how many (``top_logprobs`` is capped at 5 by some providers), and
whether reasoning can be switched off all depend on the model and the upstream provider. The
startup self-check finds the working settings on a toy question and refuses models that return no
usable log-probs.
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

URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_TOP_LOGPROBS = 20
_CAP_RE = re.compile(r"top_logprobs.*?\[0,\s*(\d+)\]", re.IGNORECASE)


class OpenRouterBackend(Backend):
    def __init__(self, model: str, reasoning: str = "disable", cost_cap: float | None = None,
                 concurrency: int = 8, provider_order: list[str] | None = None):
        """``model`` is an OpenRouter ``vendor/model`` slug. ``reasoning``: "disable" sends
        ``reasoning: {enabled: false}``; "omit" sends nothing (models without a reasoning mode)."""
        self.or_model = model
        self.reasoning_mode = reasoning
        self.concurrency = max(1, concurrency)
        self.provider_order = provider_order
        self.key = _common.load_key("openrouter")
        self.tracker = CostTracker(cap=cost_cap)
        self.top_logprobs = MAX_TOP_LOGPROBS
        self._n_api_err = 0
        self._capped = False
        self._topk_miss = 0
        self.max_ctx = None
        self.name = _slug(model)
        self._self_check()
        self.meta = {
            "open_source": False, "api": self.or_model, "backend": "openrouter",
            "n_params": None, "variant": "instruct", "prompt_format": "chat",
            "answer_instruction": ANSWER_INSTRUCTION.strip(),
            "top_logprobs": self.top_logprobs, "reasoning_mode": self.reasoning_mode,
            "provider_order": self.provider_order,
        }

    def _message_text(self, question: str, options: list[str]) -> str:
        return build_prompt(question, options, prefix="") + ANSWER_INSTRUCTION

    def _body(self, text: str, top_logprobs: int) -> dict:
        # require_parameters routes only to providers that support log-probs; an explicit order
        # pins the request to the listed providers
        provider = {"require_parameters": True}
        if self.provider_order:
            provider.update(order=self.provider_order, allow_fallbacks=False)
        body = {
            "model": self.or_model, "messages": [{"role": "user", "content": text}],
            "max_tokens": 1, "temperature": 1.0,
            "logprobs": True, "top_logprobs": top_logprobs,
            "provider": provider, "usage": {"include": True},
        }
        if self.reasoning_mode == "disable":
            body["reasoning"] = {"enabled": False}
        return body

    def _self_check(self) -> None:
        toy = self._message_text("What is 2 + 2?", ["3", "4", "5", "6"])
        top = self.top_logprobs
        for _ in range(5):
            try:
                j = _common.chat_completion(URL, self.key, self._body(toy, top), self.tracker)
            except ApiError as e:
                m = _CAP_RE.search(e.message)
                if m and int(m.group(1)) < top:
                    top = int(m.group(1))
                    continue
                if "reasoning is mandatory" in e.message.lower():
                    raise RuntimeError(f"{self.or_model}: reasoning cannot be disabled, so the "
                                       f"answer is not the first generated token") from e
                if e.status == 404 and self.reasoning_mode == "disable":
                    self.reasoning_mode = "omit"
                    continue
                raise RuntimeError(f"{self.or_model}: self-check failed: {e.message}") from e
            lp = j["choices"][0].get("logprobs")
            if not lp or not lp.get("content"):
                raise RuntimeError(f"{self.or_model}: provider returned no logprobs")
            tl = lp["content"][0].get("top_logprobs") or []
            if not any(_common._letter_of(e["token"], 4) is not None for e in tl):
                raise RuntimeError(f"{self.or_model}: no option letter in the top-{top} tokens "
                                   f"{[t['token'] for t in tl[:5]]}")
            self.top_logprobs = top
            print(f"[self-check] {self.or_model}: top_logprobs={top} reasoning={self.reasoning_mode} "
                  f"first token {tl[0]['token']!r}", flush=True)
            return
        raise RuntimeError(f"{self.or_model}: self-check did not converge")

    def _extract_one(self, item) -> Response | None:
        K = item.n_options
        j = _common.chat_completion(URL, self.key, self._body(self._message_text(item.question,
                                    item.options), self.top_logprobs), self.tracker)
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
