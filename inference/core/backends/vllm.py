"""vLLM backend for models that need several GPUs: tensor-parallel, with continuous batching over
the whole benchmark.

vLLM is used as a forward engine only. Prompts are built and tokenized by ``core/prompt.py`` and
passed as token ids, so templating, the answer prefix and letter resolution are identical to the HF
backend. Log-probs come back top-k (the values are exact full-vocabulary log-softmax); after the
``(`` prefix the option letters sit at the top, and ``_topk_miss`` counts the options whose token
forms all fell outside the top-k. Temperature is 1.0 so the reported log-probs are the model's own
distribution; the sampled token is never read.
"""

from __future__ import annotations

import math
import os

import numpy as np

from ..prompt import (DEFAULT_PREFIX, OPTION_LETTERS, build_input_ids, letter_token_ids,
                      resolution_self_check)
from ..registry import slug as _slug
from .base import Backend, Response
from .hf import _resolve_trust_remote_code

LOGPROBS_TOPK = 20
MAX_LOGPROBS = 64
MAX_MODEL_LEN = 8192        # MCQ prompts are short; this caps the KV cache
GPU_MEM_UTIL = 0.9


def _default_tp() -> int:
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
    if cvd:
        return len([x for x in cvd.split(",") if x.strip() != ""])
    return 1


class VLLMBackend(Backend):
    def __init__(self, path: str, variant: str = "base", architecture: str | None = None,
                 prefix: str = DEFAULT_PREFIX, dtype: str = "bfloat16", tp: int | None = None,
                 trust_remote_code: bool = True):
        from transformers import AutoConfig, AutoTokenizer
        from vllm import LLM

        self.path = path
        self.prefix = prefix
        self.variant = variant
        tp = tp or _default_tp()
        trc = _resolve_trust_remote_code(path, trust_remote_code)
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trc)
        self.tok.clean_up_tokenization_spaces = False

        tmpl = getattr(self.tok, "chat_template", None)
        self.use_chat = variant in ("instruct", "reasoning") and tmpl is not None
        self.close_think = variant == "reasoning" and self.use_chat
        if variant in ("instruct", "reasoning") and tmpl is None:
            print(f"[warn] {_slug(path)}: variant={variant} but no chat template; using raw prompt",
                  flush=True)

        # vLLM refuses to start if max_model_len exceeds the model's own limit
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=trc)
        native = (getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "n_positions", None)
                  or getattr(cfg, "max_seq_len", None))
        max_len = min(MAX_MODEL_LEN, int(native)) if native else MAX_MODEL_LEN

        # enforce_eager: a single one-token forward gains little from CUDA graphs, and startup is
        # faster. flashinfer still JIT-compiles its kernels, so nvcc must be on PATH.
        self.llm = LLM(model=path, tensor_parallel_size=tp, dtype=dtype,
                       gpu_memory_utilization=GPU_MEM_UTIL, max_model_len=max_len,
                       max_logprobs=MAX_LOGPROBS, trust_remote_code=trc, enforce_eager=True)
        self.max_ctx = max_len

        V = len(self.tok)
        ids_by_letter = letter_token_ids(self.tok)
        resolution_self_check(self.tok, ids_by_letter, self.use_chat, prefix,
                              close_think=self.close_think)
        self.letter_lists = {L: sorted(t for t in s if t < V) for L, s in ids_by_letter.items()}

        self._topk_miss = 0
        self.name = _slug(path)
        self.meta = {
            "open_source": True, "path": path, "backend": "vllm", "n_params": None,
            "variant": variant, "prompt_format": "chat" if self.use_chat else "raw",
            "architecture": architecture, "prefix": prefix, "dtype": dtype,
            "tp": tp, "logprobs_topk": LOGPROBS_TOPK,
        }

    def extract_many(self, items) -> list:
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=1, temperature=1.0, logprobs=LOGPROBS_TOPK)
        results: list = [None] * len(items)
        batch_ids, batch_pos = [], []
        for i, it in enumerate(items):
            ids, _, _ = build_input_ids(self.tok, it.question, it.options, self.prefix,
                                        self.use_chat, self.close_think)
            if self.max_ctx is not None and len(ids) > self.max_ctx:
                continue
            batch_ids.append(ids)
            batch_pos.append(i)
        self._topk_miss = 0
        if not batch_ids:
            return results
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in batch_ids], sp)
        for out, i in zip(outs, batch_pos):     # generate() preserves input order
            results[i] = self._to_response(items[i], out)
        return results

    def extract(self, item) -> Response | None:
        return self.extract_many([item])[0]

    def _to_response(self, item, out) -> Response:
        K = item.n_options
        step = out.outputs[0].logprobs[0]       # {token_id: Logprob} after the "(" prefix
        tid_lp = {int(tid): lo.logprob for tid, lo in step.items()}

        opt_lp = np.full(K, -math.inf, dtype=np.float64)
        unresolved: list[int] = []
        item_opt_ids: set[int] = set()
        for k in range(K):
            tids = self.letter_lists[OPTION_LETTERS[k]]
            if not tids:
                unresolved.append(k)
                continue
            item_opt_ids.update(tids)
            present = [tid_lp[t] for t in tids if t in tid_lp]
            if present:
                m = max(present)
                opt_lp[k] = m + math.log(sum(math.exp(x - m) for x in present))
            else:
                self._topk_miss += 1

        finite = np.isfinite(opt_lp)
        letter_mass = float(np.exp(opt_lp[finite]).sum()) if finite.any() else 0.0
        pred = int(np.argmax(np.where(finite, opt_lp, -np.inf)))

        ranked = sorted(tid_lp.items(), key=lambda kv: kv[1], reverse=True)
        top5 = [[self.tok.decode([tid]), round(float(v), 4)] for tid, v in ranked[:5]]
        g1 = ranked[0][0] if ranked else -1

        return Response(
            option_logprobs=[round(float(x), 4) if math.isfinite(x) else float("-inf") for x in opt_lp],
            answer=OPTION_LETTERS[item.gold_index],
            correct=bool(finite.any() and pred == item.gold_index),
            letter_mass=round(letter_mass, 4),
            top1_is_option=g1 in item_opt_ids,
            availability="topk",
            top5=top5,
            unresolved=unresolved,
        )

    def close(self) -> None:
        del self.llm
