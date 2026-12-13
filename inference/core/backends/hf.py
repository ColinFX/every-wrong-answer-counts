"""Hugging Face transformers backend: one forward per item, full-vocabulary next-token
log-softmax read at the ``(`` of the answer prefix."""

from __future__ import annotations

import math

import numpy as np

from ..prompt import (DEFAULT_PREFIX, OPTION_LETTERS, build_chat_text, build_input_ids,
                      letter_token_ids, resolution_self_check)
from ..registry import slug as _slug
from .base import Backend, Response


def _resolve_trust_remote_code(path: str, requested: bool) -> bool:
    """Prefer the native transformers class over a checkpoint's bundled modeling code, which often
    imports internals that newer transformers releases have removed. Remote code is used only for
    architectures transformers does not implement."""
    if not requested:
        return False
    try:
        from transformers import AutoConfig
        from transformers.models.auto.modeling_auto import MODEL_FOR_CAUSAL_LM_MAPPING_NAMES as M
        cfg = AutoConfig.from_pretrained(path, trust_remote_code=False)
        if getattr(cfg, "model_type", None) in M:
            return False
    except Exception:
        pass
    return True


class HFBackend(Backend):
    def __init__(self, path: str, variant: str = "base", architecture: str | None = None,
                 prefix: str = DEFAULT_PREFIX, dtype: str = "bfloat16",
                 device: str = "cuda:0", trust_remote_code: bool = True):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

        self.path = path
        self.prefix = prefix
        self.variant = variant
        self.torch = torch
        trc = _resolve_trust_remote_code(path, trust_remote_code)
        try:
            self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=trc)
        except (ValueError, OSError):
            # OpenELM ships no tokenizer; its model card specifies the Llama-2 one
            if "openelm" in _slug(path):
                self.tok = AutoTokenizer.from_pretrained("NousResearch/Llama-2-7b-hf")
            else:
                raise
        self.tok.clean_up_tokenization_spaces = False

        # the from_pretrained dtype kwarg was renamed in transformers 5.0
        dtype_kw = "dtype" if int(transformers.__version__.split(".")[0]) >= 5 else "torch_dtype"
        kw = {dtype_kw: getattr(torch, dtype), "trust_remote_code": trc, "low_cpu_mem_usage": True}
        if (architecture or "").lower() == "rwkv":
            try:
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
            except ImportError:
                print("[warn] bitsandbytes unavailable; loading rwkv in full precision", flush=True)

        def _from_pretrained(auto_cls):
            if device == "auto":
                return auto_cls.from_pretrained(path, device_map="auto", **kw).eval()
            return auto_cls.from_pretrained(path, **kw).to(device).eval()
        try:
            self.model = _from_pretrained(AutoModelForCausalLM)
        except ValueError:
            # vision-language configs are not registered for AutoModelForCausalLM; load the full
            # model and use it text-only
            self.model = _from_pretrained(AutoModelForImageTextToText)
        self.model.requires_grad_(False)
        self.dev = next(self.model.parameters()).device

        # context limit of position-based models (None for state-space models). Items with a longer
        # prompt are left missing rather than scored on degraded logits.
        cfg = self.model.config
        cfg = cfg.get_text_config() if hasattr(cfg, "get_text_config") else cfg
        self.max_ctx = (getattr(cfg, "max_position_embeddings", None)
                        or getattr(cfg, "n_positions", None) or getattr(cfg, "max_seq_len", None))

        tmpl = getattr(self.tok, "chat_template", None)
        self.use_chat = variant in ("instruct", "reasoning") and tmpl is not None
        self.close_think = variant == "reasoning" and self.use_chat
        if variant in ("instruct", "reasoning") and tmpl is None:
            print(f"[warn] {_slug(path)}: variant={variant} but no chat template; using raw prompt",
                  flush=True)

        V = int(getattr(cfg, "vocab_size", 0)) or len(self.tok)
        ids_by_letter = letter_token_ids(self.tok)
        resolution_self_check(self.tok, ids_by_letter, self.use_chat, prefix,
                              close_think=self.close_think)
        self.letter_lists = {L: sorted(t for t in s if t < V) for L, s in ids_by_letter.items()}

        self.name = _slug(path)
        self.meta = {
            "open_source": True, "path": path, "backend": "hf",
            "n_params": int(sum(p.numel() for p in self.model.parameters())),
            "variant": variant, "prompt_format": "chat" if self.use_chat else "raw",
            "architecture": architecture, "prefix": prefix, "dtype": dtype,
        }

        self.strip_gemma4_thought = True
        if self.use_chat and build_chat_text(self.tok, "x", self.close_think,
                                             strip_gemma4_thought=False).rstrip().endswith(
                                                 "<|channel>thought\n<channel|>"):
            self._probe_gemma4_thought()

    def _probe_gemma4_thought(self) -> None:
        """Keep or drop the empty Gemma-4 thought channel, whichever puts more mass on the option
        letters over a few real items."""
        torch = self.torch
        from ..datasets import load_prepared
        try:
            probe = load_prepared("mmlu_pro")[:4]
        except Exception:
            return

        def mean_mass(strip: bool) -> float:
            tot = 0.0
            for it in probe:
                ids, _, _ = build_input_ids(self.tok, it.question, it.options, self.prefix,
                                            self.use_chat, self.close_think, strip_gemma4_thought=strip)
                with torch.no_grad():
                    lp = torch.log_softmax(
                        self.model(torch.tensor([ids], device=self.dev)).logits[0, -1].float(), -1)
                tot += sum(float(torch.exp(torch.logsumexp(lp[self.letter_lists[OPTION_LETTERS[k]]], 0)))
                           for k in range(it.n_options) if self.letter_lists[OPTION_LETTERS[k]])
            return tot / max(len(probe), 1)

        ms_strip, ms_keep = mean_mass(True), mean_mass(False)
        self.strip_gemma4_thought = ms_strip >= ms_keep
        print(f"[info] {self.name}: thought-channel probe strip={ms_strip:.3f} keep={ms_keep:.3f} "
              f"-> strip={self.strip_gemma4_thought}", flush=True)

    def extract(self, item) -> Response | None:
        torch = self.torch
        K = item.n_options
        ids, _, _ = build_input_ids(self.tok, item.question, item.options, self.prefix,
                                    self.use_chat, self.close_think,
                                    strip_gemma4_thought=self.strip_gemma4_thought)
        if self.max_ctx is not None and len(ids) > self.max_ctx:
            return None
        with torch.no_grad():
            logits = self.model(torch.tensor([ids], device=self.dev)).logits[0, -1].float()
        lp = torch.log_softmax(logits, -1)

        opt_lp = np.full(K, -math.inf, dtype=np.float64)
        unresolved: list[int] = []
        item_opt_ids: set[int] = set()
        for k in range(K):
            tids = self.letter_lists[OPTION_LETTERS[k]]
            if tids:
                opt_lp[k] = float(torch.logsumexp(lp[tids], 0).item())
                item_opt_ids.update(tids)
            else:
                unresolved.append(k)

        finite = np.isfinite(opt_lp)
        letter_mass = float(np.exp(opt_lp[finite]).sum()) if finite.any() else 0.0
        pred = int(np.argmax(np.where(finite, opt_lp, -np.inf)))

        top = torch.topk(lp, 5)
        top5 = [[self.tok.decode([int(i)]), round(float(v), 4)]
                for v, i in zip(top.values.tolist(), top.indices.tolist())]

        return Response(
            option_logprobs=[round(float(x), 4) if math.isfinite(x) else float("-inf") for x in opt_lp],
            answer=OPTION_LETTERS[item.gold_index],
            correct=bool(finite.any() and pred == item.gold_index),
            letter_mass=round(letter_mass, 4),
            top1_is_option=int(top.indices[0].item()) in item_opt_ids,
            availability="full",
            top5=top5,
            unresolved=unresolved,
        )

    def close(self) -> None:
        del self.model
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()
