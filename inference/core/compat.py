"""Shims for symbols that transformers 5.0 removed but third-party model code still imports.
Each one is a no-op when the symbol exists, and all are applied on import.

  * ``mamba_ssm`` imports the old per-strategy generation output classes. Without the alias the
    import fails and state-space models fall back to a much slower pure-PyTorch scan.
  * some remote-code models import ``is_torch_fx_available``.
  * some remote-code models call ``DynamicCache.from_legacy_cache`` / ``to_legacy_cache``.
"""

from __future__ import annotations


def apply() -> None:
    try:
        import transformers.generation as g
        unified = getattr(g, "GenerateDecoderOnlyOutput", None)
        if unified is not None:
            for name in ("GreedySearchDecoderOnlyOutput", "SampleDecoderOnlyOutput",
                         "ContrastiveSearchDecoderOnlyOutput"):
                if not hasattr(g, name):
                    setattr(g, name, unified)
    except Exception:
        pass

    try:
        import torch.fx  # noqa: F401

        def _is_torch_fx_available() -> bool:
            return True

        import transformers.utils.import_utils as iu
        if not hasattr(iu, "is_torch_fx_available"):
            iu.is_torch_fx_available = _is_torch_fx_available
        import transformers.utils as u
        if not hasattr(u, "is_torch_fx_available"):
            u.is_torch_fx_available = _is_torch_fx_available
    except Exception:
        pass

    try:
        from transformers.cache_utils import DynamicCache
        if not hasattr(DynamicCache, "from_legacy_cache"):
            @classmethod
            def from_legacy_cache(cls, past_key_values=None):
                cache = cls()
                if past_key_values is not None:
                    for layer_idx, (k, v) in enumerate(past_key_values):
                        cache.update(k, v, layer_idx)
                return cache

            DynamicCache.from_legacy_cache = from_legacy_cache
        if not hasattr(DynamicCache, "to_legacy_cache"):
            def to_legacy_cache(self):
                out = []
                layers = getattr(self, "layers", None)
                if layers is not None:
                    for lyr in layers:
                        out.append((getattr(lyr, "keys", None), getattr(lyr, "values", None)))
                else:
                    for k, v in zip(getattr(self, "key_cache", []), getattr(self, "value_cache", [])):
                        out.append((k, v))
                return tuple(out)

            DynamicCache.to_legacy_cache = to_legacy_cache
    except Exception:
        pass


apply()
