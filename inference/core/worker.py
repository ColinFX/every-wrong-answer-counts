"""Run one open-weights model over the prepared benchmarks. The model is loaded once and looped
over the requested benchmarks; finished benchmarks are skipped on restart.

    python -m inference.core.worker --model <repo_id> --variant instruct
    python -m inference.core.worker --model <repo_id> --variant base --benchmarks mmlu_pro --device cuda:1
    python -m inference.core.worker --model <repo_id> --variant instruct --backend vllm --tp 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

from . import compat  # noqa: F401  (applies the transformers shims before any model loads)
from .datasets import BENCHMARKS
from .prompt import DEFAULT_PREFIX
from .registry import MODELS_DIR
from .runner import run_one


def resolve_model_path(model: str) -> str:
    """An existing local path wins; otherwise weights staged by ``download_models`` under
    ``$MODELS_DIR/<basename>``; otherwise the repo id itself (HF cache / download)."""
    p = Path(model)
    if p.is_dir() and (p / "config.json").exists():
        return model
    cand = MODELS_DIR / model.split("/")[-1]
    if (cand / "config.json").exists():
        return str(cand)
    return model


def make_backend(model: str, variant: str, architecture: str | None, prefix: str, device: str,
                 dtype: str, backend: str = "hf", tp: int | None = None):
    path = resolve_model_path(model)
    if backend == "vllm":
        from .backends.vllm import VLLMBackend
        return VLLMBackend(path, variant=variant, architecture=architecture, prefix=prefix,
                           dtype=dtype, tp=tp)
    from .backends.hf import HFBackend
    return HFBackend(path, variant=variant, architecture=architecture,
                     prefix=prefix, device=device, dtype=dtype)


def main():
    ap = argparse.ArgumentParser(description="Run one open-weights model over the benchmarks.")
    ap.add_argument("--model", required=True, help="HF repo id or path to local weights")
    ap.add_argument("--variant", default="base", choices=["base", "instruct", "reasoning"],
                    help="base: raw prompt; instruct/reasoning: chat template")
    ap.add_argument("--arch", default=None, help="architecture hint (e.g. rwkv)")
    ap.add_argument("--benchmarks", default="all", help="'all' or a comma-list of benchmark names")
    ap.add_argument("--out", default="runs", help="output directory")
    ap.add_argument("--prefix", default=DEFAULT_PREFIX)
    ap.add_argument("--device", default="cuda:0", help="cuda:N, or 'auto' to spread over all GPUs")
    ap.add_argument("--backend", default="hf", choices=["hf", "vllm"],
                    help="hf: full-vocabulary log-probs, one forward per item; "
                         "vllm: tensor-parallel with batching, top-k log-probs")
    ap.add_argument("--tp", type=int, default=None,
                    help="vLLM tensor_parallel_size (default: all visible GPUs)")
    ap.add_argument("--dtype", default="bfloat16")
    ap.add_argument("--max-items", type=int, default=None, help="cap items per benchmark")
    a = ap.parse_args()

    benches = list(BENCHMARKS) if a.benchmarks == "all" else a.benchmarks.split(",")
    bad = [b for b in benches if b not in BENCHMARKS]
    if bad:
        ap.error(f"unknown benchmarks {bad}; known: {list(BENCHMARKS)}")

    be = make_backend(a.model, a.variant, a.arch, a.prefix, a.device, a.dtype,
                      backend=a.backend, tp=a.tp)
    print(f"[run] {be.name} variant={a.variant} fmt={be.meta['prompt_format']} backend={a.backend} "
          f"-> {benches}", flush=True)
    for bench in benches:
        status, res = run_one(be, bench, Path(a.out), a.max_items)
        if status == "skip":
            print(f"  {bench:14s} skip (exists)", flush=True)
        else:
            print(f"  {bench:14s} acc={res['accuracy']:.3f} mass={res['mean_letter_mass']:.3f} "
                  f"n={res['n_items']} {res['wall_s']:.0f}s", flush=True)
    be.close()


if __name__ == "__main__":
    main()
