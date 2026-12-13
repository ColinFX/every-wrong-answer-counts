"""Model list for the local runner: a CSV you write, one row per model.

Columns:
    repo_id        Hugging Face repo id, or a path to local weights
    variant        base | instruct | reasoning (base -> raw prompt, otherwise chat template)
    vram_gb        optional, size of the bf16 weights; decides one GPU vs all GPUs
    architecture   optional hint passed to the worker (e.g. rwkv)
    family         optional label, only used by ``run_local --families``
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from pathlib import Path

VARIANTS = ("base", "instruct", "reasoning")
# where download_models stages weights, one folder per model
MODELS_DIR = Path(os.environ.get("MODELS_DIR", Path(__file__).resolve().parents[2] / "models"))


def slug(name: str) -> str:
    """Filesystem-safe model key, used for responses/<slug>.json."""
    return name.rstrip("/").split("/")[-1].lower().replace("-", "_").replace(".", "_")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    slug: str
    variant: str = "base"
    vram_gb: float = 0.0
    architecture: str = ""
    family: str = ""


def load_models(path) -> list[ModelSpec]:
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            variant = (r.get("variant") or "").strip().lower()
            out.append(ModelSpec(
                name=r["repo_id"].strip(), slug=slug(r["repo_id"].strip()),
                variant=variant if variant in VARIANTS else "base",
                vram_gb=float(r.get("vram_gb") or 0.0),
                architecture=(r.get("architecture") or "").strip(),
                family=(r.get("family") or "").strip()))
    return out
