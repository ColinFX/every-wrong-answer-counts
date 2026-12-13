"""Download model weights from the Hugging Face hub into ``$MODELS_DIR`` (default ``models/``),
one folder per model. Rerunning skips complete models and resumes partial ones. Gated repos need
``HF_TOKEN`` and an accepted license; they are reported and skipped otherwise.

    python -m inference.download_models --models-csv my_models.csv
    python -m inference.download_models --model <repo_id>
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

try:            # optional: parallel chunked downloads
    import hf_transfer  # noqa: F401
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"
except ImportError:
    pass

from .core.registry import MODELS_DIR, load_models

MIN_FREE_GB = 30
# weight formats transformers does not need
IGNORE = ["original/*", "*.gguf", "*.pth", "*.onnx", "*.msgpack", "*.h5", "*.tflite"]


def is_complete(d: Path) -> bool:
    """config.json plus every weight shard listed in the index, and no partial files."""
    if not (d / "config.json").exists() or any(d.rglob("*.incomplete")):
        return False
    idxf = (list(d.glob("model.safetensors.index.json")) or list(d.glob("model*.safetensors.index.json"))
            or list(d.glob("*.safetensors.index.json")) or list(d.glob("pytorch_model.bin.index.json")))
    if idxf:
        need = set(json.load(idxf[0].open()).get("weight_map", {}).values())
        have = {p.name for p in d.glob("*.safetensors")} | {p.name for p in d.glob("*.bin")}
        return need <= have
    return any(d.glob("*.safetensors")) or any(d.glob("*.bin"))


def download(repo: str, dst: Path, token: str | None) -> None:
    from huggingface_hub import HfApi, snapshot_download
    files = [s.rfilename for s in HfApi().model_info(repo, token=token).siblings]
    ignore = list(IGNORE)
    if any(f.endswith(".safetensors") for f in files):
        ignore += ["*.bin", "*.pt"]
    # some repos ship a second, consolidated copy of the weights next to the standard shards
    if any((f.startswith("model-") and f.endswith(".safetensors")) or f == "model.safetensors"
           for f in files):
        ignore += ["consolidated*.safetensors", "consolidated*.pt"]
    snapshot_download(repo, local_dir=str(dst), token=token, ignore_patterns=ignore, max_workers=8)


def main() -> None:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--models-csv", help="model list (see core/registry.py)")
    g.add_argument("--model", metavar="REPO_ID", help="a single HF repo id")
    args = ap.parse_args()

    from huggingface_hub import auth_check
    from huggingface_hub.utils import GatedRepoError

    token = os.environ.get("HF_TOKEN")
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    repos = [args.model] if args.model else [m.name for m in load_models(args.models_csv)]
    for i, repo in enumerate(repos, 1):
        dst = MODELS_DIR / repo.split("/")[-1]
        tag = f"[{i}/{len(repos)}] {repo}"
        if is_complete(dst):
            print(f"  skip (done) {tag}", flush=True)
            continue
        try:
            auth_check(repo, token=token)
        except GatedRepoError:
            print(f"  gated       {tag}: accept the license on huggingface.co and set HF_TOKEN", flush=True)
            continue
        free = shutil.disk_usage(MODELS_DIR).free / 1e9
        if free < MIN_FREE_GB:
            print(f"  stop: only {free:.0f} GB free on {MODELS_DIR}", flush=True)
            break
        print(f"  download    {tag}", flush=True)
        try:
            download(repo, dst, token)
        except Exception as e:
            print(f"    failed: {type(e).__name__} {e}", flush=True)


if __name__ == "__main__":
    main()
