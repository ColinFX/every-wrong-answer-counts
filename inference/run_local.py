"""Run a list of open-weights models on the local GPUs, one subprocess per model so GPU memory is
released between models. A model whose weights fit one GPU (``vram_gb <= --single-gpu-max-gb``)
takes one GPU, and several such models run side by side; a larger model takes all GPUs. Restarting
skips finished models and benchmarks.

    python -m inference.run_local --models-csv my_models.csv --gpus 0,1
    python -m inference.run_local --models-csv my_models.csv --dry-run

The CSV format is described in ``core/registry.py``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .core.datasets import BENCHMARKS
from .core.registry import load_models

REPO = Path(__file__).resolve().parents[1]


def model_done(out: Path, slug: str) -> bool:
    return all((out / b / "responses" / f"{slug}.json").exists() for b in BENCHMARKS)


def main():
    ap = argparse.ArgumentParser(description="Run a list of models over the benchmarks.")
    ap.add_argument("--models-csv", required=True)
    ap.add_argument("--gpus", default="0", help="comma-list of GPU ids")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--single-gpu-max-gb", type=float, default=45.0,
                    help="models up to this vram_gb run on one GPU; larger ones use all of --gpus")
    ap.add_argument("--families", default=None, help="comma-list family filter")
    ap.add_argument("--exclude-arch", default=None, help="comma-list of architectures to skip")
    ap.add_argument("--max-items", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    gpus = a.gpus.split(",")
    out = Path(a.out)
    models = load_models(a.models_csv)
    if a.families:
        fam = set(a.families.split(","))
        models = [m for m in models if m.family in fam]
    if a.exclude_arch:
        skip = {s.strip().lower() for s in a.exclude_arch.split(",")}
        models = [m for m in models if m.architecture.lower() not in skip]

    def n_gpus(m):
        return 1 if m.vram_gb <= a.single_gpu_max_gb else len(gpus)

    pending = [m for m in models if not model_done(out, m.slug)]
    print(f"{len(models)} models, {len(pending)} pending, gpus={gpus}", flush=True)
    if a.dry_run:
        for m in pending:
            print(f"  {m.slug:42s} {m.vram_gb:6.1f}GB  {m.variant:9s} -> {n_gpus(m)} gpu(s)")
        return

    (out / "logs").mkdir(parents=True, exist_ok=True)
    state_f = out / "run_state.json"
    state = json.loads(state_f.read_text()) if state_f.exists() else {}
    free = list(gpus)
    running: list[tuple] = []                           # (proc, slug, gpus_used, t0)
    queue = sorted(pending, key=lambda m: m.vram_gb)    # small models first

    def launch(m):
        use = [free.pop() for _ in range(n_gpus(m))]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": ",".join(use), "PYTHONPATH": str(REPO)}
        cmd = [sys.executable, "-m", "inference.core.worker", "--model", m.name,
               "--out", str(out.resolve()), "--variant", m.variant, "--arch", m.architecture,
               "--device", "cuda:0" if len(use) == 1 else "auto"]
        if a.max_items:
            cmd += ["--max-items", str(a.max_items)]
        log = (out / "logs" / f"{m.slug}.log").open("w")
        p = subprocess.Popen(cmd, env=env, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT)
        running.append((p, m.slug, use, time.time()))
        print(f"  launch {m.slug} on gpu {use}", flush=True)

    while queue or running:
        for t in list(running):
            p, slug, use, t0 = t
            if p.poll() is not None:
                running.remove(t)
                free.extend(use)
                state[slug] = {"returncode": p.returncode, "wall_s": round(time.time() - t0, 1)}
                state_f.write_text(json.dumps(state, indent=2))
                print(f"  done   {slug} rc={p.returncode} ({state[slug]['wall_s']}s)", flush=True)
        i = 0
        while i < len(queue):
            if len(free) >= n_gpus(queue[i]):
                launch(queue.pop(i))
            else:
                i += 1
        time.sleep(2)
    print(f"all done -> {state_f}", flush=True)


if __name__ == "__main__":
    main()
