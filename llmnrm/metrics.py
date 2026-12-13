"""Held-out response prediction: LLM-NRM and its ablations (the LLM-NRM rows of Table 1).

    python -m llmnrm.metrics --bank results/bank --out results/heldout.json

For each seed the observed (LLM, item) cells are split 80/20 at random, each model variant is fit
on the training cells and scored on the held-out ones. Reported: mean and standard deviation over
seeds.
"""

from __future__ import annotations

import argparse
import json

import numpy as np

from .data import Bank, split_cells
from .fit import fit

VARIANTS = {
    "LLM-NRM (full)": (),
    "w/o guessing fallback": ("fallback",),
    "w/o calibration sharpness": ("sharpness",),
    "w/o positional bias": ("position",),
    "NRM (soft channel)": ("fallback", "sharpness", "position"),
}
METRICS = ("acc", "ll", "brier", "option_acc", "option_ll")


def score(P: np.ndarray, bank: Bank, test: np.ndarray) -> dict:
    """Score predicted distributions P [N, J, K] on the ``test`` cells.

    Binary correctness channel: the predicted probability of the keyed option against whether the
    LLM's top choice is the key (accuracy at the best threshold over a quantile grid, log-loss,
    Brier score). Answer option channel: the predicted distribution against the LLM's top choice
    (top-1 accuracy, log-loss).
    """
    i, j = np.where(test & bank.observed)
    chosen = bank.choices()[i, j]
    y = (chosen == bank.gold[j]).astype(float)
    p_key = np.clip(P[i, j, bank.gold[j]], 1e-6, 1 - 1e-6)
    thresholds = np.quantile(p_key, np.linspace(0.02, 0.98, 49))
    return {
        "acc": float(max(((p_key >= t) == y).mean() for t in thresholds)),
        "ll": float(-(y * np.log(p_key) + (1 - y) * np.log(1 - p_key)).mean()),
        "brier": float(((p_key - y) ** 2).mean()),
        "option_acc": float((P[i, j].argmax(1) == chosen).mean()),
        "option_ll": float(-np.log(np.clip(P[i, j, chosen], 1e-6, None)).mean()),
    }


def main():
    ap = argparse.ArgumentParser(description="Held-out evaluation of LLM-NRM and its ablations.")
    ap.add_argument("--bank", default="results/bank")
    ap.add_argument("--out", default="results/heldout.json")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--lr", type=float, default=0.05)
    ap.add_argument("--bce-weight", type=float, default=2.0)
    ap.add_argument("--test-frac", type=float, default=0.2)
    a = ap.parse_args()

    bank = Bank.load(a.bank)
    print(f"{bank.shape[0]} LLMs x {bank.shape[1]} items, {int(bank.observed.sum())} observed cells")
    results = {name: [] for name in VARIANTS}
    for seed in range(a.seeds):
        train, test = split_cells(bank.observed, seed, a.test_frac)
        for name, ablate in VARIANTS.items():
            print(f"seed {seed}: {name}", flush=True)
            P, _ = fit(bank, train, steps=a.steps, lr=a.lr, seed=seed, bce_weight=a.bce_weight,
                       ablate=ablate)
            results[name].append(score(P, bank, test))
        with open(a.out, "w") as fh:
            json.dump(results, fh, indent=1)

    print(f"\n{'':28s}" + "".join(f"{m:>18s}" for m in METRICS))
    for name, rows in results.items():
        cells = [f"{np.mean([r[m] for r in rows]):.4f} ±{np.std([r[m] for r in rows]):.4f}"
                 for m in METRICS]
        print(f"{name:28s}" + "".join(f"{c:>18s}" for c in cells))


if __name__ == "__main__":
    main()
