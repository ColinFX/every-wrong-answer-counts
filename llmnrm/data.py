"""Response bank: the option log-probabilities of every LLM on every item.

The bank is built once from the inference outputs and then read by fitting and evaluation:

    python -m llmnrm.data --runs runs --out results/bank
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ITEMS_DIR = Path(__file__).resolve().parents[1] / "data" / "benchmarks"
LOGP_FLOOR = -50.0      # replaces -inf (an option whose letter had no token or fell outside the top-k)


@dataclass
class Bank:
    logp: np.ndarray            # [N, J, K] float32 option log-probs; NaN where unobserved or padded
    gold: np.ndarray            # [J] index of the keyed option
    valid: np.ndarray           # [J, K] the real options of each item (items have 2 to K options)
    observed: np.ndarray        # [N, J] the LLM answered the item
    models: list[str]
    items: list[str]
    benchmarks: list[str]       # [J] benchmark each item comes from

    @property
    def shape(self) -> tuple[int, int, int]:
        return self.logp.shape

    def probs(self) -> np.ndarray:
        """Observed option distributions [N, J, K]: the log-probs renormalized over each item's
        options. Unobserved cells hold 1/K; they are masked out wherever this is used."""
        seen = self.observed[:, :, None] & self.valid[None]
        z = np.where(seen, self.logp, -np.inf).astype(np.float64)
        z = np.where(np.isfinite(z).any(axis=2, keepdims=True), z, 0.0)
        z = z - z.max(axis=2, keepdims=True)
        p = np.exp(z)
        p = p / p.sum(axis=2, keepdims=True)
        return np.where(self.observed[:, :, None], p, 1.0 / self.shape[2]).astype(np.float32)

    def choices(self) -> np.ndarray:
        """The option each LLM gives the highest probability, [N, J]."""
        return np.where(np.isnan(self.logp), -np.inf, self.logp).argmax(2)

    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path.with_suffix(".npz"), logp=self.logp, gold=self.gold,
                            valid=self.valid, observed=self.observed)
        path.with_suffix(".json").write_text(json.dumps(
            {"models": self.models, "items": self.items, "benchmarks": self.benchmarks}))

    @classmethod
    def load(cls, path) -> "Bank":
        path = Path(path)
        names = json.loads(path.with_suffix(".json").read_text())
        with np.load(path.with_suffix(".npz")) as z:
            return cls(z["logp"], z["gold"], z["valid"], z["observed"], **names)


def build_bank(run_dirs, items_dir=ITEMS_DIR, benchmarks=None, min_coverage=0.5,
               min_letter_mass=0.02) -> Bank:
    """Pool the responses under ``run_dirs`` into one bank.

    Benchmarks are concatenated into a single item set, so each LLM gets one ability across all of
    them. An item an LLM did not answer is an unobserved cell. An LLM is dropped if it answered
    less than ``min_coverage`` of the items that at least one LLM answered, or if its mean
    probability mass on the option letters is below ``min_letter_mass`` (the extraction did not
    work for that model).
    """
    run_dirs, items_dir = [Path(r) for r in run_dirs], Path(items_dir)
    if benchmarks is None:       # every prepared benchmark that has responses
        benchmarks = sorted(p.parent.name for p in items_dir.glob("*/items.jsonl")
                            if any((rd / p.parent.name / "responses").is_dir() for rd in run_dirs))
    if not benchmarks:
        raise FileNotFoundError(f"no responses under {[str(r) for r in run_dirs]}")

    items, bench_of = [], []
    resp: dict[str, dict] = {}          # model -> {item_id: record}
    mass: dict[str, list] = {}          # model -> mean option-letter mass, one value per benchmark
    for b in benchmarks:
        with (items_dir / b / "items.jsonl").open(encoding="utf-8") as fh:
            bitems = sorted((json.loads(l) for l in fh if l.strip()), key=lambda it: it["item_id"])
        items += bitems
        bench_of += [b] * len(bitems)
        source: dict[str, Path] = {}
        for rd in run_dirs:
            for f in sorted((rd / b / "responses").glob("*.json")):
                if f.stem in source:
                    raise ValueError(f"{b}: model {f.stem} is in both {source[f.stem]} and {rd}")
                source[f.stem] = rd
                resp.setdefault(f.stem, {}).update(json.loads(f.read_text(encoding="utf-8")))
                meta = rd / b / "meta" / f.name
                if meta.exists():
                    m = json.loads(meta.read_text(encoding="utf-8")).get("mean_letter_mass")
                    if m is not None:
                        mass.setdefault(f.stem, []).append(float(m))

    models = sorted(resp)
    J, K = len(items), max(it["n_options"] for it in items)
    index = {it["item_id"]: j for j, it in enumerate(items)}
    gold = np.array([it["gold_index"] for it in items], dtype=np.int64)
    valid = np.zeros((J, K), dtype=bool)
    for j, it in enumerate(items):
        valid[j, : it["n_options"]] = True

    logp = np.full((len(models), J, K), np.nan, dtype=np.float32)
    n_floored = 0
    for n, name in enumerate(models):
        for item_id, r in resp[name].items():
            j = index.get(item_id)
            if j is None:
                continue
            lp = r["option_logprobs"]
            if len(lp) != items[j]["n_options"]:
                raise ValueError(f"{name}, item {item_id}: {len(lp)} log-probs for "
                                 f"{items[j]['n_options']} options (responses from an older item file?)")
            lp = np.array([LOGP_FLOOR if (x is None or not np.isfinite(x)) else x for x in lp],
                          dtype=np.float32)
            n_floored += int((lp <= LOGP_FLOOR).sum())
            logp[n, j, : len(lp)] = np.maximum(lp, LOGP_FLOOR)
    observed = np.isfinite(logp).any(axis=2)

    answered = observed.any(axis=0)     # items nobody answered (runs made with --max-items) are left out
    if not answered.all():
        items = [it for it, k in zip(items, answered) if k]
        bench_of = [b for b, k in zip(bench_of, answered) if k]
        gold, valid = gold[answered], valid[answered]
        J, K = len(items), int(valid.sum(axis=1).max())
        logp, observed, valid = logp[:, answered, :K], observed[:, answered], valid[:, :K]

    low_coverage = observed.sum(axis=1) < max(1, int(round(min_coverage * J)))
    low_mass = np.array([name in mass and np.mean(mass[name]) < min_letter_mass for name in models])
    for name, a, b in zip(models, low_coverage, low_mass):
        if a or b:
            print(f"  dropped {name}: {'low coverage' if a else 'no mass on option letters'}")
    keep = ~(low_coverage | low_mass)
    if not keep.any():
        raise ValueError("no model passes the coverage and letter-mass filters")
    print(f"bank: {int(keep.sum())} LLMs x {J} items over {len(set(bench_of))} benchmarks, K<={K}; "
          f"{n_floored} option log-probs floored at {LOGP_FLOOR}")
    return Bank(logp[keep], gold, valid, observed[keep],
                [m for m, k in zip(models, keep) if k], [it["item_id"] for it in items], bench_of)


def split_cells(observed: np.ndarray, seed: int, test_frac: float = 0.2):
    """Random train/test split of the observed (LLM, item) cells. One cell of every LLM and one of
    every item is always kept for training, so no row or column is held out entirely."""
    N, J = observed.shape
    rng = np.random.default_rng(seed)
    forced = np.zeros((N, J), dtype=bool)
    for n in range(N):
        cols = np.flatnonzero(observed[n])
        if cols.size:
            forced[n, rng.choice(cols)] = True
    for j in range(J):
        rows = np.flatnonzero(observed[:, j])
        if rows.size:
            forced[rng.choice(rows), j] = True

    eligible = np.flatnonzero(observed & ~forced)
    n_test = min(int(round(test_frac * observed.sum())), eligible.size)
    test = np.zeros(N * J, dtype=bool)
    if n_test > 0:
        test[rng.choice(eligible, size=n_test, replace=False)] = True
    test = test.reshape(N, J)
    return observed & ~test, test


def main():
    ap = argparse.ArgumentParser(description="Build the response bank from inference outputs.")
    ap.add_argument("--runs", nargs="+", default=["runs"], help="inference output directories")
    ap.add_argument("--items-dir", default=str(ITEMS_DIR))
    ap.add_argument("--benchmarks", nargs="*", default=None, help="default: all with responses")
    ap.add_argument("--min-coverage", type=float, default=0.5)
    ap.add_argument("--min-letter-mass", type=float, default=0.02)
    ap.add_argument("--out", default="results/bank")
    a = ap.parse_args()
    bank = build_bank(a.runs, a.items_dir, a.benchmarks, a.min_coverage, a.min_letter_mass)
    bank.save(a.out)
    print(f"saved {a.out}.npz / .json")


if __name__ == "__main__":
    main()
