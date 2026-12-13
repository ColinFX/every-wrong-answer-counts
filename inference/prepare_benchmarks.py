"""Build the item files from the downloaded benchmarks.

Each benchmark is loaded, exact duplicate questions are dropped, and every item gets a stable
``item_id``. Items that appear in several benchmarks are kept in one of them only
(``CROSS_DEDUP_PRIORITY`` first, then in the order listed in ``BENCHMARKS``). Writes
``data/benchmarks/<name>/items.jsonl`` and ``data/benchmarks/summary.json``. The output is
deterministic; rerun it whenever the downloads change.

    python -m inference.prepare_benchmarks                 # all benchmarks
    python -m inference.prepare_benchmarks race qasc       # a subset
"""

from __future__ import annotations

import json
import sys
from collections import Counter

from .core.datasets import BENCH_DIR, BENCHMARKS, load_benchmark

# ReClor and LogiQA 2.0 share some LSAT items; they stay in ReClor.
CROSS_DEDUP_PRIORITY = ["reclor"]


def _priority(name: str) -> int:
    return CROSS_DEDUP_PRIORITY.index(name) if name in CROSS_DEDUP_PRIORITY else len(CROSS_DEDUP_PRIORITY)


def main() -> None:
    names = [a for a in sys.argv[1:] if not a.startswith("-")] or list(BENCHMARKS)
    loaded = {name: load_benchmark(name) for name in names}

    claimed: set[str] = set()
    kept: dict[str, list] = {}
    x_dropped: dict[str, int] = {}
    for name in sorted(names, key=_priority):
        keep, drop = [], 0
        for it in loaded[name][0]:
            if it.content_hash in claimed:
                drop += 1
            else:
                claimed.add(it.content_hash)
                keep.append(it)
        kept[name], x_dropped[name] = keep, drop

    summary, total = {}, 0
    print(f"{'benchmark':14s} {'split':10s} {'items':>6s} {'in-dup':>6s} {'x-dup':>6s} {'bad':>4s}  K")
    for name in names:
        items, meta = kept[name], loaded[name][1]
        (BENCH_DIR / name / "items.jsonl").write_text(      # sorted, so the file is reproducible
            "".join(json.dumps(it.to_dict(), ensure_ascii=False) + "\n"
                    for it in sorted(items, key=lambda it: it.item_id)), encoding="utf-8")
        total += len(items)
        kdist = dict(sorted(Counter(it.n_options for it in items).items()))
        summary[name] = {**meta, "n_items": len(items), "k_distribution": kdist,
                         "n_cross_deduped": x_dropped[name]}
        print(f"{name:14s} {meta['split']:10s} {len(items):6d} {meta['n_deduped']:6d} "
              f"{x_dropped[name]:6d} {meta['n_bad']:4d}  " + " ".join(f"{k}:{v}" for k, v in kdist.items()))
    print(f"total items: {total}")

    (BENCH_DIR / "summary.json").write_text(json.dumps(
        {"benchmarks": summary, "total_items": total}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
