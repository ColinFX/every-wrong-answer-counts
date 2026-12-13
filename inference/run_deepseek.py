"""Run one DeepSeek API model over the prepared benchmarks (needs ``DEEPSEEK_API_KEY``).

    python -m inference.run_deepseek --model <model-id> --prices 0.003 0.14 0.28 --budget 2

``--prices`` are USD per million tokens (cached input, uncached input, output), from the provider's
pricing page; they are only used to enforce ``--budget``, a hard USD cap on this run.
"""

from __future__ import annotations

import argparse

from .api._common import drive_model
from .api.deepseek import DeepSeekBackend


def main():
    ap = argparse.ArgumentParser(description="Run one DeepSeek model over the benchmarks.")
    ap.add_argument("--model", required=True, help="DeepSeek model id")
    ap.add_argument("--benchmarks", default="all", help="'all' or a comma-list of benchmark names")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--prices", type=float, nargs=3, default=(0.0, 0.0, 0.0),
                    metavar=("IN_CACHED", "IN", "OUT"), help="USD per 1M tokens")
    ap.add_argument("--budget", type=float, default=None, help="hard USD cost cap for this run")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel HTTP requests")
    ap.add_argument("--max-items", type=int, default=None, help="cap items per benchmark")
    a = ap.parse_args()
    if a.budget is not None and not any(a.prices):
        ap.error("--budget needs --prices to compute the spend")

    be = DeepSeekBackend(a.model, prices=tuple(a.prices), cost_cap=a.budget,
                         concurrency=a.concurrency)
    drive_model(be, a.benchmarks, a.out, a.max_items)


if __name__ == "__main__":
    main()
