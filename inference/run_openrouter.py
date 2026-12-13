"""Run one OpenRouter model over the prepared benchmarks (needs ``OPENROUTER_API_KEY``).

    python -m inference.run_openrouter --model <vendor/model> --budget 5
    python -m inference.run_openrouter --model <vendor/model> --benchmarks mmlu_pro --max-items 20 --budget 1

The backend checks at startup that the model returns top-k log-probs with an option letter among
them. ``--budget`` is a hard USD cap on this run.
"""

from __future__ import annotations

import argparse

from .api._common import drive_model
from .api.openrouter import OpenRouterBackend


def main():
    ap = argparse.ArgumentParser(description="Run one OpenRouter model over the benchmarks.")
    ap.add_argument("--model", required=True, help="OpenRouter vendor/model slug")
    ap.add_argument("--benchmarks", default="all", help="'all' or a comma-list of benchmark names")
    ap.add_argument("--out", default="runs")
    ap.add_argument("--budget", type=float, default=None, help="hard USD cost cap for this run")
    ap.add_argument("--concurrency", type=int, default=8, help="parallel HTTP requests")
    ap.add_argument("--reasoning", default="disable", choices=["disable", "omit"],
                    help="disable: ask the model not to reason; omit: model has no reasoning mode")
    ap.add_argument("--provider", default=None,
                    help="comma-list of upstream providers to pin, in order of preference")
    ap.add_argument("--max-items", type=int, default=None, help="cap items per benchmark")
    a = ap.parse_args()

    be = OpenRouterBackend(a.model, reasoning=a.reasoning, cost_cap=a.budget,
                           concurrency=a.concurrency,
                           provider_order=a.provider.split(",") if a.provider else None)
    drive_model(be, a.benchmarks, a.out, a.max_items)


if __name__ == "__main__":
    main()
