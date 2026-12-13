"""Run loop for one (model, benchmark) pair, shared by the local worker and the API scripts.
Writes ``<out>/<benchmark>/responses/<model>.json`` and ``meta/<model>.json``; a pair whose
response file already exists is skipped."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from .datasets import load_prepared


def _entropy(option_logprobs: list[float]) -> float:
    """Entropy (nats) of the option distribution renormalized over the item's options."""
    finite = [x for x in option_logprobs if math.isfinite(x)]
    if not finite:
        return 0.0
    m = max(finite)
    ws = [math.exp(x - m) for x in finite]
    z = sum(ws)
    return -sum(w / z * math.log(w / z) for w in ws if w > 0)


def run_one(be, bench: str, out_base: Path, max_items: int | None):
    rdir, mdir = out_base / bench / "responses", out_base / bench / "meta"
    rdir.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    rf = rdir / f"{be.name}.json"
    if rf.exists():
        return "skip", None
    items = load_prepared(bench)
    if max_items:
        items = items[:max_items]
    resp, t0 = {}, time.time()
    n_correct = mass_sum = top1_sum = ent_sum = 0.0
    n_unresolved = n_missing = 0
    results = be.extract_many(items)
    for it, r in zip(items, results):
        if r is None:       # prompt longer than the context window, or a failed API call
            n_missing += 1
            continue
        resp[it.item_id] = r.to_dict()
        n_correct += int(r.correct)
        mass_sum += r.letter_mass
        top1_sum += int(r.top1_is_option)
        n_unresolved += len(r.unresolved)
        ent_sum += _entropy(r.option_logprobs)
    rf.write_text(json.dumps(resp, ensure_ascii=False), encoding="utf-8")
    n_obs = max(len(resp), 1)
    meta = {**be.meta, "model": be.name, "benchmark": bench, "n_items": len(items),
            "n_answered": len(resp), "n_missing": n_missing,
            "accuracy": round(n_correct / n_obs, 4), "mean_letter_mass": round(mass_sum / n_obs, 4),
            "top1_is_option_rate": round(top1_sum / n_obs, 4),
            "mean_option_entropy": round(ent_sum / n_obs, 4), "n_unresolved_cells": n_unresolved,
            "wall_s": round(time.time() - t0, 1)}
    if hasattr(be, "_topk_miss"):       # top-k backends: options whose letter fell outside the top-k
        meta["n_topk_miss"] = be._topk_miss
    (mdir / f"{be.name}.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                          encoding="utf-8")
    if n_unresolved:
        print(f"  [warn] {bench}: {n_unresolved} option cells had no letter token", flush=True)
    if n_missing:
        print(f"  [warn] {bench}: {n_missing} items left missing (prompt longer than the context "
              f"window, API errors, or budget reached)", flush=True)
    return "done", meta
