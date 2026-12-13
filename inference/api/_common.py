"""Helpers shared by the API backends: key loading, a retrying POST, a spend tracker with a hard
cap, and the mapping from top-k log-probs to option letters.

As in the local backends, an option's log-prob is the logsumexp over every returned token that
strips to its bare letter. API log-probs are full-vocabulary values, so their sum over options is
the probability mass on option letters.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from threading import Lock

import requests

OPTION_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
RETRY_STATUS = {408, 409, 429, 500, 502, 503, 504, 520, 522, 524}

# A chat API starts a fresh assistant turn, so the "(" prefix of the local prompt cannot be reused.
# Asking for the letter alone puts the first generated token on the option letters instead.
ANSWER_INSTRUCTION = "\nOutput ONLY the single letter of the correct option, nothing else."


def load_key(provider: str) -> str:
    """API key from the environment, e.g. ``OPENROUTER_API_KEY``."""
    var = f"{provider.upper()}_API_KEY"
    key = os.environ.get(var, "").strip()
    if not key:
        raise RuntimeError(f"set {var} to your {provider} API key")
    return key


class CostCapExceeded(RuntimeError):
    pass


@dataclass
class CostTracker:
    """Thread-safe running spend in USD. ``add`` raises once the cap is passed, so a batch in
    flight stops instead of overspending."""
    cap: float | None = None
    spent: float = 0.0

    def __post_init__(self):
        self._lock = Lock()

    def add(self, cost: float) -> None:
        with self._lock:
            self.spent += cost or 0.0
            if self.cap is not None and self.spent > self.cap:
                raise CostCapExceeded(f"spent ${self.spent:.4f} > cap ${self.cap:.4f}")


class ApiError(RuntimeError):
    """A non-retryable provider or HTTP error."""
    def __init__(self, status: int, message: str):
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


def chat_completion(url: str, key: str, body: dict, tracker: CostTracker | None = None,
                    timeout: float = 120.0, max_retries: int = 5) -> dict:
    """POST one chat completion. Timeouts, 429 and 5xx are retried with exponential backoff; other
    errors raise ``ApiError``. If the response reports ``usage.cost`` it is added to ``tracker``."""
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    last = ""
    for attempt in range(max_retries):
        try:
            r = requests.post(url, headers=headers, json=body, timeout=timeout)
        except requests.RequestException as e:
            last = f"request error: {e}"
            time.sleep(min(2 ** attempt, 30))
            continue
        try:
            j = r.json()
        except ValueError:
            last = f"non-json (status {r.status_code}): {r.text[:200]}"
            if r.status_code in RETRY_STATUS:
                time.sleep(min(2 ** attempt, 30))
                continue
            raise ApiError(r.status_code, last)
        err = j.get("error") if isinstance(j, dict) else None   # can arrive with status 200
        if r.status_code == 200 and not err:
            if tracker is not None:
                tracker.add(((j.get("usage") or {}).get("cost")) or 0.0)
            return j
        if err:
            code = err.get("code")
            # the upstream provider's own message (e.g. the top_logprobs limit) is in metadata.raw
            raw = (err.get("metadata") or {}).get("raw")
            msg = err.get("message") or str(err)
            if raw:
                msg = f"{msg} | {raw}"
        else:
            code = r.status_code
            msg = r.text[:300]
        last = str(msg)
        retryable = r.status_code in RETRY_STATUS or (isinstance(code, int) and code in RETRY_STATUS)
        if retryable and attempt < max_retries - 1:
            time.sleep(min(2 ** attempt, 30))
            continue
        raise ApiError(r.status_code if r.status_code != 200 else 502, str(msg))
    raise ApiError(503, f"exhausted {max_retries} retries; last: {last}")


def _letter_of(token: str, K: int) -> int | None:
    """Option index if ``token`` strips to one bare option letter below K, else None."""
    s = token.strip().lstrip("▁")
    if len(s) == 1 and s in OPTION_LETTERS:
        k = OPTION_LETTERS.index(s)
        if k < K:
            return k
    return None


def topk_to_option_logprobs(top_logprobs: list[dict], K: int):
    """Map one position's top-k entries (``[{"token", "logprob"}, ...]``, most likely first) to
    ``(option_logprobs[K], missing, top5, top1_is_option)``. Options whose letter does not appear
    in the top-k get -inf and are listed in ``missing``."""
    by_letter: dict[int, list[float]] = {}
    for entry in top_logprobs:
        k = _letter_of(entry["token"], K)
        if k is not None:
            by_letter.setdefault(k, []).append(entry["logprob"])
    opt = [-math.inf] * K
    for k, lps in by_letter.items():
        m = max(lps)
        opt[k] = m + math.log(sum(math.exp(x - m) for x in lps))
    missing = [k for k in range(K) if opt[k] == -math.inf]
    top5 = [[e["token"], round(float(e["logprob"]), 4)] for e in top_logprobs[:5]]
    top1_is_option = bool(top_logprobs) and _letter_of(top_logprobs[0]["token"], K) is not None
    return opt, missing, top5, top1_is_option


def drive_model(be, benchmarks: str, out, max_items: int | None = None) -> None:
    """Run one API backend over the requested benchmarks (finished ones are skipped)."""
    from ..core.datasets import BENCHMARKS
    from ..core.runner import run_one

    benches = list(BENCHMARKS) if benchmarks == "all" else benchmarks.split(",")
    bad = [b for b in benches if b not in BENCHMARKS]
    if bad:
        raise SystemExit(f"unknown benchmarks {bad}; known: {list(BENCHMARKS)}")
    print(f"[run] {be.name} model={be.meta['api']} -> {benches}", flush=True)
    for bench in benches:
        status, res = run_one(be, bench, Path(out), max_items)
        if status == "skip":
            print(f"  {bench:14s} skip (exists)", flush=True)
        else:
            print(f"  {bench:14s} acc={res['accuracy']:.3f} mass={res['mean_letter_mass']:.3f} "
                  f"n={res['n_items']} cost=${be.tracker.spent:.4f} {res['wall_s']:.0f}s", flush=True)
    be.close()
