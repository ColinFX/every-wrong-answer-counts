"""Download the benchmarks listed in ``benchmarks.csv`` into ``data/benchmarks/``. Every file,
freshly fetched or already present, is validated by loading it through the benchmark loader.
Afterwards run ``prepare_benchmarks``.

    python -m inference.download_benchmarks                 # all
    python -m inference.download_benchmarks race gpqa_main  # a subset

GPQA is gated: accept its terms on the Hugging Face hub and set ``HF_TOKEN``.

Fetch methods (``method`` column of the manifest):
  hf_parquet    snapshot the dataset's parquet files (``src_file`` is the allow-pattern)
  hf_dataset    load_dataset(source, config, split)
  hf_subsample  like hf_dataset, then a stratified subsample (RACE)
  github_jsonl  a json-lines url (LogiQA 2.0)
  allenai_zip   a zip holding <src_file>.jsonl and <src_file>-labels.lst (SocialIQA)
  gpqa_gated    a gated csv, options shuffled deterministically per question
  arc_style, tqa_mc1, medqa, agieval   dataset-specific conversions to question/options/answer_index
"""

from __future__ import annotations

import csv
import glob
import hashlib
import io
import json
import os
import random
import sys
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from .core.datasets import BENCH_DIR as BENCH

MANIFEST = Path(__file__).resolve().parent / "benchmarks.csv"
_UA = {"User-Agent": "Mozilla/5.0"}


def _validate(name: str) -> str:
    from .core.datasets import load_benchmark
    _, m = load_benchmark(name)
    return f"{m['n_items']} items K={list(m['k_distribution'])}" + (f" {m['n_bad']} dropped" if m["n_bad"] else "")


def _out(spec) -> Path:
    return BENCH / spec["name"] / f"{spec['split']}.parquet"


def _load(spec):
    from datasets import load_dataset
    return load_dataset(spec["source"], spec["config"] or None, split=spec["split"],
                        revision=spec["revision"] or None)


def _question_seed(question) -> int:
    return int(hashlib.sha1(str(question).encode()).hexdigest()[:8], 16)


def hf_parquet(spec):
    from huggingface_hub import snapshot_download
    snapshot_download(spec["source"], repo_type="dataset", revision=spec["revision"] or None,
                      local_dir=str(BENCH / spec["name"]), allow_patterns=[spec["src_file"]])


def hf_dataset(spec):
    _load(spec).to_parquet(str(_out(spec)))


def hf_subsample(spec):
    df = _load(spec).to_pandas()
    df.to_parquet(str(BENCH / spec["name"] / f"{spec['split']}_full.parquet"))
    n, seed = int(spec["subsample_n"]), int(spec["subsample_seed"])
    df["_lvl"] = df["example_id"].str.startswith("high").map({True: "high", False: "middle"})
    # rank rows by a seeded content hash and take the top rows of each stratum: the subsample does
    # not depend on row order or platform
    df["_h"] = [hashlib.sha1(f"{seed}|{r.example_id}|{r.question}|{'|'.join(map(str, r.options))}".encode()).hexdigest()
                for r in df.itertuples()]
    parts = [g.sort_values("_h").head(round(n * len(g) / len(df))) for _, g in df.groupby("_lvl")]
    sub = pd.concat(parts).sort_values("_h").drop(columns=["_lvl", "_h"]).reset_index(drop=True)
    sub.to_parquet(str(_out(spec)))


def github_jsonl(spec):
    url = spec["source"].replace("/main/", f"/{spec['revision']}/") if spec["revision"] else spec["source"]
    raw = urllib.request.urlopen(urllib.request.Request(url, headers=_UA), timeout=120).read().decode("utf-8")
    df = pd.DataFrame([json.loads(l) for l in raw.splitlines() if l.strip()])
    for c in df.columns:        # dict-valued columns are stored as JSON strings
        if df[c].map(lambda x: isinstance(x, dict)).any():
            df[c] = df[c].map(lambda x: json.dumps(x, ensure_ascii=False) if isinstance(x, dict) else x)
    df.to_parquet(str(_out(spec)))


def allenai_zip(spec):
    blob = urllib.request.urlopen(urllib.request.Request(spec["source"], headers=_UA), timeout=180).read()
    zf = zipfile.ZipFile(io.BytesIO(blob))
    f = lambda suf: next(n for n in zf.namelist() if n.endswith(suf))
    rows = [json.loads(l) for l in zf.read(f(f"{spec['src_file']}.jsonl")).decode().splitlines() if l.strip()]
    labels = [int(x) for x in zf.read(f(f"{spec['src_file']}-labels.lst")).decode().split()]
    df = pd.DataFrame(rows)
    df["label"] = labels
    df.to_parquet(str(_out(spec)))


def gpqa_gated(spec):
    from huggingface_hub import hf_hub_download
    df = pd.read_csv(hf_hub_download(spec["source"], spec["src_file"], repo_type="dataset",
                                     token=os.environ.get("HF_TOKEN"), revision=spec["revision"] or None))
    df.columns = [c.strip() for c in df.columns]
    cat = "High-level domain" if "High-level domain" in df.columns else "Subdomain"
    rows = []
    for _, r in df.iterrows():
        opts = [r["Correct Answer"], r["Incorrect Answer 1"], r["Incorrect Answer 2"], r["Incorrect Answer 3"]]
        order = list(range(4))
        random.Random(_question_seed(r["Question"])).shuffle(order)
        rows.append({"question": str(r["Question"]).strip(),
                     "options": [str(opts[i]).strip() for i in order], "answer_index": order.index(0),
                     "category": str(r[cat]), "record_id": str(r.get("Record ID", ""))})
    pd.DataFrame(rows).to_parquet(str(_out(spec)))


def arc_style(spec):            # ARC-Challenge, OpenBookQA: choices{text, label} + answerKey
    rows = []
    for r in _load(spec):
        ch = r["choices"]
        labels = [str(x).strip() for x in ch["label"]]
        ak = str(r["answerKey"]).strip()
        if ak not in labels:
            continue
        rows.append({"question": str(r.get("question") or r.get("question_stem")),
                     "options": [str(t) for t in ch["text"]], "answer_index": labels.index(ak),
                     "category": None, "native_id": str(r["id"])})
    pd.DataFrame(rows).to_parquet(str(_out(spec)))


def tqa_mc1(spec):              # TruthfulQA MC1: the key is always listed first, so shuffle
    rows = []
    for r in _load(spec):
        tgt = r["mc1_targets"]
        choices = [str(c) for c in tgt["choices"]]
        labels = [int(x) for x in tgt["labels"]]
        if sum(labels) != 1 or not (2 <= len(choices) <= 10):
            continue
        order = list(range(len(choices)))
        random.Random(_question_seed(r["question"])).shuffle(order)
        rows.append({"question": str(r["question"]), "options": [choices[i] for i in order],
                     "answer_index": order.index(labels.index(1)), "category": None})
    pd.DataFrame(rows).to_parquet(str(_out(spec)))


def medqa(spec):                # MedQA-USMLE: options dict {A..D}
    rows = []
    for r in _load(spec):
        od = dict(r["options"])
        keys = sorted(od.keys())
        aidx = str(r["answer_idx"]).strip()
        if aidx not in keys:
            continue
        rows.append({"question": str(r["question"]), "options": [str(od[k]) for k in keys],
                     "answer_index": keys.index(aidx), "category": str(r.get("meta_info", ""))})
    pd.DataFrame(rows).to_parquet(str(_out(spec)))


def agieval(spec):              # AGIEval: the lettered single-answer MCQ subtasks
    import re
    from datasets import load_dataset
    rows = []
    for st in [s.strip() for s in spec["config"].split(",") if s.strip()]:
        for r in load_dataset(f"{spec['source']}-{st}", split=spec["split"]):
            gold = r["gold"]
            if not isinstance(gold, (list, tuple)) or len(gold) != 1:
                continue
            ai = int(gold[0])
            opts = [re.sub(r"^\s*\([A-Za-z]\)\s*", "", str(c)) for c in r["choices"]]
            if not (2 <= len(opts) <= 26) or not (0 <= ai < len(opts)):
                continue
            rows.append({"question": str(r["query"]), "options": opts, "answer_index": ai, "category": st})
    pd.DataFrame(rows).to_parquet(str(_out(spec)))


METHODS = {"hf_parquet": hf_parquet, "hf_dataset": hf_dataset, "hf_subsample": hf_subsample,
           "github_jsonl": github_jsonl, "allenai_zip": allenai_zip, "gpqa_gated": gpqa_gated,
           "arc_style": arc_style, "tqa_mc1": tqa_mc1, "medqa": medqa, "agieval": agieval}


def _target(spec) -> str:
    return str(BENCH / spec["name"] / spec["src_file"]) if spec["method"] == "hf_parquet" else str(_out(spec))


def main():
    want = {a for a in sys.argv[1:] if not a.startswith("-")}
    ok = bad = 0
    with MANIFEST.open(newline="") as fh:
        specs = list(csv.DictReader(fh))
    for spec in specs:
        name = spec["name"]
        if want and name not in want:
            continue
        try:
            if glob.glob(_target(spec)):
                print(f"  {name:14s} exists: {_validate(name)}", flush=True)
            else:
                (BENCH / name).mkdir(parents=True, exist_ok=True)
                print(f"  {name:14s} {spec['method']} <- {spec['source'][:48]}", flush=True)
                METHODS[spec["method"]](spec)
                print(f"  {name:14s} ok: {_validate(name)}", flush=True)
            ok += 1
        except Exception as e:
            print(f"  {name:14s} FAILED: {type(e).__name__}: {str(e)[:90]}", flush=True)
            bad += 1
    print(f"done: {ok} ok, {bad} failed", flush=True)
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    main()
