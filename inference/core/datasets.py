"""Benchmark files -> normalized MCQ items with a stable unique id.

Responses are keyed by ``item_id``, so the question text is stored once (``items.jsonl``). The id is
``<benchmark>:<native_id>`` when the dataset has a unique id field, else ``<benchmark>:<content_hash>``
(sha1 of question + options). Items keep their own number of options (2 to 10); padding to the
largest K happens when the response bank is built.
"""

from __future__ import annotations

import glob
import hashlib
import json
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
BENCH_DIR = Path(__file__).resolve().parents[2] / "data" / "benchmarks"

# file        glob under data/benchmarks/ (parquet or jsonl)
# split       the labeled split (validation where the test labels are hidden)
# passage     optional field prepended to the question
# options     a field | "field.subfield" | [column names]
# gold_type   'index' (0-based) | 'index1' (1-based) | 'letter'
# id          a unique field, or None to key by content hash (exact duplicates are dropped)
BENCHMARKS: dict[str, dict] = {
    "mmlu_pro":      {"file": "mmlu_pro/data/test-*.parquet", "split": "test",
                      "question": "question", "options": "options",
                      "gold": "answer_index", "gold_type": "index",
                      "id": "question_id", "category": "category"},
    "commonsenseqa": {"file": "commonsenseqa/data/validation-*.parquet", "split": "validation",
                      "question": "question", "options": "choices.text",
                      "gold": "answerKey", "gold_type": "letter",
                      "id": "id", "category": "question_concept"},
    "logiqa2":       {"file": "logiqa2/test.parquet", "split": "test",
                      "passage": "text", "question": "question", "options": "options",
                      "gold": "answer", "gold_type": "index", "id": None, "category": None},
    "race":          {"file": "race/test.parquet", "split": "test",
                      "passage": "article", "question": "question", "options": "options",
                      "gold": "answer", "gold_type": "letter", "id": None, "category": None},
    "socialiqa":     {"file": "socialiqa/validation.parquet", "split": "validation",
                      "passage": "context", "question": "question",
                      "options": ["answerA", "answerB", "answerC"],
                      "gold": "label", "gold_type": "index1", "id": None, "category": None},
    "qasc":          {"file": "qasc/validation.parquet", "split": "validation",
                      "question": "question", "options": "choices.text",
                      "gold": "answerKey", "gold_type": "letter", "id": "id", "category": None},
    "reclor":        {"file": "reclor/validation.parquet", "split": "validation",
                      "passage": "context", "question": "question", "options": "answers",
                      "gold": "label", "gold_type": "index", "id": "id_string", "category": None},
    "gpqa_main":     {"file": "gpqa_main/test.parquet", "split": "test",
                      "question": "question", "options": "options",
                      "gold": "answer_index", "gold_type": "index",
                      "id": "record_id", "category": "category"},
    "mmlu":          {"file": "mmlu/test.parquet", "split": "test",
                      "question": "question", "options": "choices",
                      "gold": "answer", "gold_type": "index", "id": None, "category": "subject"},
    "arc_challenge": {"file": "arc_challenge/test.parquet", "split": "test",
                      "question": "question", "options": "options",
                      "gold": "answer_index", "gold_type": "index", "id": "native_id", "category": None},
    "openbookqa":    {"file": "openbookqa/test.parquet", "split": "test",
                      "question": "question", "options": "options",
                      "gold": "answer_index", "gold_type": "index", "id": "native_id", "category": None},
    "truthfulqa_mc1": {"file": "truthfulqa_mc1/validation.parquet", "split": "validation",
                       "question": "question", "options": "options",
                       "gold": "answer_index", "gold_type": "index", "id": None, "category": None},
    "medqa_usmle":   {"file": "medqa_usmle/test.parquet", "split": "test",
                      "question": "question", "options": "options",
                      "gold": "answer_index", "gold_type": "index", "id": None, "category": "category"},
    "agieval":       {"file": "agieval/test.parquet", "split": "test",
                      "question": "question", "options": "options",
                      "gold": "answer_index", "gold_type": "index", "id": None, "category": "category"},
}


@dataclass(frozen=True)
class Item:
    item_id: str          # "<benchmark>:<native_id or content_hash>"
    content_hash: str     # sha1(question + options)[:16], used for duplicate detection
    dataset: str
    split: str
    native_id: str | None
    question: str         # passage (if any) followed by the question
    options: list[str]
    n_options: int
    gold_index: int
    category: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def _content_hash(question: str, options: list[str]) -> str:
    return hashlib.sha1(("||".join([question, *options])).encode("utf-8")).hexdigest()[:16]


def _gold_index(raw, gold_type: str) -> int:
    if gold_type == "index":
        return int(raw)
    if gold_type == "index1":
        return int(raw) - 1
    return LETTERS.index(str(raw).strip().upper())


def _extract_options(row, spec) -> list:
    if isinstance(spec, list):
        return [row[c] for c in spec]
    if "." in spec:
        a, b = spec.split(".", 1)
        v = row[a][b]
    else:
        v = row[spec]
    if isinstance(v, str):      # a list field that arrived as a string means a corrupt download
        raise ValueError(f"options field {spec!r} is a str, not a list: {v[:60]!r}")
    return list(v)


def _ismissing(o) -> bool:
    return o is None or (isinstance(o, float) and o != o)


def _normalize(rows, spec, name: str, max_items: int | None = None) -> tuple[list[Item], dict]:
    items: list[Item] = []
    n_bad = 0
    for row in rows:
        raw = _extract_options(row, spec["options"])
        if not (2 <= len(raw) <= len(LETTERS)):
            raise ValueError(f"{name}: K={len(raw)} outside [2,{len(LETTERS)}]")
        opts = ["" if _ismissing(o) else str(o) for o in raw]
        gold = _gold_index(row[spec["gold"]], spec.get("gold_type", "index"))
        if not (0 <= gold < len(opts)):
            raise ValueError(f"{name}: gold {gold} out of range K={len(opts)}")
        if any(_ismissing(o) for o in raw) or opts[gold].strip().lower() in ("", "nan"):
            n_bad += 1          # missing option or placeholder key: dropped, and counted
            continue
        q = str(row[spec["question"]])
        if spec.get("passage"):
            q = f"{row[spec['passage']]}\n\n{q}"
        ch = _content_hash(q, opts)
        nid = str(row[spec["id"]]) if spec.get("id") else None
        key = f"{name}:{nid}" if nid is not None else f"{name}:{ch}"
        cat = str(row[spec["category"]]) if spec.get("category") else None
        items.append(Item(key, ch, name, spec["split"], nid, q, opts, len(opts), gold, cat))
        if max_items and len(items) >= max_items:
            break

    seen: set[str] = set()
    deduped: list[Item] = []
    n_dup = 0
    for it in items:
        if it.item_id in seen:
            n_dup += 1
            continue
        seen.add(it.item_id)
        deduped.append(it)
    if spec.get("id") and n_dup:
        raise ValueError(f"{name}: id field '{spec['id']}' is not unique ({n_dup} duplicates); "
                         f"set id=None to key by content hash")
    meta = {"dataset": name, "split": spec["split"], "n_items": len(deduped),
            "k_distribution": dict(sorted(Counter(it.n_options for it in deduped).items())),
            "id_source": "native" if spec.get("id") else "content_hash",
            "n_deduped": n_dup, "n_bad": n_bad}
    return deduped, meta


def _read_local(file_glob: str) -> list[dict]:
    import pandas as pd

    paths = sorted(glob.glob(str(BENCH_DIR / file_glob)))
    if not paths:
        raise FileNotFoundError(f"no files match {file_glob!r} under {BENCH_DIR}")
    rows: list[dict] = []
    for p in paths:
        if p.endswith(".parquet"):
            rows += pd.read_parquet(p).to_dict("records")
        else:
            with open(p, encoding="utf-8") as fh:
                rows += [json.loads(l) for l in fh if l.strip()]
    return rows


def load_benchmark(name: str, max_items: int | None = None) -> tuple[list[Item], dict]:
    """Load and normalize one downloaded benchmark."""
    if name not in BENCHMARKS:
        raise KeyError(f"unknown benchmark {name!r}; known: {list(BENCHMARKS)}")
    spec = BENCHMARKS[name]
    return _normalize(_read_local(spec["file"]), spec, name, max_items)


def load_prepared(name: str) -> list[Item]:
    """Read ``data/benchmarks/<name>/items.jsonl`` (written by ``prepare_benchmarks``), so every
    model sees the same frozen item set."""
    f = BENCH_DIR / name / "items.jsonl"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing; run `python -m inference.prepare_benchmarks {name}`")
    with f.open(encoding="utf-8") as fh:
        return [Item(**json.loads(l)) for l in fh if l.strip()]
