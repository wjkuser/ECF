#!/usr/bin/env python3
"""Prepare or validate the five deterministic 2,500-QA retrieval datasets.

For licensed datasets, place either an already prepared unified directory or a
``records.jsonl`` export under each dataset directory. A record must contain
``query_id``, ``question``, ``answer``, ``corpus_id``, and ``image_path``.
The corpus contains every unique image in the export; query sampling first
selects one QA per image, then fills remaining slots, using the fixed seed.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DATASETS = {
    "ChartQA-Ret-Test-2500": 20260616,
    "InfoChartQA-Ret-Test-2500": 20260616,
    "DocVQA-Ret-Test-2500": 20260524,
    "InfoVQA-Ret-Test-2500": 20260613,
    "TATDQA-Ret-Test-2500": 20260616,
}


def is_unified(path: Path) -> bool:
    return (
        any((path / "corpus").glob("train-*.parquet"))
        and (path / "queries" / "train-00000-of-00001.parquet").is_file()
        and (path / "qrels" / "train-00000-of-00001.parquet").is_file()
    )


def validate(path: Path) -> None:
    query_path = path / "queries" / "train-00000-of-00001.parquet"
    qrel_path = path / "qrels" / "train-00000-of-00001.parquet"
    query_count = pq.read_metadata(query_path).num_rows
    qrel_count = pq.read_metadata(qrel_path).num_rows
    if query_count != 2500 or qrel_count < 2500:
        raise ValueError(
            f"{path.name}: expected 2,500 queries/positive qrels, got {query_count}/{qrel_count}"
        )


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = {"query_id", "question", "answer", "corpus_id", "image_path"} - record.keys()
            if missing:
                raise KeyError(f"{path}:{line_number} missing {sorted(missing)}")
            records.append(record)
    return records


def sample_records(records: list[dict], seed: int, count: int = 2500) -> list[dict]:
    if len(records) < count:
        raise ValueError(f"Need at least {count} QA records, found {len(records)}")
    if len(records) == count:
        return list(records)
    rng = random.Random(seed)
    order = list(range(len(records)))
    rng.shuffle(order)
    selected = []
    seen_images = set()
    selected_indices = set()
    for index in order:
        corpus_id = str(records[index]["corpus_id"])
        if corpus_id in seen_images:
            continue
        selected.append(records[index])
        seen_images.add(corpus_id)
        selected_indices.add(index)
        if len(selected) == count:
            return selected
    for index in order:
        if index in selected_indices:
            continue
        selected.append(records[index])
        if len(selected) == count:
            break
    return selected


def answer_text(answer) -> str:
    if isinstance(answer, list):
        return json.dumps([str(value) for value in answer], ensure_ascii=False)
    return str(answer)


def build_from_records(source: Path, destination: Path, seed: int) -> None:
    records = load_records(source / "records.jsonl")
    selected = sample_records(records, seed)
    corpus_by_id = {}
    for record in records:
        corpus_by_id.setdefault(str(record["corpus_id"]), source / str(record["image_path"]))
    for image_path in corpus_by_id.values():
        if not image_path.is_file():
            raise FileNotFoundError(image_path)

    (destination / "corpus").mkdir(parents=True, exist_ok=True)
    (destination / "queries").mkdir(parents=True, exist_ok=True)
    (destination / "qrels").mkdir(parents=True, exist_ok=True)
    corpus_ids = list(corpus_by_id)
    image_type = pa.struct([pa.field("bytes", pa.binary()), pa.field("path", pa.string())])
    corpus_table = pa.table(
        {
            "corpus-id": corpus_ids,
            "image": pa.array(
                [
                    {"bytes": corpus_by_id[corpus_id].read_bytes(), "path": None}
                    for corpus_id in corpus_ids
                ],
                type=image_type,
            ),
        }
    )
    pq.write_table(corpus_table, destination / "corpus" / "train-00000-of-00001.parquet")
    pq.write_table(
        pa.table(
            {
                "query-id": [str(record["query_id"]) for record in selected],
                "query": [str(record["question"]) for record in selected],
                "answer": [answer_text(record["answer"]) for record in selected],
            }
        ),
        destination / "queries" / "train-00000-of-00001.parquet",
    )
    pq.write_table(
        pa.table(
            {
                "query-id": [str(record["query_id"]) for record in selected],
                "corpus-id": [str(record["corpus_id"]) for record in selected],
                "score": [1] * len(selected),
            }
        ),
        destination / "qrels" / "train-00000-of-00001.parquet",
    )
    (destination / "dataset_info.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "target_queries": 2500,
                "sampling": "one random QA per image first, then deterministic random fill",
                "num_queries": 2500,
                "num_corpus": len(corpus_ids),
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    for name, seed in DATASETS.items():
        source = args.source_root.expanduser().resolve() / name
        destination = args.output_root.expanduser().resolve() / name
        if is_unified(source):
            if source != destination:
                shutil.copytree(source, destination, dirs_exist_ok=True)
        elif (source / "records.jsonl").is_file():
            build_from_records(source, destination, seed)
        else:
            raise FileNotFoundError(
                f"{source} must be a unified dataset or contain records.jsonl; "
                "raw licensed datasets must first be exported by their official adapters."
            )
        validate(destination)
        print(f"prepared {name}: {destination}")


if __name__ == "__main__":
    main()
