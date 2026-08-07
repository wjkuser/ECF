"""Loader for the unified retrieval-QA parquet schema."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq

from ecf.config import DatasetSpec
from ecf.metrics.answers import parse_gold_answers


@dataclass(frozen=True)
class EvalRow:
    query_id: str
    retrieval_text: str
    task_text: str
    ground_truth_corpus_ids: tuple[str, ...]
    answers: tuple[str, ...]


@dataclass(frozen=True)
class Corpus:
    ids: tuple[str, ...]
    image_bytes: tuple[bytes, ...]


def format_task_prompt(question: str, spec: DatasetSpec) -> str:
    return (
        f"{question.strip()}\n\n"
        f"Answer the {spec.prompt_subject} question using the image evidence. "
        f"{spec.answer_instruction}"
    )


def format_generation_prompt(task_text: str) -> str:
    return f"\nQuestion: {task_text.strip()}\nAnswer:"


def load_qrels(dataset_dir: Path) -> dict[str, list[str]]:
    path = dataset_dir / "qrels" / "train-00000-of-00001.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing qrels parquet: {path}")
    table = pq.read_table(path).to_pydict()
    result: dict[str, list[str]] = {}
    for query_id, corpus_id, score in zip(table["query-id"], table["corpus-id"], table["score"]):
        if int(score) >= 1:
            result.setdefault(str(query_id), []).append(str(corpus_id))
    return result


def load_corpus(dataset_dir: Path) -> Corpus:
    shards = sorted((dataset_dir / "corpus").glob("train-*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No corpus shards under {dataset_dir / 'corpus'}")
    ids: list[str] = []
    images: list[bytes] = []
    for shard in shards:
        table = pq.read_table(shard).to_pydict()
        for corpus_id, image in zip(table["corpus-id"], table["image"]):
            if not isinstance(image, dict) or "bytes" not in image:
                raise TypeError(f"Unexpected image cell for {corpus_id!r}")
            ids.append(str(corpus_id))
            images.append(image["bytes"])
    return Corpus(tuple(ids), tuple(images))


def load_rows(dataset_dir: Path, spec: DatasetSpec, qrels: dict[str, list[str]]) -> list[EvalRow]:
    path = dataset_dir / "queries" / "train-00000-of-00001.parquet"
    if not path.is_file():
        raise FileNotFoundError(f"Missing queries parquet: {path}")
    table = pq.read_table(path).to_pydict()
    rows: list[EvalRow] = []
    for query_id, query, answer in zip(table["query-id"], table["query"], table["answer"]):
        qid = str(query_id)
        if qid not in qrels:
            continue
        question = str(query).strip()
        rows.append(
            EvalRow(
                query_id=qid,
                retrieval_text=question,
                task_text=format_task_prompt(question, spec),
                ground_truth_corpus_ids=tuple(qrels[qid]),
                answers=tuple(parse_gold_answers(answer)),
            )
        )
    return rows


def load_dataset(dataset_dir: Path, spec: DatasetSpec) -> tuple[Corpus, list[EvalRow]]:
    qrels = load_qrels(dataset_dir)
    return load_corpus(dataset_dir), load_rows(dataset_dir, spec, qrels)
