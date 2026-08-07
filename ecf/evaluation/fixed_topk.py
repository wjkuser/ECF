"""Backend-independent fixed top-k baseline evaluation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import torch
from tqdm import tqdm

from ecf.backends.base import DLMBackend
from ecf.data.evidence import EvidenceCorpus
from ecf.data.loader import EvalRow
from ecf.evaluation.common import IncrementalCSV, read_resume_rows, result_row, summary_from_rows


def run_fixed_topk(
    *,
    rows: Sequence[EvalRow],
    original_corpus_ids: Sequence[str],
    evidence: EvidenceCorpus,
    retrieval_indices: torch.Tensor,
    retrieval_scores: torch.Tensor,
    backend: DLMBackend,
    model_name: str,
    dataset_name: str,
    slicing_mode: str,
    max_k: int,
    output_dir: Path,
    resume: bool,
) -> dict:
    summaries = {}
    expected_ids = [row.query_id for row in rows]
    for k in range(1, max_k + 1):
        path = output_dir / f"{dataset_name}_{model_name}_fixed_topk_k{k}_results.csv"
        existing = read_resume_rows(path, expected_ids) if resume else []
        records: list[dict] = list(existing)
        with IncrementalCSV(path, append=bool(existing)) as writer:
            for index in tqdm(range(len(existing), len(rows)), desc=f"fixed top-{k}"):
                row = rows[index]
                retrieval_pages = [int(value) + 1 for value in retrieval_indices[index, :k]]
                scores = [float(value) for value in retrieval_scores[index, :k]]
                pages = evidence.expand(retrieval_pages)
                answer = backend.generate_fixed(row.task_text, pages)
                record = result_row(
                    row=row,
                    answer=answer,
                    first_pages=retrieval_pages,
                    first_scores=scores,
                    final_pages=pages,
                    evidence=evidence,
                    original_ids=original_corpus_ids,
                    k=k,
                    slicing_mode=slicing_mode,
                    candidate_pool_pages=retrieval_pages,
                    candidate_pool_scores=scores,
                )
                writer.write(record)
                records.append(record)
        summaries[str(k)] = summary_from_rows(
            records, dataset=dataset_name, model=model_name, method="fixed_topk", k=k
        )
        summaries[str(k)]["output_csv"] = str(path)
    output = {
        "dataset": dataset_name,
        "model": model_name,
        "method": "fixed_topk",
        "topks": summaries,
    }
    (output_dir / f"{dataset_name}_{model_name}_fixed_topk_summary.json").write_text(
        json.dumps(output, indent=2), encoding="utf-8"
    )
    return output
