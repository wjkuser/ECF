"""Shared CSV, scoring, and evidence bookkeeping."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ecf.data.evidence import EvidenceCorpus
from ecf.data.loader import EvalRow
from ecf.metrics.answers import extract_answer, is_correct

CSV_FIELDS = (
    "Query_ID",
    "Question",
    "Retrieved_Corpus_Ids",
    "Retrieved_Parent_Corpus_Ids",
    "Ground_Truth_Corpus_Ids",
    "Model_Answer",
    "Scored_Answer",
    "Ground_Truth_Answers",
    "Is_Correct",
    "Retrieval_Success",
    "K_Max",
    "K",
    "Fragment_Mode",
    "Retrieved_VisRAG_Scores",
    "Pages_After_Generation",
    "First_Retrieved_Corpus_Ids",
    "First_Retrieved_Parent_Corpus_Ids",
    "First_Retrieval_Success",
    "First_Retrieved_VisRAG_Scores",
    "Final_Used_Corpus_Ids",
    "Final_Used_Parent_Corpus_Ids",
    "BlankControl_Passed",
    "Specific_Stability_Gain",
    "Specific_Stability_Gain_Top3",
    "H_Top1",
    "H_Blank_Top2",
    "H_Joint_Top2",
    "H_Blank_Top3",
    "H_Joint_Top3",
    "Top3Override_Choice",
    "Top3Override_Reason",
    "ECF_Candidate_Pool_Size",
    "ECF_Selected_Rank",
    "ECF_Candidate_Pool_Corpus_Ids",
    "ECF_Candidate_Pool_Parent_Corpus_Ids",
    "ECF_Candidate_Pool_Has_GT",
    "ECF_Candidate_Probes_JSON",
)


def yes(value: bool) -> str:
    return "Yes" if value else "No"


def parent_pages(pages: Sequence[int], evidence: EvidenceCorpus) -> list[int]:
    return [evidence.parent_by_page.get(int(page), int(page)) for page in pages]


def corpus_ids(pages: Sequence[int], evidence: EvidenceCorpus) -> str:
    return " | ".join(evidence.page_to_corpus_id[int(page)] for page in pages)


def parent_corpus_ids(
    pages: Sequence[int], evidence: EvidenceCorpus, original_ids: Sequence[str]
) -> str:
    return " | ".join(
        original_ids[parent - 1]
        for parent in parent_pages(pages, evidence)
        if 1 <= parent <= len(original_ids)
    )


def ground_truth_parent_pages(row: EvalRow, original_ids: Sequence[str]) -> set[int]:
    id_to_page = {corpus_id: index + 1 for index, corpus_id in enumerate(original_ids)}
    return {id_to_page[corpus_id] for corpus_id in row.ground_truth_corpus_ids}


def result_row(
    *,
    row: EvalRow,
    answer: str,
    first_pages: Sequence[int],
    first_scores: Sequence[float],
    final_pages: Sequence[int],
    evidence: EvidenceCorpus,
    original_ids: Sequence[str],
    k: int,
    slicing_mode: str,
    gate_passed: bool = False,
    gain: float | None = None,
    h_top1: float | None = None,
    selected_rank: int = 1,
    selection_reason: str = "",
    candidate_pool_pages: Sequence[int] = (),
    candidate_pool_scores: Sequence[float] = (),
    probes: Sequence[dict] = (),
) -> dict[str, object]:
    gold_pages = ground_truth_parent_pages(row, original_ids)
    first_success = bool(gold_pages.intersection(parent_pages(first_pages, evidence)))
    final_success = bool(gold_pages.intersection(parent_pages(final_pages, evidence)))
    probes_by_rank = {int(probe["rank"]): probe for probe in probes}
    top2 = probes_by_rank.get(2, {})
    top3 = probes_by_rank.get(3, {})
    top2_gain = top2.get("gain", gain)
    candidate_pool = list(candidate_pool_pages or first_pages)
    return {
        "Query_ID": row.query_id,
        "Question": row.task_text,
        "Retrieved_Corpus_Ids": corpus_ids(final_pages, evidence),
        "Retrieved_Parent_Corpus_Ids": parent_corpus_ids(final_pages, evidence, original_ids),
        "Ground_Truth_Corpus_Ids": " | ".join(row.ground_truth_corpus_ids),
        "Model_Answer": answer,
        "Scored_Answer": extract_answer(answer),
        "Ground_Truth_Answers": " | ".join(row.answers),
        "Is_Correct": yes(is_correct(answer, row.answers)),
        "Retrieval_Success": yes(final_success),
        "K_Max": k,
        "K": k,
        "Fragment_Mode": slicing_mode,
        "Retrieved_VisRAG_Scores": " | ".join(
            f"{float(score):.6f}" for score in (candidate_pool_scores or first_scores)
        ),
        "Pages_After_Generation": corpus_ids(final_pages, evidence),
        "First_Retrieved_Corpus_Ids": corpus_ids(first_pages, evidence),
        "First_Retrieved_Parent_Corpus_Ids": parent_corpus_ids(first_pages, evidence, original_ids),
        "First_Retrieval_Success": yes(first_success),
        "First_Retrieved_VisRAG_Scores": " | ".join(f"{score:.6f}" for score in first_scores),
        "Final_Used_Corpus_Ids": corpus_ids(final_pages, evidence),
        "Final_Used_Parent_Corpus_Ids": parent_corpus_ids(final_pages, evidence, original_ids),
        "BlankControl_Passed": yes(gate_passed),
        "Specific_Stability_Gain": "" if top2_gain is None else f"{float(top2_gain):.6f}",
        "Specific_Stability_Gain_Top3": (
            "" if top3.get("gain") is None else f"{float(top3['gain']):.6f}"
        ),
        "H_Top1": "" if h_top1 is None else f"{h_top1:.6f}",
        "H_Blank_Top2": "" if top2.get("h_blank") is None else f"{float(top2['h_blank']):.6f}",
        "H_Joint_Top2": "" if top2.get("h_joint") is None else f"{float(top2['h_joint']):.6f}",
        "H_Blank_Top3": "" if top3.get("h_blank") is None else f"{float(top3['h_blank']):.6f}",
        "H_Joint_Top3": "" if top3.get("h_joint") is None else f"{float(top3['h_joint']):.6f}",
        "Top3Override_Choice": "top1" if selected_rank == 1 else f"top1+top{selected_rank}",
        "Top3Override_Reason": selection_reason,
        "ECF_Candidate_Pool_Size": len(candidate_pool),
        "ECF_Selected_Rank": selected_rank,
        "ECF_Candidate_Pool_Corpus_Ids": corpus_ids(candidate_pool, evidence),
        "ECF_Candidate_Pool_Parent_Corpus_Ids": parent_corpus_ids(
            candidate_pool, evidence, original_ids
        ),
        "ECF_Candidate_Pool_Has_GT": yes(
            bool(gold_pages.intersection(parent_pages(candidate_pool, evidence)))
        ),
        "ECF_Candidate_Probes_JSON": json.dumps(
            list(probes), ensure_ascii=False, separators=(",", ":")
        ),
    }


def read_resume_rows(path: Path, expected_query_ids: Sequence[str]) -> list[dict[str, str]]:
    if not path.is_file() or path.stat().st_size == 0:
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != CSV_FIELDS:
            raise ValueError(f"Unexpected CSV schema in {path}")
        rows = list(reader)
    if len(rows) > len(expected_query_ids):
        raise ValueError(f"Resume CSV has too many rows: {path}")
    for index, record in enumerate(rows):
        if record["Query_ID"] != expected_query_ids[index]:
            raise ValueError(f"Resume CSV is not an evaluation-order prefix at row {index}")
    return rows


@dataclass
class IncrementalCSV:
    path: Path
    append: bool

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.handle = self.path.open("a" if self.append else "w", newline="", encoding="utf-8")
        self.writer = csv.DictWriter(self.handle, fieldnames=CSV_FIELDS)
        if not self.append:
            self.writer.writeheader()
            self.handle.flush()
        return self

    def write(self, row: dict[str, object]) -> None:
        self.writer.writerow(row)
        self.handle.flush()

    def __exit__(self, *_args) -> None:
        self.handle.close()


def summary_from_rows(
    records: Sequence[dict], *, dataset: str, model: str, method: str, k: int
) -> dict:
    count = len(records)

    def truthy(value: object) -> bool:
        return str(value).strip().lower() == "yes"

    return {
        "dataset": dataset,
        "model": model,
        "method": method,
        "k": k,
        "num_examples": count,
        "answer_accuracy": sum(truthy(row["Is_Correct"]) for row in records) / count
        if count
        else 0.0,
        "retrieval_success": sum(truthy(row["Retrieval_Success"]) for row in records) / count
        if count
        else 0.0,
        "admission_rate": sum(truthy(row["BlankControl_Passed"]) for row in records) / count
        if count
        else 0.0,
    }
