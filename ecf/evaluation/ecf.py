"""Backend-independent ECF evaluation loop."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from tqdm import tqdm

from ecf.backends.base import DLMBackend, DLMState
from ecf.data.evidence import EvidenceCorpus
from ecf.data.loader import EvalRow
from ecf.evaluation.common import IncrementalCSV, read_resume_rows, result_row, summary_from_rows
from ecf.policy.ecf import CandidateProbe, select_evidence


def _blank_png(blob: bytes) -> bytes:
    with Image.open(BytesIO(blob)) as image:
        blank = Image.new("RGB", image.size, color=(255, 255, 255))
    output = BytesIO()
    blank.save(output, format="PNG")
    return output.getvalue()


def _candidate_units(
    first_units: Sequence[int], candidate: int, evidence: EvidenceCorpus
) -> list[int]:
    return list(dict.fromkeys([*first_units, *evidence.expand([candidate])]))


def _release(backend: DLMBackend, state: DLMState | None) -> None:
    backend.release(state)


def run_ecf(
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
    candidate_pool_size: int,
    gain_threshold: float,
    output_dir: Path,
    resume: bool,
) -> dict:
    output_path = output_dir / f"{dataset_name}_{model_name}_ecf_k{candidate_pool_size}_results.csv"
    expected_ids = [row.query_id for row in rows]
    existing = read_resume_rows(output_path, expected_ids) if resume else []
    all_records: list[dict] = list(existing)

    with IncrementalCSV(output_path, append=bool(existing)) as writer:
        for sample_index in tqdm(
            range(len(existing), len(rows)), desc=f"ECF k={candidate_pool_size}"
        ):
            row = rows[sample_index]
            pages = [
                int(index) + 1 for index in retrieval_indices[sample_index, :candidate_pool_size]
            ]
            scores = [
                float(score) for score in retrieval_scores[sample_index, :candidate_pool_size]
            ]
            top1_page = pages[0]
            top1_units = evidence.expand([top1_page])
            top1_state = backend.build_state(row.task_text, top1_units)
            final_state: DLMState | None = top1_state
            retained_top2: DLMState | None = None
            h_top1 = None
            probes: list[CandidateProbe] = []
            selected_pages = list(top1_units)
            decision = select_evidence(h_top1=float("inf"), probes=[])
            blank_ids: list[int] = []
            try:
                if candidate_pool_size >= 2:
                    h_top1 = backend.entropy(top1_state)
                    candidate_entries = []
                    seen = {top1_page}
                    for rank, (page, score) in enumerate(zip(pages[1:], scores[1:]), start=2):
                        if page in seen:
                            continue
                        seen.add(page)
                        candidate_entries.append((rank, page, score))

                    for rank, page, score in candidate_entries:
                        # Lower ranks are intentionally skipped when rank 2 fails.
                        if rank >= 3 and probes and probes[0].gain <= gain_threshold:
                            break
                        joint_units = _candidate_units(top1_units, page, evidence)
                        candidate_only_units = evidence.expand([page])
                        blank_units = []
                        for offset, unit in enumerate(candidate_only_units):
                            blank_id = -1_000_000_000 - sample_index * 1000 - rank * 10 - offset
                            evidence.image_by_page[blank_id] = _blank_png(
                                evidence.image_by_page[unit]
                            )
                            blank_ids.append(blank_id)
                            blank_units.append(blank_id)
                        joint_state = None
                        blank_state = None
                        try:
                            joint_state = backend.build_state(row.task_text, joint_units)
                            blank_state = backend.build_state(
                                row.task_text, [*top1_units, *blank_units]
                            )
                            h_joint = backend.entropy(joint_state)
                            h_blank = backend.entropy(blank_state)
                        except RuntimeError as error:
                            _release(backend, joint_state)
                            joint_state = None
                            if "exceeds --ctx_limit" not in str(error):
                                raise
                            if rank == 2:
                                break
                            continue
                        finally:
                            _release(backend, blank_state)
                        assert joint_state is not None
                        probe = CandidateProbe(rank, h_blank, h_joint, page, score)
                        probes.append(probe)
                        if rank == 2:
                            retained_top2 = joint_state
                        else:
                            _release(backend, joint_state)

                    decision = select_evidence(
                        h_top1=h_top1,
                        probes=probes,
                        gain_threshold=gain_threshold,
                    )
                    if decision.admitted:
                        selected_page = int(decision.selected_page_id)
                        selected_pages = _candidate_units(top1_units, selected_page, evidence)
                        _release(backend, top1_state)
                        top1_state = None
                        if decision.selected_rank == 2 and retained_top2 is not None:
                            final_state = retained_top2
                            retained_top2 = None
                        else:
                            _release(backend, retained_top2)
                            retained_top2 = None
                            final_state = backend.build_state(row.task_text, selected_pages)
                    else:
                        _release(backend, retained_top2)
                        retained_top2 = None

                assert final_state is not None
                answer = backend.generate(final_state)
                serialized_probes = [
                    {
                        "rank": probe.rank,
                        "page": probe.page_id,
                        "retrieval_score": probe.retrieval_score,
                        "h_blank": probe.h_blank,
                        "h_joint": probe.h_joint,
                        "gain": probe.gain,
                    }
                    for probe in probes
                ]
                record = result_row(
                    row=row,
                    answer=answer,
                    first_pages=[top1_page],
                    first_scores=[scores[0]],
                    final_pages=selected_pages,
                    evidence=evidence,
                    original_ids=original_corpus_ids,
                    k=candidate_pool_size,
                    slicing_mode=slicing_mode,
                    gate_passed=decision.admitted,
                    gain=next(
                        (probe.gain for probe in probes if probe.rank == decision.selected_rank),
                        None,
                    ),
                    h_top1=h_top1,
                    selected_rank=decision.selected_rank,
                    selection_reason=decision.reason,
                    candidate_pool_pages=pages,
                    candidate_pool_scores=scores,
                    probes=serialized_probes,
                )
                writer.write(record)
                all_records.append(record)
            finally:
                _release(backend, top1_state)
                if final_state is not top1_state:
                    _release(backend, final_state)
                _release(backend, retained_top2)
                for blank_id in blank_ids:
                    evidence.image_by_page.pop(blank_id, None)

    summary = summary_from_rows(
        all_records, dataset=dataset_name, model=model_name, method="ecf", k=candidate_pool_size
    )
    summary["gain_threshold"] = gain_threshold
    summary["output_csv"] = str(output_path)
    summary_path = (
        output_dir / f"{dataset_name}_{model_name}_ecf_k{candidate_pool_size}_summary.json"
    )
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
