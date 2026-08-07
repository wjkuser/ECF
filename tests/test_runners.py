from io import BytesIO
from pathlib import Path

import torch
from PIL import Image

from ecf.backends.base import BackendConfig, DLMBackend, DLMState
from ecf.data.evidence import EvidenceCorpus
from ecf.data.loader import EvalRow
from ecf.evaluation.ecf import run_ecf
from ecf.evaluation.fixed_topk import run_fixed_topk


def image_bytes() -> bytes:
    output = BytesIO()
    Image.new("RGB", (16, 12), "white").save(output, format="PNG")
    return output.getvalue()


def evidence() -> EvidenceCorpus:
    blobs = [image_bytes() for _ in range(3)]
    return EvidenceCorpus(
        corpus_ids=["c1", "c2", "c3"],
        image_bytes=blobs,
        page_to_corpus_id={1: "c1", 2: "c2", 3: "c3"},
        parent_by_page={1: 1, 2: 2, 3: 3},
        image_by_page={1: blobs[0], 2: blobs[1], 3: blobs[2]},
        labels_by_page={1: "Page", 2: "Page", 3: "Page"},
        bbox_by_page={},
    )


class MockBackend(DLMBackend):
    def __init__(self, corpus: EvidenceCorpus) -> None:
        super().__init__(BackendConfig("mock", None, "cpu"), corpus.image_by_page)

    def build_state(self, task_text, page_ids):
        return DLMState(task_text, tuple(page_ids), None)

    def entropy(self, state):
        if any(page < 0 for page in state.page_ids):
            return 3.0
        return {(1,): 2.5, (1, 2): 2.0, (1, 3): 1.0}[state.page_ids]

    def generate(self, state):
        return "correct" if 3 in state.page_ids else "wrong"


def row() -> EvalRow:
    return EvalRow("q1", "question", "task", ("c3",), ("correct",))


def test_ecf_uses_generalized_lower_rank_policy(tmp_path: Path) -> None:
    corpus = evidence()
    summary = run_ecf(
        rows=[row()],
        original_corpus_ids=["c1", "c2", "c3"],
        evidence=corpus,
        retrieval_indices=torch.tensor([[0, 1, 2]]),
        retrieval_scores=torch.tensor([[0.9, 0.8, 0.7]]),
        backend=MockBackend(corpus),
        model_name="mock",
        dataset_name="mockset",
        slicing_mode="none",
        candidate_pool_size=3,
        gain_threshold=0.0,
        output_dir=tmp_path,
        resume=False,
    )
    assert summary["answer_accuracy"] == 1.0
    text = (tmp_path / "mockset_mock_ecf_k3_results.csv").read_text()
    assert "c1 | c3" in text


def test_fixed_topk_runs_every_k(tmp_path: Path) -> None:
    corpus = evidence()
    summary = run_fixed_topk(
        rows=[row()],
        original_corpus_ids=["c1", "c2", "c3"],
        evidence=corpus,
        retrieval_indices=torch.tensor([[0, 1, 2]]),
        retrieval_scores=torch.tensor([[0.9, 0.8, 0.7]]),
        backend=MockBackend(corpus),
        model_name="mock",
        dataset_name="mockset",
        slicing_mode="none",
        max_k=3,
        output_dir=tmp_path,
        resume=False,
    )
    assert set(summary["topks"]) == {"1", "2", "3"}
    assert all(
        (tmp_path / f"mockset_mock_fixed_topk_k{k}_results.csv").is_file() for k in range(1, 4)
    )
