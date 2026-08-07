"""VisRAG retrieval, replay, and cache helpers."""

from __future__ import annotations

import csv
from io import BytesIO
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from tqdm import tqdm

from ecf.data.evidence import EvidenceCorpus
from ecf.data.loader import EvalRow
from ecf.data.visrag import encode_retrieval, load_retriever

RETRIEVAL_INSTRUCTION = "Represent this query for retrieving relevant documents: "


def retrieve_all(
    *,
    rows: Sequence[EvalRow],
    evidence: EvidenceCorpus,
    model_path: str,
    device: torch.device,
    topk: int,
    batch_size: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    tokenizer, model = load_retriever(model_path, device)
    image_chunks = []
    for start in tqdm(range(0, len(evidence.corpus_ids), batch_size), desc="corpus retrieval"):
        images = []
        try:
            for blob in evidence.image_bytes[start : start + batch_size]:
                images.append(Image.open(BytesIO(blob)).convert("RGB"))
            image_chunks.append(encode_retrieval(model, tokenizer, images))
        finally:
            for image in images:
                image.close()
    document_embeddings = torch.cat(image_chunks).cpu()
    query_chunks = []
    for start in tqdm(range(0, len(rows), batch_size), desc="query retrieval"):
        queries = [
            RETRIEVAL_INSTRUCTION + row.retrieval_text for row in rows[start : start + batch_size]
        ]
        query_chunks.append(encode_retrieval(model, tokenizer, queries))
    similarities = torch.matmul(torch.cat(query_chunks), document_embeddings.T)
    scores, indices = torch.topk(similarities, k=min(topk, similarities.shape[1]), dim=1)
    del model, tokenizer, document_embeddings, similarities
    return indices.cpu(), scores.cpu()


def write_replay(
    path: Path,
    rows: Sequence[EvalRow],
    evidence: EvidenceCorpus,
    indices: torch.Tensor,
    scores: torch.Tensor,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("Query_ID", "Retrieved_Corpus_Ids", "Retrieved_VisRAG_Scores"),
        )
        writer.writeheader()
        for row, row_indices, row_scores in zip(rows, indices, scores):
            pages = [int(index) + 1 for index in row_indices.tolist()]
            writer.writerow(
                {
                    "Query_ID": row.query_id,
                    "Retrieved_Corpus_Ids": " | ".join(
                        evidence.page_to_corpus_id[page] for page in pages
                    ),
                    "Retrieved_VisRAG_Scores": " | ".join(
                        f"{float(score):.9g}" for score in row_scores
                    ),
                }
            )


def load_replay(
    path: Path,
    rows: Sequence[EvalRow],
    evidence: EvidenceCorpus,
    topk: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    id_to_index = {corpus_id: index for index, corpus_id in enumerate(evidence.corpus_ids)}
    by_query: dict[str, tuple[list[int], list[float]]] = {}
    with path.open(newline="", encoding="utf-8") as handle:
        for record in csv.DictReader(handle):
            ids = [
                value.strip()
                for value in record["Retrieved_Corpus_Ids"].split("|")
                if value.strip()
            ]
            raw_scores = [
                value.strip()
                for value in record.get("Retrieved_VisRAG_Scores", "").split("|")
                if value.strip()
            ]
            if len(ids) < topk:
                raise ValueError(
                    f"Replay row {record['Query_ID']} has fewer than {topk} candidates"
                )
            indices = [id_to_index[corpus_id] for corpus_id in ids[:topk]]
            scores = (
                [float(value) for value in raw_scores[:topk]]
                if len(raw_scores) >= topk
                else [float("nan")] * topk
            )
            by_query[record["Query_ID"]] = (indices, scores)
    missing = [row.query_id for row in rows if row.query_id not in by_query]
    if missing:
        raise KeyError(f"Replay is missing query IDs, examples: {missing[:5]}")
    return (
        torch.tensor([by_query[row.query_id][0] for row in rows], dtype=torch.long),
        torch.tensor([by_query[row.query_id][1] for row in rows], dtype=torch.float32),
    )
