"""VisRAG-Ret loading + retrieval helpers used by both front-ends.

Kept independent of LLaDA2.0-Uni so PDF / ChartQA entries can swap or share
this layer without touching the generator side.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

# Standard VisRAG retrieval prompt prefix (mirrors the model's training format).
RETRIEVAL_INSTRUCTION = "Represent this query for retrieving relevant document: "


def weighted_mean_pooling(hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    weighted_mask = attention_mask * attention_mask.cumsum(dim=1)
    summed = torch.sum(hidden * weighted_mask.unsqueeze(-1).float(), dim=1)
    denom = weighted_mask.sum(dim=1, keepdim=True).float()
    return summed / denom


@torch.no_grad()
def encode_retrieval(
    model: AutoModel,
    tokenizer: AutoTokenizer,
    text_or_image_list: Sequence[object],
) -> torch.Tensor:
    if not text_or_image_list:
        raise ValueError("text_or_image_list must not be empty.")
    if isinstance(text_or_image_list[0], str):
        inputs = {
            "text": list(text_or_image_list),
            "image": [None] * len(text_or_image_list),
            "tokenizer": tokenizer,
        }
    else:
        inputs = {
            "text": [""] * len(text_or_image_list),
            "image": list(text_or_image_list),
            "tokenizer": tokenizer,
        }
    outputs = model(**inputs)
    reps = weighted_mean_pooling(outputs.last_hidden_state, outputs.attention_mask)
    return F.normalize(reps, p=2, dim=1).detach().cpu()


def load_retriever(ret_model_path: str, device: torch.device) -> Tuple[AutoTokenizer, AutoModel]:
    print("Loading VisRAG-Ret...")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(ret_model_path, trust_remote_code=True)
    model = AutoModel.from_pretrained(
        ret_model_path,
        trust_remote_code=True,
        attn_implementation="sdpa",
        torch_dtype=dtype,
    )
    model.eval().to(device)
    return tokenizer, model


@torch.no_grad()
def retrieve_topk_pages(
    query: str,
    topk: int,
    doc_reps: torch.Tensor,
    ret_model: AutoModel,
    ret_tokenizer: AutoTokenizer,
) -> Tuple[List[int], List[float]]:
    if topk <= 0:
        raise ValueError("topk must be >= 1.")
    if doc_reps.shape[0] == 0:
        raise ValueError("No document pages are available for retrieval.")

    topk = min(topk, int(doc_reps.shape[0]))
    query_with_instruction = RETRIEVAL_INSTRUCTION + query
    query_rep = encode_retrieval(ret_model, ret_tokenizer, [query_with_instruction])
    sims = torch.matmul(query_rep, doc_reps.T).squeeze(0)
    scores, indices = torch.topk(sims, k=topk)
    page_numbers = [int(i) + 1 for i in indices.tolist()]
    return page_numbers, [float(s) for s in scores.tolist()]
