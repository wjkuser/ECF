"""Typed experiment configuration and public dataset/model defaults."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

MethodName = Literal["ecf", "fixed_topk"]
ModelName = Literal["llada2uni", "llada_v", "dream_vl"]
SlicingMode = Literal["none", "post_retrieval", "pre_retrieval"]


@dataclass(frozen=True)
class DatasetSpec:
    key: str
    directory_name: str
    prompt_subject: str
    default_slicing: SlicingMode = "none"
    answer_instruction: str = "Output only the short answer."


DATASETS = {
    "chartqa": DatasetSpec("chartqa", "ChartQA-Ret-Test-2500", "chart"),
    "infochartqa": DatasetSpec("infochartqa", "InfoChartQA-Ret-Test-2500", "chart"),
    "docvqa": DatasetSpec("docvqa", "DocVQA-Ret-Test-2500", "document", "pre_retrieval"),
    "infovqa": DatasetSpec("infovqa", "InfoVQA-Ret-Test-2500", "infographic", "pre_retrieval"),
    "tatdqa": DatasetSpec("tatdqa", "TATDQA-Ret-Test-2500", "document", "pre_retrieval"),
}


@dataclass(frozen=True)
class ModelSpec:
    key: ModelName
    hf_id: str
    answer_length: int
    steps: int
    block_length: int
    ecf_temperature: float
    fixed_topk_temperature: float


MODELS = {
    "llada2uni": ModelSpec("llada2uni", "inclusionAI/LLaDA2.0-Uni", 8, 32, 32, 0.0, 0.0),
    "llada_v": ModelSpec("llada_v", "GSAI-ML/LLaDA-V", 8, 8, 8, 0.0, 0.0),
    # The 0.1 fixed-topk value reproduces the released baseline protocol.
    "dream_vl": ModelSpec("dream_vl", "Dream-org/Dream-VL-7B", 8, 8, 8, 0.0, 0.1),
}


def default_dataset_dir(data_root: Path, dataset: str) -> Path:
    return data_root / DATASETS[dataset].directory_name


def default_fragment_cache_dir(dataset_dir: Path) -> Path:
    return dataset_dir / "fragment_cache"
