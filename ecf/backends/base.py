"""Backend contract shared by all masked multimodal DLMs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


@dataclass
class DLMState:
    prompt: str
    page_ids: tuple[int, ...]
    payload: Any


@dataclass(frozen=True)
class BackendConfig:
    model_path: str
    source_path: Path | None
    device: str
    answer_length: int = 8
    steps: int = 8
    block_length: int = 8
    temperature: float = 0.0
    remasking: str = "low_confidence"
    accept_threshold: float = 0.95
    single_max_pixels: int = 800 * 800
    image_resolution: str | None = None
    dynamic_resolution: bool = True
    context_limit: int = 8192
    context_safety: int = 256
    prune_ratio: float = 0.30
    prune_strategy: int = 2
    prune_threshold: float = 0.1
    debug: bool = False


class DLMBackend(ABC):
    def __init__(self, config: BackendConfig, image_by_page: Mapping[int, bytes]) -> None:
        self.config = config
        self.image_by_page = image_by_page

    @abstractmethod
    def build_state(self, prompt: str, page_ids: Sequence[int]) -> DLMState:
        raise NotImplementedError

    @abstractmethod
    def entropy(self, state: DLMState) -> float:
        raise NotImplementedError

    @abstractmethod
    def generate(self, state: DLMState) -> str:
        raise NotImplementedError

    def generate_fixed(self, task_text: str, page_ids: Sequence[int]) -> str:
        state = self.build_state(task_text, page_ids)
        try:
            return self.generate(state)
        finally:
            self.release(state)

    def release(self, state: DLMState | None) -> None:
        if state is not None:
            del state

    def close(self) -> None:
        pass
