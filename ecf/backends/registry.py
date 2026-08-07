"""Model backend registry."""

from __future__ import annotations

from ecf.backends.base import BackendConfig, DLMBackend


def create_backend(name: str, config: BackendConfig, image_by_page) -> DLMBackend:
    if name == "llada2uni":
        from ecf.backends.llada2_uni import LLaDA2UniBackend

        return LLaDA2UniBackend(config, image_by_page)
    if name == "llada_v":
        from ecf.backends.llada_v import LLaDAVBackend

        return LLaDAVBackend(config, image_by_page)
    if name == "dream_vl":
        from ecf.backends.dream_vl import DreamVLBackend

        return DreamVLBackend(config, image_by_page)
    raise KeyError(f"Unknown model backend: {name}")
