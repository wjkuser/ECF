"""Evidence-unit construction for full pages and layout-aware fragments."""

from __future__ import annotations

import json
from collections.abc import Iterator, MutableMapping
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Callable, Sequence

from PIL import Image

from ecf.data.document_splitting import (
    DocumentFragment,
    DocumentSplitter,
    pil_to_png_bytes,
    read_fragment_cache,
)
from ecf.data.loader import Corpus


@dataclass
class EvidenceCorpus:
    corpus_ids: list[str]
    image_bytes: list[bytes]
    page_to_corpus_id: dict[int, str]
    parent_by_page: dict[int, int]
    image_by_page: MutableMapping[int, bytes]
    labels_by_page: dict[int, str]
    bbox_by_page: dict[int, tuple[int, int, int, int]]
    expander: Callable[[Sequence[int]], list[int]] | None = None

    def expand(self, pages: Sequence[int]) -> list[int]:
        expanded = [int(page) for page in pages] if self.expander is None else self.expander(pages)
        return list(dict.fromkeys(int(page) for page in expanded))


class LazyImageMap(MutableMapping[int, bytes]):
    """Byte mapping that opens cached fragment PNGs only when selected."""

    def __init__(self, loaded: dict[int, bytes], paths: dict[int, Path]) -> None:
        self.loaded = loaded
        self.paths = paths

    def __getitem__(self, key: int) -> bytes:
        key = int(key)
        if key not in self.loaded:
            self.loaded[key] = self.paths[key].read_bytes()
        return self.loaded[key]

    def __setitem__(self, key: int, value: bytes) -> None:
        self.loaded[int(key)] = value

    def __delitem__(self, key: int) -> None:
        key = int(key)
        removed = self.loaded.pop(key, None)
        path = self.paths.pop(key, None)
        if removed is None and path is None:
            raise KeyError(key)

    def __iter__(self) -> Iterator[int]:
        return iter(self.loaded.keys() | self.paths.keys())

    def __len__(self) -> int:
        return len(self.loaded.keys() | self.paths.keys())


def _fragments(
    *,
    corpus_id: str,
    blob: bytes,
    splitter: DocumentSplitter | None,
    cache_dir: Path,
) -> list[DocumentFragment]:
    cached = read_fragment_cache(cache_dir, corpus_id)
    if cached is not None:
        return cached
    if splitter is None:
        raise FileNotFoundError(
            f"No cached fragments for {corpus_id!r} under {cache_dir}. "
            "Run ecf-build-cache or allow automatic cache construction."
        )
    with Image.open(BytesIO(blob)) as image:
        return splitter.split_image(image.convert("RGB"), source_key=corpus_id)


def original_evidence(corpus: Corpus) -> EvidenceCorpus:
    page_to_id = {index + 1: corpus_id for index, corpus_id in enumerate(corpus.ids)}
    image_by_page = {index + 1: blob for index, blob in enumerate(corpus.image_bytes)}
    return EvidenceCorpus(
        corpus_ids=list(corpus.ids),
        image_bytes=list(corpus.image_bytes),
        page_to_corpus_id=page_to_id,
        parent_by_page={page: page for page in page_to_id},
        image_by_page=image_by_page,
        labels_by_page={page: "Page" for page in page_to_id},
        bbox_by_page={},
    )


def _page_units(
    *,
    parent_page: int,
    corpus_id: str,
    blob: bytes,
    splitter: DocumentSplitter | None,
    cache_dir: Path,
    first_unit: int,
) -> list[tuple[int, str, int, bytes, str, tuple[int, int, int, int]]]:
    fragments = _fragments(
        corpus_id=corpus_id,
        blob=blob,
        splitter=splitter,
        cache_dir=cache_dir,
    )
    units = []
    for offset, fragment in enumerate(fragments):
        units.append(
            (
                first_unit + offset,
                f"{corpus_id}#frag{fragment.index:02d}",
                parent_page,
                pil_to_png_bytes(fragment.image),
                ",".join(fragment.labels),
                fragment.bbox,
            )
        )
    with Image.open(BytesIO(blob)) as image:
        size = image.size
    units.append(
        (
            first_unit + len(fragments),
            corpus_id,
            parent_page,
            blob,
            "Page",
            (0, 0, size[0], size[1]),
        )
    )
    return units


def pre_retrieval_evidence(
    corpus: Corpus,
    *,
    cache_dir: Path,
    splitter: DocumentSplitter | None,
) -> EvidenceCorpus:
    units = []
    for parent_page, (corpus_id, blob) in enumerate(zip(corpus.ids, corpus.image_bytes), start=1):
        units.extend(
            _page_units(
                parent_page=parent_page,
                corpus_id=corpus_id,
                blob=blob,
                splitter=splitter,
                cache_dir=cache_dir,
                first_unit=len(units) + 1,
            )
        )
    return EvidenceCorpus(
        corpus_ids=[unit[1] for unit in units],
        image_bytes=[unit[3] for unit in units],
        page_to_corpus_id={unit[0]: unit[1] for unit in units},
        parent_by_page={unit[0]: unit[2] for unit in units},
        image_by_page={unit[0]: unit[3] for unit in units},
        labels_by_page={unit[0]: unit[4] for unit in units},
        bbox_by_page={unit[0]: unit[5] for unit in units},
    )


def lazy_pre_retrieval_evidence(
    corpus: Corpus,
    *,
    cache_dir: Path,
    splitter: DocumentSplitter | None,
) -> EvidenceCorpus:
    """Build the same ordered evidence catalog without decoding every crop."""
    corpus_ids: list[str] = []
    page_to_id: dict[int, str] = {}
    parent_by_page: dict[int, int] = {}
    loaded: dict[int, bytes] = {}
    paths: dict[int, Path] = {}
    labels: dict[int, str] = {}
    bboxes: dict[int, tuple[int, int, int, int]] = {}
    next_page = 1
    for parent_page, (corpus_id, blob) in enumerate(zip(corpus.ids, corpus.image_bytes), start=1):
        page_dir = cache_dir / "".join(
            character if character.isalnum() or character in "-_." else "_"
            for character in corpus_id
        )
        metadata_path = page_dir / "fragments.json"
        if not metadata_path.is_file():
            if splitter is None:
                raise FileNotFoundError(f"Missing fragment metadata: {metadata_path}")
            with Image.open(BytesIO(blob)) as image:
                splitter.split_image(image.convert("RGB"), source_key=corpus_id)
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for fragment in metadata.get("fragments", []):
            page = next_page
            next_page += 1
            fragment_id = f"{corpus_id}#frag{int(fragment['index']):02d}"
            corpus_ids.append(fragment_id)
            page_to_id[page] = fragment_id
            parent_by_page[page] = parent_page
            paths[page] = page_dir / str(fragment["image"])
            labels[page] = ",".join(str(value) for value in fragment.get("labels", []))
            bboxes[page] = tuple(int(value) for value in fragment["bbox"])
        page = next_page
        next_page += 1
        corpus_ids.append(corpus_id)
        page_to_id[page] = corpus_id
        parent_by_page[page] = parent_page
        loaded[page] = blob
        labels[page] = "Page"
        bboxes[page] = (0, 0, 0, 0)
    return EvidenceCorpus(
        corpus_ids=corpus_ids,
        image_bytes=[],
        page_to_corpus_id=page_to_id,
        parent_by_page=parent_by_page,
        image_by_page=LazyImageMap(loaded, paths),
        labels_by_page=labels,
        bbox_by_page=bboxes,
    )


def post_retrieval_evidence(
    corpus: Corpus,
    *,
    cache_dir: Path,
    splitter: DocumentSplitter | None,
) -> EvidenceCorpus:
    evidence = original_evidence(corpus)
    expanded_by_parent: dict[int, list[int]] = {}
    next_page = len(corpus.ids) + 1

    def expand(parent_pages: Sequence[int]) -> list[int]:
        nonlocal next_page
        output: list[int] = []
        for parent_page in parent_pages:
            parent = int(parent_page)
            if parent not in expanded_by_parent:
                corpus_id = corpus.ids[parent - 1]
                blob = corpus.image_bytes[parent - 1]
                units = _page_units(
                    parent_page=parent,
                    corpus_id=corpus_id,
                    blob=blob,
                    splitter=splitter,
                    cache_dir=cache_dir,
                    first_unit=next_page,
                )
                next_page += len(units)
                expanded_by_parent[parent] = [unit[0] for unit in units]
                for page, unit_id, parent_id, image, label, bbox in units:
                    evidence.page_to_corpus_id[page] = unit_id
                    evidence.parent_by_page[page] = parent_id
                    evidence.image_by_page[page] = image
                    evidence.labels_by_page[page] = label
                    evidence.bbox_by_page[page] = bbox
            output.extend(expanded_by_parent[parent])
        return output

    evidence.expander = expand
    return evidence


def build_evidence_corpus(
    corpus: Corpus,
    *,
    mode: str,
    cache_dir: Path,
    build_missing_cache: bool,
    max_fragments: int = 3,
    min_area_ratio: float = 0.03,
    min_side_px: int = 96,
    padding_px: int = 8,
    lazy_images: bool = False,
) -> EvidenceCorpus:
    if mode == "none":
        return original_evidence(corpus)
    splitter = (
        DocumentSplitter(
            max_fragments_per_page=max_fragments,
            min_area_ratio=min_area_ratio,
            min_side_px=min_side_px,
            padding_px=padding_px,
            cache_dir=cache_dir,
        )
        if build_missing_cache
        else None
    )
    if mode == "pre_retrieval":
        if lazy_images:
            return lazy_pre_retrieval_evidence(corpus, cache_dir=cache_dir, splitter=splitter)
        return pre_retrieval_evidence(corpus, cache_dir=cache_dir, splitter=splitter)
    if mode == "post_retrieval":
        return post_retrieval_evidence(corpus, cache_dir=cache_dir, splitter=splitter)
    raise ValueError(f"Unknown slicing mode: {mode}")
