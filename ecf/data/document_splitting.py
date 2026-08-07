"""Optional document-layout splitting for full-page document images.

This module is intentionally independent from the retrieval / denoising workflow.
It wraps Surya layout detection, crops detected regions, and merges very small
or excessive regions so downstream code can treat each crop as an evidence unit.

Downstream eval scripts may also attach the uncropped source page alongside the
fragment crops so models can still access full-page context when needed.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from PIL import Image

BBox = Tuple[int, int, int, int]


@dataclass
class DocumentFragment:
    index: int
    bbox: BBox
    labels: List[str]
    image: Image.Image
    source_key: str = ""


@dataclass
class _Region:
    bbox: BBox
    labels: List[str]


def pil_to_png_bytes(image: Image.Image) -> bytes:
    with BytesIO() as buf:
        image.save(buf, format="PNG")
        return buf.getvalue()


def fragment_cache_page_dir(cache_dir: Path, source_key: str) -> Path:
    safe = "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in source_key)
    return cache_dir / safe


def read_fragment_cache(cache_dir: Path, source_key: str) -> Optional[List[DocumentFragment]]:
    """Load precomputed fragment crops from ``cache_dir/<source_key>/fragments.json``."""
    page_dir = fragment_cache_page_dir(cache_dir, source_key)
    meta_path = page_dir / "fragments.json"
    if not meta_path.is_file():
        return None
    with meta_path.open("r", encoding="utf-8") as handle:
        meta = json.load(handle)
    fragments: List[DocumentFragment] = []
    for item in meta.get("fragments", []):
        image_path = page_dir / item["image"]
        if not image_path.is_file():
            return None
        fragments.append(
            DocumentFragment(
                index=int(item["index"]),
                bbox=tuple(int(x) for x in item["bbox"]),  # type: ignore[arg-type]
                labels=[str(x) for x in item.get("labels", [])],
                image=Image.open(image_path).convert("RGB"),
                source_key=source_key,
            )
        )
    return fragments or None


def _clamp_bbox(bbox: Sequence[float], width: int, height: int, padding: int = 0) -> Optional[BBox]:
    if len(bbox) != 4:
        return None
    x1, y1, x2, y2 = [float(x) for x in bbox]
    x1 = max(0, min(width, math.floor(x1) - padding))
    y1 = max(0, min(height, math.floor(y1) - padding))
    x2 = max(0, min(width, math.ceil(x2) + padding))
    y2 = max(0, min(height, math.ceil(y2) + padding))
    if x2 <= x1 or y2 <= y1:
        return None
    return int(x1), int(y1), int(x2), int(y2)


def _bbox_area(bbox: BBox) -> int:
    x1, y1, x2, y2 = bbox
    return max(0, x2 - x1) * max(0, y2 - y1)


def _bbox_side_min(bbox: BBox) -> int:
    x1, y1, x2, y2 = bbox
    return min(max(0, x2 - x1), max(0, y2 - y1))


def _bbox_center(bbox: BBox) -> Tuple[float, float]:
    x1, y1, x2, y2 = bbox
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def _bbox_union(a: BBox, b: BBox) -> BBox:
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def _bbox_distance(a: BBox, b: BBox) -> float:
    ax, ay = _bbox_center(a)
    bx, by = _bbox_center(b)
    return math.hypot(ax - bx, ay - by)


def _get_attr_or_key(obj, name: str, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


class DocumentSplitter:
    """Surya-backed page splitter with simple region merging and optional cache."""

    def __init__(
        self,
        *,
        max_fragments_per_page: int = 4,
        min_area_ratio: float = 0.03,
        min_side_px: int = 96,
        padding_px: int = 8,
        cache_dir: Optional[Path] = None,
    ) -> None:
        if max_fragments_per_page <= 0:
            raise ValueError("max_fragments_per_page must be positive.")
        self.max_fragments_per_page = int(max_fragments_per_page)
        self.min_area_ratio = float(min_area_ratio)
        self.min_side_px = int(min_side_px)
        self.padding_px = int(padding_px)
        self.cache_dir = Path(cache_dir).expanduser().resolve() if cache_dir else None
        self._layout_predictor = None

    def split_image(self, image: Image.Image, source_key: str) -> List[DocumentFragment]:
        if self.cache_dir is not None:
            cached = self._read_cache(source_key)
            if cached is not None:
                return cached

        rgb = image.convert("RGB")
        regions = self._detect_regions(rgb)
        if not regions:
            regions = [_Region(bbox=(0, 0, rgb.width, rgb.height), labels=["Page"])]
        regions = self._merge_regions(regions, rgb.width, rgb.height)
        fragments = self._crop_fragments(rgb, source_key, regions)

        if self.cache_dir is not None:
            self._write_cache(source_key, fragments)
        return fragments

    def _load_predictor(self):
        if self._layout_predictor is not None:
            return self._layout_predictor
        try:
            from surya.foundation import FoundationPredictor
            from surya.layout import LayoutPredictor
            from surya.settings import settings
        except Exception as exc:  # pragma: no cover - depends on optional package.
            raise RuntimeError(
                "Document splitting requires surya-ocr in the active environment. "
                "Install it or run with --doc_fragment_mode none."
            ) from exc
        self._layout_predictor = LayoutPredictor(
            FoundationPredictor(checkpoint=settings.LAYOUT_MODEL_CHECKPOINT)
        )
        return self._layout_predictor

    def _detect_regions(self, image: Image.Image) -> List[_Region]:
        predictor = self._load_predictor()
        prediction = predictor([image])[0]
        boxes = _get_attr_or_key(prediction, "bboxes", []) or []
        regions: List[_Region] = []
        for box in boxes:
            raw_bbox = _get_attr_or_key(box, "bbox")
            bbox = _clamp_bbox(raw_bbox or [], image.width, image.height, padding=self.padding_px)
            if bbox is None:
                continue
            label = str(_get_attr_or_key(box, "label", "Unknown") or "Unknown")
            regions.append(_Region(bbox=bbox, labels=[label]))
        return regions

    def _merge_regions(self, regions: List[_Region], width: int, height: int) -> List[_Region]:
        if len(regions) <= 1:
            return regions
        image_area = max(1, width * height)

        def is_too_small(region: _Region) -> bool:
            return (
                _bbox_area(region.bbox) < self.min_area_ratio * image_area
                or _bbox_side_min(region.bbox) < self.min_side_px
            )

        merged = list(regions)
        while len(merged) > 1:
            small_indices = [i for i, region in enumerate(merged) if is_too_small(region)]
            if len(merged) <= self.max_fragments_per_page and not small_indices:
                break
            idx = (
                min(small_indices, key=lambda i: _bbox_area(merged[i].bbox))
                if small_indices
                else min(range(len(merged)), key=lambda i: _bbox_area(merged[i].bbox))
            )
            partner = self._nearest_region_index(merged, idx)
            a = merged[idx]
            b = merged[partner]
            combined = _Region(
                bbox=_bbox_union(a.bbox, b.bbox),
                labels=sorted(set(a.labels + b.labels)),
            )
            for remove_idx in sorted([idx, partner], reverse=True):
                merged.pop(remove_idx)
            merged.append(combined)

        return sorted(merged, key=lambda r: (r.bbox[1], r.bbox[0], r.bbox[3], r.bbox[2]))

    def _nearest_region_index(self, regions: Sequence[_Region], idx: int) -> int:
        region = regions[idx]
        best_i = 0 if idx != 0 else 1
        best_score = float("inf")
        labels = set(region.labels)
        for i, other in enumerate(regions):
            if i == idx:
                continue
            score = _bbox_distance(region.bbox, other.bbox)
            if labels.intersection(other.labels):
                score *= 0.8
            if score < best_score:
                best_score = score
                best_i = i
        return best_i

    def _crop_fragments(
        self,
        image: Image.Image,
        source_key: str,
        regions: Sequence[_Region],
    ) -> List[DocumentFragment]:
        fragments: List[DocumentFragment] = []
        for idx, region in enumerate(regions, start=1):
            crop = image.crop(region.bbox).convert("RGB")
            fragments.append(
                DocumentFragment(
                    index=idx,
                    bbox=region.bbox,
                    labels=list(region.labels),
                    image=crop,
                    source_key=source_key,
                )
            )
        return fragments

    def _cache_paths(self, source_key: str) -> Tuple[Path, Path]:
        assert self.cache_dir is not None
        page_dir = fragment_cache_page_dir(self.cache_dir, source_key)
        return page_dir, page_dir / "fragments.json"

    def _read_cache(self, source_key: str) -> Optional[List[DocumentFragment]]:
        assert self.cache_dir is not None
        return read_fragment_cache(self.cache_dir, source_key)

    def _write_cache(self, source_key: str, fragments: Sequence[DocumentFragment]) -> None:
        page_dir, meta_path = self._cache_paths(source_key)
        page_dir.mkdir(parents=True, exist_ok=True)
        meta: Dict[str, List[Dict[str, object]]] = {"fragments": []}
        for fragment in fragments:
            image_name = f"fragment_{fragment.index:03d}.png"
            fragment.image.save(page_dir / image_name, format="PNG")
            meta["fragments"].append(
                {
                    "index": fragment.index,
                    "bbox": list(fragment.bbox),
                    "labels": list(fragment.labels),
                    "image": image_name,
                }
            )
        with meta_path.open("w", encoding="utf-8") as handle:
            json.dump(meta, handle, indent=2, ensure_ascii=False)
