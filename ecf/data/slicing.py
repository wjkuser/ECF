"""Build a reusable layout-fragment cache for a unified dataset."""

from __future__ import annotations

import argparse
from io import BytesIO
from pathlib import Path

from PIL import Image
from tqdm import tqdm

from ecf.config import default_fragment_cache_dir
from ecf.data.document_splitting import DocumentSplitter
from ecf.data.loader import load_corpus


def build_fragment_cache(
    dataset_dir: Path,
    cache_dir: Path | None = None,
    *,
    max_fragments: int = 3,
    min_area_ratio: float = 0.03,
    min_side_px: int = 96,
    padding_px: int = 8,
) -> Path:
    dataset_dir = dataset_dir.expanduser().resolve()
    cache_dir = (cache_dir or default_fragment_cache_dir(dataset_dir)).expanduser().resolve()
    corpus = load_corpus(dataset_dir)
    splitter = DocumentSplitter(
        max_fragments_per_page=max_fragments,
        min_area_ratio=min_area_ratio,
        min_side_px=min_side_px,
        padding_px=padding_px,
        cache_dir=cache_dir,
    )
    for corpus_id, blob in tqdm(zip(corpus.ids, corpus.image_bytes), total=len(corpus.ids)):
        with Image.open(BytesIO(blob)) as image:
            splitter.split_image(image.convert("RGB"), source_key=corpus_id)
    return cache_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--max-fragments", type=int, default=3)
    parser.add_argument("--min-area-ratio", type=float, default=0.03)
    parser.add_argument("--min-side-px", type=int, default=96)
    parser.add_argument("--padding-px", type=int, default=8)
    args = parser.parse_args()
    result = build_fragment_cache(
        args.dataset_dir,
        args.cache_dir,
        max_fragments=args.max_fragments,
        min_area_ratio=args.min_area_ratio,
        min_side_px=args.min_side_px,
        padding_px=args.padding_px,
    )
    print(result)


if __name__ == "__main__":
    main()
