import json
from io import BytesIO
from pathlib import Path

from PIL import Image

from ecf.config import DATASETS, default_fragment_cache_dir
from ecf.data.evidence import LazyImageMap, lazy_pre_retrieval_evidence
from ecf.data.loader import Corpus, format_generation_prompt, format_task_prompt


def test_shared_prompt_wrapper() -> None:
    task = format_task_prompt("What is shown?", DATASETS["chartqa"])
    assert task.endswith("Output only the short answer.")
    assert format_generation_prompt(task) == f"\nQuestion: {task}\nAnswer:"


def test_fragment_cache_defaults_to_dataset() -> None:
    assert default_fragment_cache_dir(Path("dataset")) == Path("dataset/fragment_cache")


def test_document_dataset_slicing_defaults() -> None:
    assert DATASETS["chartqa"].default_slicing == "none"
    assert DATASETS["docvqa"].default_slicing == "pre_retrieval"
    assert DATASETS["infovqa"].default_slicing == "pre_retrieval"
    assert DATASETS["tatdqa"].default_slicing == "pre_retrieval"


def test_replay_catalog_loads_fragment_bytes_lazily(tmp_path: Path) -> None:
    source = BytesIO()
    Image.new("RGB", (20, 10), "white").save(source, format="PNG")
    page_dir = tmp_path / "page.png"
    page_dir.mkdir()
    fragment_path = page_dir / "fragment_001.png"
    Image.new("RGB", (8, 8), "black").save(fragment_path)
    (page_dir / "fragments.json").write_text(
        json.dumps(
            {
                "fragments": [
                    {
                        "index": 1,
                        "bbox": [0, 0, 8, 8],
                        "labels": ["Text"],
                        "image": fragment_path.name,
                    }
                ]
            }
        )
    )
    evidence = lazy_pre_retrieval_evidence(
        Corpus(("page.png",), (source.getvalue(),)), cache_dir=tmp_path, splitter=None
    )
    assert evidence.corpus_ids == ["page.png#frag01", "page.png"]
    assert isinstance(evidence.image_by_page, LazyImageMap)
    assert 1 not in evidence.image_by_page.loaded
    assert evidence.image_by_page[1] == fragment_path.read_bytes()
