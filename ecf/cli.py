"""Unified command-line interface for ECF and fixed top-k evaluation."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import torch

from ecf.backends.base import BackendConfig
from ecf.backends.llada2.model_io import disable_transformers_flash_attention_import
from ecf.backends.registry import create_backend
from ecf.config import DATASETS, MODELS, default_dataset_dir, default_fragment_cache_dir
from ecf.data.evidence import build_evidence_corpus
from ecf.data.loader import load_dataset
from ecf.data.retrieval import load_replay, retrieve_all, write_replay
from ecf.evaluation.ecf import run_ecf
from ecf.evaluation.fixed_topk import run_fixed_topk

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", required=True, type=str.lower, choices=("ecf", "fixed_topk"))
    parser.add_argument("--model", required=True, choices=sorted(MODELS))
    parser.add_argument("--dataset", required=True, choices=sorted(DATASETS))
    parser.add_argument(
        "--data-root", type=Path, default=Path(os.getenv("ECF_DATA_ROOT", PROJECT_ROOT / "data"))
    )
    parser.add_argument("--dataset-dir", type=Path)
    parser.add_argument(
        "--models-root",
        type=Path,
        default=Path(os.getenv("ECF_MODELS_ROOT", PROJECT_ROOT / "models")),
    )
    parser.add_argument("--model-path")
    parser.add_argument("--model-source", type=Path)
    parser.add_argument("--retriever-path")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "outputs")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--k", type=int, default=3, help="Candidate-pool size or maximum fixed top-k."
    )
    parser.add_argument("--gain-threshold", type=float, default=0.0)
    parser.add_argument(
        "--slicing", choices=("auto", "none", "pre_retrieval", "post_retrieval"), default="auto"
    )
    parser.add_argument("--fragment-cache", type=Path)
    parser.add_argument("--max-fragments", type=int, default=3)
    parser.add_argument("--fragment-min-area-ratio", type=float, default=0.03)
    parser.add_argument("--fragment-min-side-px", type=int, default=96)
    parser.add_argument("--fragment-padding-px", type=int, default=8)
    parser.add_argument("--retrieval-replay", type=Path)
    parser.add_argument("--retrieval-output", type=Path)
    parser.add_argument("--retrieval-only", action="store_true")
    parser.add_argument("--retrieval-batch-size", type=int, default=16)
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--answer-length", type=int)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--block-length", type=int)
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--accept-threshold", type=float, default=0.95)
    parser.add_argument(
        "--remasking", choices=("low_confidence", "random"), default="low_confidence"
    )
    parser.add_argument("--single-max-pixels", type=int, default=800 * 800)
    parser.add_argument("--image-resolution")
    parser.add_argument("--disable-dynamic-resolution", action="store_true")
    parser.add_argument("--context-limit", type=int, default=8192)
    parser.add_argument("--context-safety", type=int, default=256)
    parser.add_argument("--prune-ratio", type=float, default=0.30)
    parser.add_argument("--prune-strategy", type=int, choices=(1, 2), default=2)
    parser.add_argument("--prune-threshold", type=float, default=0.1)
    parser.add_argument("--debug", action="store_true")
    return parser


def _local_or_hf(models_root: Path, hf_id: str) -> str:
    local = models_root / hf_id
    return str(local.resolve()) if local.is_dir() else hf_id


def _source_path(args: argparse.Namespace) -> Path | None:
    if args.model_source is not None:
        return args.model_source.expanduser().resolve()
    if args.model == "llada2uni":
        return (PROJECT_ROOT / "third_party" / "LLaDA2.0-Uni").resolve()
    if args.model == "llada_v":
        return (PROJECT_ROOT / "third_party" / "LLaDA-V" / "train").resolve()
    return None


def _slicing_mode(args: argparse.Namespace) -> str:
    if args.slicing != "auto":
        return args.slicing
    return DATASETS[args.dataset].default_slicing if args.method == "ecf" else "none"


def validate(args: argparse.Namespace) -> None:
    if args.k < 1:
        raise ValueError("--k must be at least 1")
    if args.answer_length is not None and args.answer_length < 1:
        raise ValueError("--answer-length must be positive")
    if args.steps is not None and args.steps < 1:
        raise ValueError("--steps must be positive")
    if not 0 <= args.prune_ratio < 1:
        raise ValueError("--prune-ratio must be in [0, 1)")


def main(argv: list[str] | None = None) -> None:
    args = _parser().parse_args(argv)
    validate(args)
    disable_transformers_flash_attention_import()
    dataset_spec = DATASETS[args.dataset]
    model_spec = MODELS[args.model]
    dataset_dir = (
        (args.dataset_dir or default_dataset_dir(args.data_root, args.dataset))
        .expanduser()
        .resolve()
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    slicing_mode = _slicing_mode(args)
    cache_was_explicit = args.fragment_cache is not None
    fragment_cache = (
        (args.fragment_cache or default_fragment_cache_dir(dataset_dir)).expanduser().resolve()
    )

    original_corpus, rows = load_dataset(dataset_dir, dataset_spec)
    if args.max_samples > 0:
        rows = rows[: args.max_samples]
    evidence = build_evidence_corpus(
        original_corpus,
        mode=slicing_mode,
        cache_dir=fragment_cache,
        build_missing_cache=slicing_mode != "none" and not cache_was_explicit,
        max_fragments=args.max_fragments,
        min_area_ratio=args.fragment_min_area_ratio,
        min_side_px=args.fragment_min_side_px,
        padding_px=args.fragment_padding_px,
        lazy_images=args.retrieval_replay is not None,
    )

    device = torch.device(args.device)
    retriever_path = args.retriever_path or _local_or_hf(args.models_root, "openbmb/VisRAG-Ret")
    if args.retrieval_replay:
        indices, scores = load_replay(
            args.retrieval_replay.expanduser().resolve(), rows, evidence, args.k
        )
    else:
        indices, scores = retrieve_all(
            rows=rows,
            evidence=evidence,
            model_path=retriever_path,
            device=device,
            topk=args.k,
            batch_size=args.retrieval_batch_size,
        )
    retrieval_output = (
        args.retrieval_output
        or output_dir / f"{args.dataset}_{slicing_mode}_retrieval_top{args.k}.csv"
    )
    if not args.retrieval_replay or args.retrieval_output:
        write_replay(retrieval_output.expanduser().resolve(), rows, evidence, indices, scores)
    if args.retrieval_only:
        return

    temperature = args.temperature
    if temperature is None:
        temperature = (
            model_spec.ecf_temperature
            if args.method == "ecf"
            else model_spec.fixed_topk_temperature
        )
    backend_config = BackendConfig(
        model_path=args.model_path or _local_or_hf(args.models_root, model_spec.hf_id),
        source_path=_source_path(args),
        device=args.device,
        answer_length=args.answer_length or model_spec.answer_length,
        steps=args.steps or model_spec.steps,
        block_length=args.block_length or model_spec.block_length,
        temperature=temperature,
        remasking=args.remasking,
        accept_threshold=args.accept_threshold,
        single_max_pixels=args.single_max_pixels,
        image_resolution=args.image_resolution,
        dynamic_resolution=not args.disable_dynamic_resolution,
        context_limit=args.context_limit,
        context_safety=args.context_safety,
        prune_ratio=args.prune_ratio,
        prune_strategy=args.prune_strategy,
        prune_threshold=args.prune_threshold,
        debug=args.debug,
    )
    run_config = {
        "method": args.method,
        "model": args.model,
        "dataset": args.dataset,
        "k": args.k,
        "slicing": slicing_mode,
        "answer_length": backend_config.answer_length,
        "steps": backend_config.steps,
        "block_length": backend_config.block_length,
        "temperature": backend_config.temperature,
        "gain_threshold": args.gain_threshold,
        "num_examples": len(rows),
    }
    (output_dir / "run_config.json").write_text(json.dumps(run_config, indent=2), encoding="utf-8")

    backend = create_backend(args.model, backend_config, evidence.image_by_page)
    try:
        common = dict(
            rows=rows,
            original_corpus_ids=original_corpus.ids,
            evidence=evidence,
            retrieval_indices=indices,
            retrieval_scores=scores,
            backend=backend,
            model_name=args.model,
            dataset_name=args.dataset,
            slicing_mode=slicing_mode,
            output_dir=output_dir,
            resume=args.resume,
        )
        if args.method == "ecf":
            summary = run_ecf(
                **common,
                candidate_pool_size=args.k,
                gain_threshold=args.gain_threshold,
            )
        else:
            summary = run_fixed_topk(**common, max_k=args.k)
        print(json.dumps(summary, indent=2))
    finally:
        backend.close()


if __name__ == "__main__":
    main()
