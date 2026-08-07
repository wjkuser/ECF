"""LLaDA2.0-Uni model I/O: loading, special tokens, device shuffling.

This module is the lowest layer of the workflow: it holds the token-name
constants, the ``SpecialTokenIds`` dataclass, the helpers that resolve those
IDs against a tokenizer/model, and the model-loading entry points used by
both the PDF and the ChartQA front-ends. It deliberately has no dependency
on prompting/image-tokenizer/denoising so the higher layers can import it
without creating cycles.
"""

from __future__ import annotations

import importlib.util
import sys
import types
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# ---------------------------------------------------------------------------
# Token literals (resolved to IDs at runtime via ``resolve_special_tokens``).
# ---------------------------------------------------------------------------

TOKEN_MASK = "<|mask|>"
TOKEN_EOS = "<|endoftext|>"
TOKEN_ROLE_END = "<|role_end|>"
TOKEN_IMAGE_START = "<|image|>"
TOKEN_IMAGE_END = "<|/image|>"
TOKEN_BOI = "<boi>"
TOKEN_ROLE_OPEN = "<role>"
TOKEN_ROLE_CLOSE = "</role>"

# LLaDA2.0-Uni was trained with block-diffusion at this fixed block length;
# all attention masks and denoising loops align to it so the inference
# distribution matches training.
NATIVE_BLOCK_LENGTH = 32


warnings.filterwarnings(
    "ignore",
    message=r".*copying from a non-meta parameter in the checkpoint to a meta parameter.*",
    category=UserWarning,
    module=r"transformers\.modeling_utils",
)


# ---------------------------------------------------------------------------
# Device / flash-attn shims.
# ---------------------------------------------------------------------------


def resolve_device(device_arg: str) -> torch.device:
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available but device is set to {device_arg}.")
    return torch.device(device_arg)


def move_model_to_device(model, target_device, model_name: str) -> None:
    model.to(target_device)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"{model_name} moved to {target_device}.")


def disable_transformers_flash_attention_import() -> None:
    """Neutralize a broken flash-attn install so SDPA can still be used."""
    module_name = "transformers.integrations.flash_attention"
    if module_name in sys.modules:
        return
    fake_module = types.ModuleType(module_name)

    def flash_attention_forward(*args, **kwargs):  # noqa: ANN002, ANN003
        raise RuntimeError(
            "flash-attn is disabled because the installed extension is "
            "incompatible with this PyTorch build."
        )

    fake_module.flash_attention_forward = flash_attention_forward
    sys.modules[module_name] = fake_module


# ---------------------------------------------------------------------------
# LLaDA2.0-Uni source import + generator loading.
# ---------------------------------------------------------------------------


def import_llada2_modules(llada2_src: str):
    src_path = Path(llada2_src).expanduser().resolve()
    if not src_path.is_dir():
        raise FileNotFoundError(f"LLaDA2.0-Uni source directory does not exist: {src_path}")
    if str(src_path) not in sys.path:
        sys.path.insert(0, str(src_path))

    smart_img_process_path = src_path / "decoder" / "smart_img_process.py"
    spec = importlib.util.spec_from_file_location(
        "llada2_smart_img_process", smart_img_process_path
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load smart_img_process.py from {smart_img_process_path}")
    smart_img_process = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(smart_img_process)
    smart_resize_fn = smart_img_process.smart_resize
    resize_and_center_crop_fn = smart_img_process.resize_and_center_crop

    from encoder.image_tokenizer import (
        ImageTokenizer,  # type: ignore[import-not-found]  # noqa: WPS433
    )

    return ImageTokenizer, smart_resize_fn, resize_and_center_crop_fn


def load_llada2_generator(gen_model_path: str, device_arg: str, llada2_src: str):
    ImageTokenizer, smart_resize_fn, resize_and_center_crop_fn = import_llada2_modules(llada2_src)

    print("Loading LLaDA2.0-Uni...")
    tokenizer = AutoTokenizer.from_pretrained(gen_model_path, trust_remote_code=True)
    if device_arg.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA is not available but device is set to {device_arg}.")
    torch_dtype = torch.bfloat16 if device_arg.startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        gen_model_path,
        device_map=device_arg,
        torch_dtype=torch_dtype,
        trust_remote_code=True,
    ).eval()
    model.tokenizer = tokenizer

    image_tokenizer = ImageTokenizer(
        model_path=gen_model_path,
        device=device_arg,
        dtype=torch_dtype,
    )
    return model, tokenizer, image_tokenizer, smart_resize_fn, resize_and_center_crop_fn


# ---------------------------------------------------------------------------
# Special-token resolution.
# ---------------------------------------------------------------------------


@dataclass
class SpecialTokenIds:
    mask_id: int
    eos_id: int
    image_start_id: int
    image_end_id: int
    boi_id: int
    role_end_id: int
    role_open_id: int
    role_close_id: int
    image_token_offset: int
    vocab_size: int


def resolve_special_tokens(gen_tokenizer, gen_model) -> SpecialTokenIds:
    def _convert(tok_text: str) -> int:
        tid = gen_tokenizer.convert_tokens_to_ids(tok_text)
        if tid is None or tid < 0:
            raise RuntimeError(f"Tokenizer does not know special token: {tok_text!r}")
        return int(tid)

    return SpecialTokenIds(
        mask_id=_convert(TOKEN_MASK),
        eos_id=_convert(TOKEN_EOS),
        image_start_id=_convert(TOKEN_IMAGE_START),
        image_end_id=_convert(TOKEN_IMAGE_END),
        boi_id=_convert(TOKEN_BOI),
        role_end_id=_convert(TOKEN_ROLE_END),
        role_open_id=_convert(TOKEN_ROLE_OPEN),
        role_close_id=_convert(TOKEN_ROLE_CLOSE),
        image_token_offset=int(getattr(gen_model.config, "image_token_offset", 157184)),
        vocab_size=int(getattr(gen_model.config, "vocab_size", gen_tokenizer.vocab_size)),
    )


def build_forbidden_special_token_ids(special: SpecialTokenIds) -> List[int]:
    """Special token IDs that must not appear inside Block1 / Block2.

    The (contiguous) image-codebook range is handled separately via a slice,
    not through this list (to avoid a 16k-entry inner loop during denoising).

    Note: ``eos_id`` is intentionally NOT forbidden -- ``generate_bd`` allows
    EOS as a natural early-stop token. Forbidding it would push probability
    mass to the next-most-likely token (often a meaningless filler) and is a
    common cause of repetitive ``"."``-style outputs.
    """
    forbidden = {
        special.mask_id,
        special.image_start_id,
        special.image_end_id,
        special.boi_id,
        special.role_end_id,
        special.role_open_id,
        special.role_close_id,
    }
    return sorted(forbidden)
