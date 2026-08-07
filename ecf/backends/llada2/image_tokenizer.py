"""Image-side helpers for LLaDA2.0-Uni: dynamic resolution + page tokenizing.

This module hosts everything that turns a batch of page images into the
per-page token blocks consumed by :func:`llada2uni_prompting.build_prompt_token_ids`:

* the dynamic-resolution profile table and the budget-driven selector,
* PIL pre-processing (smart resize + reserved-token-aware grid snap),
* per-page header + image-code-token assembly,
* an ``estimate_text_overhead`` helper used by the dynamic-resolution selector.

Depends on :mod:`llada2uni_model_io` (for ``SpecialTokenIds``, ``NATIVE_BLOCK_LENGTH``) and
:mod:`llada2uni_prompting` (for scaffolding text/token counting aligned with
``build_prompt_token_ids``).
"""

from __future__ import annotations

import math
from typing import List, Sequence, Tuple

import torch
from PIL import Image

from ecf.backends.llada2.model_io import NATIVE_BLOCK_LENGTH, SpecialTokenIds
from ecf.backends.llada2.prompting import count_prompt_text_fragment_tokens

# LLaDA2.0-Uni's image tokenizer config uses ``patch_size=16`` and no 2x2
# merge before VQ tokenization, so image-code length is approximately
# ``(H / 16) * (W / 16)`` after preprocessing.  The small extra accounts for
# the 4-token image header + 1-token eoi per page.
#
# Ordered highest-quality first. Default pixel cap matches
# ``eval_*_visrag_llada2_uni.py`` ``--single_max_pixels`` (800 * 800); dynamic
# selection walks downward when context does not fit.
IMAGE_TOKEN_PATCH_SIZE = 16
IMAGE_BLOCK_OVERHEAD_TOKENS = 5
EXTREME_ASPECT_RATIO_TAU = 8.0
EXTREME_ASPECT_MAX_IMAGE_TOKENS = 3072
EXTREME_ASPECT_MIN_IMAGE_TOKENS = 128
EXTREME_ASPECT_PROFILE_SLACK = 1.25


def estimate_image_tokens_from_pixels(max_pixels: int) -> int:
    return int(math.ceil(max(1, int(max_pixels)) / float(IMAGE_TOKEN_PATCH_SIZE**2)))


def estimate_image_block_tokens_from_pixels(max_pixels: int) -> int:
    return estimate_image_tokens_from_pixels(max_pixels) + IMAGE_BLOCK_OVERHEAD_TOKENS


RESOLUTION_PROFILES: List[Tuple[str, int, int]] = [
    ("max_800", 800 * 800, estimate_image_block_tokens_from_pixels(800 * 800)),
    ("max_768", 768 * 768, estimate_image_block_tokens_from_pixels(768 * 768)),
    ("max_576", 576 * 576, estimate_image_block_tokens_from_pixels(576 * 576)),
    ("max_448", 448 * 448, estimate_image_block_tokens_from_pixels(448 * 448)),
    ("max_320", 320 * 320, estimate_image_block_tokens_from_pixels(320 * 320)),
    ("max_224", 224 * 224, estimate_image_block_tokens_from_pixels(224 * 224)),
]

RESOLUTION_PROFILE_NAMES: Tuple[str, ...] = tuple(name for name, _, _ in RESOLUTION_PROFILES)


# ---------------------------------------------------------------------------
# Resolution profile picking.
# ---------------------------------------------------------------------------


def profile_max_pixels(profile_name: str) -> int:
    for name, max_pixels, _ in RESOLUTION_PROFILES:
        if name == profile_name:
            return int(max_pixels)
    raise ValueError(f"Unknown resolution profile: {profile_name}")


def upper_bound_profile_for_pixel_budget(max_pixels: int) -> str:
    """Best (first-listed) profile whose ``max_pixels`` does not exceed ``max_pixels``."""
    cap = int(max_pixels)
    if cap <= 0:
        return RESOLUTION_PROFILES[-1][0]
    for name, px, _ in RESOLUTION_PROFILES:
        if int(px) <= cap:
            return name
    return RESOLUTION_PROFILES[-1][0]


def resolve_upper_bound_profile_name(args) -> str:
    """Upper-bound profile: explicit ``image_resolution`` string, else ``single_max_pixels``.

    Matches ``eval_*_visrag_llada2_uni.py``: default cap is ``800 * 800`` via
    ``args.single_max_pixels``.
    """
    explicit = getattr(args, "image_resolution", None)
    if isinstance(explicit, str) and explicit.strip():
        name = explicit.strip()
        profile_max_pixels(name)
        return name
    px_budget = int(getattr(args, "single_max_pixels", 800 * 800))
    return upper_bound_profile_for_pixel_budget(px_budget)


def select_resolution_profile(
    num_pages: int,
    text_overhead: int,
    ctx_limit: int,
    safety: int,
    upper_bound: str,
) -> str:
    """Pick the highest-quality profile that fits the per-page token budget."""
    if num_pages <= 0:
        return upper_bound
    available = ctx_limit - safety - text_overhead
    budget_per_page = max(0, available // max(1, num_pages)) + 1
    upper_idx = next(
        (i for i, (name, _, _) in enumerate(RESOLUTION_PROFILES) if name == upper_bound),
        0,
    )
    for name, _, est in RESOLUTION_PROFILES[upper_idx:]:
        if est <= budget_per_page:
            return name
    return RESOLUTION_PROFILES[-1][0]


def estimate_text_overhead(
    gen_tokenizer,
    *,
    block2_question_text: str,
    page_numbers: Sequence[int],
    block2_length: int,
) -> int:
    """Estimate non-image-code token count for the dynamic-resolution selector.

    Includes the same filled-text span as
    :func:`~llada2uni_prompting.build_prompt_token_ids`, the answer mask budget,
    trailing alignment masks up to ``NATIVE_BLOCK_LENGTH-1``, and per-page
    scaffolding (header + ``<|/image|>``).
    """
    text_ids_len = count_prompt_text_fragment_tokens(
        gen_tokenizer,
        block2_question_text=block2_question_text,
    )
    scaffolding_per_page = 5  # 4 header (<|image|>, r_h, r_w, <boi>) + 1 eoi
    tail_align_slack = NATIVE_BLOCK_LENGTH - 1
    return int(
        text_ids_len
        + scaffolding_per_page * max(1, len(page_numbers))
        + block2_length
        + tail_align_slack
    )


def resolve_resolution_profile(
    args,
    gen_tokenizer,
    *,
    block2_question_text: str,
    page_numbers: Sequence[int],
    debug: bool = False,
) -> str:
    upper = resolve_upper_bound_profile_name(args)
    if args.no_dynamic_resolution:
        return upper
    text_overhead = estimate_text_overhead(
        gen_tokenizer=gen_tokenizer,
        block2_question_text=block2_question_text,
        page_numbers=page_numbers,
        block2_length=args.block2_length,
    )
    chosen = select_resolution_profile(
        num_pages=len(page_numbers),
        text_overhead=text_overhead,
        ctx_limit=args.ctx_limit,
        safety=args.ctx_safety,
        upper_bound=upper,
    )
    if debug:
        available = args.ctx_limit - args.ctx_safety - text_overhead
        num_pages = max(1, len(page_numbers))
        budget = available // num_pages + 1
        print(
            f"[DEBUG] dynamic resolution: upper_bound={upper!r} pages={len(page_numbers)} "
            f"text_overhead={text_overhead} budget_per_page<={budget} -> chosen={chosen!r}"
        )
    return chosen


# ---------------------------------------------------------------------------
# PIL prep + per-page token block assembly.
# ---------------------------------------------------------------------------


def snap_grid_dimension_for_reserved_token(dim: int) -> int:
    """Snap a vision grid dim to a value that exists in the LLM tokenizer.

    Hugging Face ``tokenizer_config.json`` for LLaDA2.0-Uni defines
    ``<|reserved_token_n|>`` for image height/width in *patch counts*::

      * dimensions < 8 are absent → clamp to 8,
      * 8, 10, …, 32, 34, 36 (even steps in the teens),
      * every integer n in [37, 255].

    Odd values in ``[9, 35]`` (e.g. 31, 33) are missing → map to the nearest
    valid dimension.  Values above 255 are clamped so preprocessing resizes
    oversized fragments to dimensions the tokenizer can represent.
    """
    if dim >= 255:
        return 255
    if dim <= 8:
        return 8
    if dim >= 37:
        return dim
    if dim == 36:
        return 36
    snapped = ((dim + 1) // 2) * 2
    if snapped > 34:
        return 36
    return max(8, snapped)


def extreme_aspect_image_token_cap(max_pixels: int) -> int:
    """Profile-aware cap for strip-like fragments.

    Default ``max_800`` gets a roughly 3k-token ceiling, while lower explicit
    profiles still reduce the ceiling.  This keeps long headers/footers from
    bypassing the pixel profile via short-side upsampling.
    """
    profile_tokens = estimate_image_tokens_from_pixels(max_pixels)
    profile_cap = int(math.ceil(profile_tokens * EXTREME_ASPECT_PROFILE_SLACK))
    return min(
        EXTREME_ASPECT_MAX_IMAGE_TOKENS,
        max(EXTREME_ASPECT_MIN_IMAGE_TOKENS, profile_cap),
    )


def _aligned_pixels_from_image_tokens(token_count: int, *, patch_size: int, factor: int) -> int:
    pixels = max(patch_size, int(token_count) * patch_size)
    return max(factor, (pixels // factor) * factor)


def _maybe_prepare_extreme_aspect_image(
    pil_image: Image.Image,
    *,
    target_h: int,
    target_w: int,
    max_pixels: int,
    patch_size: int,
    factor: int,
) -> Image.Image | None:
    width, height = pil_image.size
    short = max(1, min(width, height))
    long = max(width, height)
    aspect = long / short
    if aspect <= EXTREME_ASPECT_RATIO_TAU:
        return None

    target_short = target_h if height <= width else target_w
    if target_short <= short:
        return None

    token_cap = extreme_aspect_image_token_cap(max_pixels)
    short_pixels = target_h if height <= width else target_w
    short_tokens = max(1, short_pixels // patch_size)
    long_tokens = max(1, token_cap // short_tokens)
    long_pixels = _aligned_pixels_from_image_tokens(
        long_tokens,
        patch_size=patch_size,
        factor=factor,
    )
    if height <= width:
        new_size = (long_pixels, short_pixels)
    else:
        new_size = (short_pixels, long_pixels)
    return pil_image.resize(new_size, resample=Image.BICUBIC)


def prepare_page_image_for_tokenizer(
    pil_image: Image.Image,
    max_pixels: int,
    smart_resize_fn,
    resize_and_center_crop_fn,
    patch_size: int = 16,
    merge_size: int = 2,
    min_pixels: int = 128 * 128,
) -> Image.Image:
    """Replicate the single-image branch of ``smart_resize_images`` in memory."""
    factor = patch_size * merge_size  # 32, matching LLaDA2.0-Uni understand_image.
    width, height = pil_image.size
    target_h, target_w = smart_resize_fn(height, width, min_pixels, max_pixels, factor)
    if pil_image.mode != "RGB":
        pil_image = pil_image.convert("RGB")

    gh0 = max(target_h // factor, 1)
    gw0 = max(target_w // factor, 1)
    gh = snap_grid_dimension_for_reserved_token(gh0)
    gw = snap_grid_dimension_for_reserved_token(gw0)
    target_h = gh * factor
    target_w = gw * factor
    prepared = _maybe_prepare_extreme_aspect_image(
        pil_image,
        target_h=target_h,
        target_w=target_w,
        max_pixels=max_pixels,
        patch_size=patch_size,
        factor=factor,
    )
    if prepared is None:
        prepared = resize_and_center_crop_fn(pil_image, target_h, target_w, factor)

    final_w, final_h = prepared.size
    final_gh = snap_grid_dimension_for_reserved_token(max(final_h // factor, 1))
    final_gw = snap_grid_dimension_for_reserved_token(max(final_w // factor, 1))
    snapped_size = (final_gw * factor, final_gh * factor)
    if prepared.size != snapped_size:
        prepared = prepared.resize(snapped_size, resample=Image.BICUBIC)

    return prepared


def reserved_token_id(tokenizer, n: int) -> int:
    """Look up ``<|reserved_token_{n}|>`` with a helpful error on miss."""
    tok_text = f"<|reserved_token_{n}|>"
    tid = tokenizer.convert_tokens_to_ids(tok_text)
    if tid is None or tid < 0:
        raise RuntimeError(
            f"Tokenizer does not define {tok_text!r} (image grid dimension = {n}). "
            "Try a smaller image resolution profile so that grid_h/grid_w stay "
            "within the tokenizer's reserved-token range."
        )
    return int(tid)


def build_page_token_block(
    tokenizer,
    special: SpecialTokenIds,
    image_tokens: Sequence[int],
    grid_h: int,
    grid_w: int,
) -> Tuple[List[int], Tuple[int, int]]:
    """Build per-page token sequence and the relative image-code span."""
    header = [
        special.image_start_id,
        reserved_token_id(tokenizer, int(grid_h)),
        reserved_token_id(tokenizer, int(grid_w)),
        special.boi_id,
    ]
    img_block = header + list(image_tokens) + [special.image_end_id]
    span_start = len(header)
    span_end = len(header) + len(image_tokens)
    return img_block, (span_start, span_end)


@torch.no_grad()
def tokenize_and_encode_pages(
    images: Sequence[Image.Image],
    page_numbers: Sequence[int],
    profile_name: str,
    image_tokenizer,
    smart_resize_fn,
    resize_and_center_crop_fn,
    gen_tokenizer,
    special: SpecialTokenIds,
) -> Tuple[List[List[int]], List[Tuple[int, int]], List[Tuple[int, int]]]:
    """Tokenize each page image at ``profile_name`` and return per-page blocks."""
    max_pixels = profile_max_pixels(profile_name)

    blocks: List[List[int]] = []
    rel_spans: List[Tuple[int, int]] = []
    grids: List[Tuple[int, int]] = []
    for _page_no, image in zip(page_numbers, images):
        prepared = prepare_page_image_for_tokenizer(
            pil_image=image,
            max_pixels=max_pixels,
            smart_resize_fn=smart_resize_fn,
            resize_and_center_crop_fn=resize_and_center_crop_fn,
        )
        info = image_tokenizer.encode_with_info(prepared)
        _, grid_h, grid_w = info["grid_thw"]
        grid_h = snap_grid_dimension_for_reserved_token(int(grid_h))
        grid_w = snap_grid_dimension_for_reserved_token(int(grid_w))
        image_tokens = [int(t) + special.image_token_offset for t in info["token_ids"]]
        block, rel_span = build_page_token_block(
            tokenizer=gen_tokenizer,
            special=special,
            image_tokens=image_tokens,
            grid_h=grid_h,
            grid_w=grid_w,
        )
        blocks.append(block)
        rel_spans.append(rel_span)
        grids.append((int(grid_h), int(grid_w)))
    return blocks, rel_spans, grids
