"""Prompt assembly for LLaDA2.0-Uni retrieval + answer-denoising workflow.

This module owns:

* the textual prompt scaffolding for the answer mask region,
* the end-to-end token-id assembly via ``build_prompt_token_ids``,
* page-merge utility used between retrieval rounds.

It depends only on :mod:`llada2uni_model_io` (for ``SpecialTokenIds`` and
``NATIVE_BLOCK_LENGTH``) so higher-level modules (image tokenizer, denoise)
can freely import from here.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from ecf.backends.llada2.model_io import NATIVE_BLOCK_LENGTH, SpecialTokenIds


def format_block2_question_answer_prefix(block2_question_text: str) -> str:
    """Fixed span before answer masks (must match ``build_prompt_token_ids``)."""
    return f"\nQuestion: {block2_question_text.strip()}\nAnswer:"


def count_prompt_text_fragment_tokens(
    gen_tokenizer,
    block2_question_text: str,
) -> int:
    """Tokenizer length of all filled prompt text before answer masks.

    Mirrors :func:`build_prompt_token_ids`; used by dynamic resolution so the
    image profile budget is not optimistic.
    """
    return len(
        gen_tokenizer(
            format_block2_question_answer_prefix(block2_question_text),
            add_special_tokens=False,
        ).input_ids
    )


def merge_unique_pages(
    existing_pages: Sequence[int],
    retrieved_pages: Sequence[int],
    cap: int,
) -> Tuple[List[int], List[int]]:
    """Append ``retrieved_pages`` to ``existing_pages`` keeping insertion order.

    ``cap == 0`` disables the cap. Returns ``(merged, newly_added)``.
    """
    existing = list(dict.fromkeys(int(p) for p in existing_pages))
    seen = set(existing)
    added: List[int] = []
    for page in retrieved_pages:
        page = int(page)
        if page in seen:
            continue
        if cap > 0 and len(existing) + len(added) >= cap:
            break
        added.append(page)
        seen.add(page)
    return existing + added, added


# ---------------------------------------------------------------------------
# Token-ID assembly.
# ---------------------------------------------------------------------------


def build_prompt_token_ids(
    gen_tokenizer,
    special: SpecialTokenIds,
    page_blocks: Sequence[Sequence[int]],
    page_numbers: Sequence[int],
    block2_question_text: str,
    block2_length: int,
) -> Tuple[
    List[int],
    List[Tuple[int, int]],
    List[int],
    List[int],
    List[int],
    int,
    int,
    int,
]:
    """Assemble the full token sequence with the layout::

        [image_block_1] ... [image_block_N]
        [Question: original question]
        Answer:
        [Answer: <|mask|> * block2_length]
        [optional trailing <|mask|> only to pad seq len to multiple of 32]

    ``block2_length`` is the requested answer mask count.  Extra trailing masks
    used to align the sequence to ``NATIVE_BLOCK_LENGTH`` (= 32) are part of the
    denoised/decoded answer region, matching LLaDA2.0-Uni's official
    ``understand_image`` generation layout.

    Returns
    -------
    full_token_ids : List[int]
    abs_image_spans : List[Tuple[int, int]]
        Per-page absolute (start, end) of the image-code tokens (exclusive of
        the trailing ``<|/image|>`` sentinel).
    answer_positions : List[int]
        Absolute positions of answer mask tokens, excluding the fixed question prefix.
    answer_question_positions : List[int]
        Absolute positions of the fixed ``\"\\nQuestion: ... \\nAnswer:\"`` span
        that precedes the answer mask region.
    answer_native_indices : List[int]
        Ordered native-block indices that contain answer masks.
    keywords_label_abs_start : int
        Backward-compatible sentinel, equal to ``block2_question_start``.
    post_image_start : int
        Absolute index of the first token after all ``page_blocks``.
    block2_question_start : int
        Absolute index of the first token of the fixed ``\\nQuestion: ... \\nAnswer:`` span.
    """
    if block2_length <= 0:
        raise ValueError(f"block2_length ({block2_length}) must be positive.")

    full: List[int] = []
    abs_spans: List[Tuple[int, int]] = []
    for block in page_blocks:
        # header = [<|image|>, reserved_h, reserved_w, <boi>] -> 4 tokens,
        # then [image_code_tokens], then [<|/image|>] sentinel.
        boi_rel = 3
        start = len(full) + boi_rel + 1
        end = start + (len(block) - boi_rel - 2)
        full.extend(block)
        abs_spans.append((start, end))
    if len(abs_spans) != len(page_numbers):
        raise RuntimeError(
            f"Per-page span count {len(abs_spans)} does not match page count {len(page_numbers)}."
        )

    post_image_start = len(full)
    block2_question_ids = gen_tokenizer(
        format_block2_question_answer_prefix(block2_question_text),
        add_special_tokens=False,
    ).input_ids

    block2_question_start = len(full)
    keywords_label_abs_start = block2_question_start
    full.extend(block2_question_ids)
    b2_mask_start = len(full)
    block2_question_positions = list(range(block2_question_start, b2_mask_start))
    full.extend([special.mask_id] * block2_length)
    extra = (-len(full)) % NATIVE_BLOCK_LENGTH
    if extra > 0:
        full.extend([special.mask_id] * extra)
    b2_end = len(full)

    block2_positions = list(range(b2_mask_start, b2_end))

    b2_first_native = b2_mask_start // NATIVE_BLOCK_LENGTH
    b2_last_native = (
        (b2_end - 1) // NATIVE_BLOCK_LENGTH if b2_end > b2_mask_start else b2_first_native
    )
    block2_native_indices = list(range(b2_first_native, b2_last_native + 1))

    return (
        full,
        abs_spans,
        block2_positions,
        block2_native_indices,
        block2_question_positions,
        keywords_label_abs_start,
        post_image_start,
        block2_question_start,
    )
