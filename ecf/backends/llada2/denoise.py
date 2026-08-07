"""LLaDA2.0-Uni answer-block diffusion denoising + per-page attention pruning.

This module owns the runtime denoising pipeline:

* ``GenerationState`` and the state-builder that ties prompt / image tokens /
  attention masks together,
* the per-native-block diffusion loop (``_denoise_native_block``) and its
  answer phase wrapper,
* in-loop logit suppression (image codebook, special tokens),
* the ``PruneController`` that drops low-relevance pages mid-Block2,
* utility helpers used by :mod:`visrag_llada2uni_workflow_core` for the
  k_max trim (prefixed question + B2 mask hidden states via
  ``compute_page_relevance_scores``) and for parsing the
  ``--prune_fractions`` CLI flag.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F
from PIL import Image

from ecf.backends.llada2.image_tokenizer import tokenize_and_encode_pages
from ecf.backends.llada2.model_io import NATIVE_BLOCK_LENGTH, SpecialTokenIds
from ecf.backends.llada2.prompting import build_prompt_token_ids

# ---------------------------------------------------------------------------
# State + attention-mask construction.
# ---------------------------------------------------------------------------


@dataclass
class PageTokenRecord:
    page_number: int
    token_start: int
    token_end: int


@dataclass
class GenerationState:
    x_tokens: torch.Tensor  # [1, L] token IDs; L is multiple of NATIVE_BLOCK_LENGTH
    attn_4d: torch.Tensor  # [1, 1, L, L] bool, block-diagonal lower-triangular
    attn_base: torch.Tensor  # clone of block-diffusion mask before phase-specific column masks
    position_ids: torch.Tensor  # [1, L] long, simple arange
    block2_question_positions: List[int]  # text span before answer masks ("Question: ... Answer:")
    block2_positions: List[int]  # absolute positions of answer mask tokens
    block2_native_indices: List[int]  # ordered native-block indices holding answer masks
    page_numbers: List[int]
    page_token_records: List[PageTokenRecord]
    page_to_token_span: Dict[int, Tuple[int, int]]
    mask_id: int
    keywords_label_abs_start: int
    #: First token index after all image blocks (start of ``question_text``).
    post_image_start: int
    #: First token of ``\\nQuestion: ... \\nAnswer:`` (end of mid_gap exclusive).
    block2_question_start: int


def build_block_diffusion_attention_mask(
    total_length: int,
    device: torch.device,
    block_length: int = NATIVE_BLOCK_LENGTH,
) -> torch.Tensor:
    """Block-diagonal lower-triangular bool attention mask aligned to native blocks.

    Position ``i`` may attend to position ``j`` iff
    ``j // block_length <= i // block_length`` -- bidirectional within each
    native block, strictly causal between native blocks.
    """
    if total_length % block_length != 0:
        raise ValueError(
            f"total_length ({total_length}) must be a multiple of "
            f"block_length ({block_length}) for block-diffusion alignment."
        )
    num_blocks = total_length // block_length
    block_mask = torch.tril(torch.ones((num_blocks, num_blocks), dtype=torch.bool, device=device))
    attn = block_mask.repeat_interleave(block_length, dim=0).repeat_interleave(block_length, dim=1)
    return attn.unsqueeze(0).unsqueeze(0)


def reset_attn_from_base(state: GenerationState) -> None:
    """Restore ``attn_4d`` from the immutable block-diffusion baseline."""
    state.attn_4d = state.attn_base.clone()


def apply_block2_global_mid_gap_mask(state: GenerationState) -> None:
    """Restore the base answer attention mask.

    Answer denoising can use the base block-diffusion mask directly.
    """
    reset_attn_from_base(state)


@torch.no_grad()
def build_generation_state(
    query: str,
    page_numbers: Sequence[int],
    images: Sequence[Image.Image],
    profile_name: str,
    gen_tokenizer,
    gen_model,
    image_tokenizer,
    smart_resize_fn,
    resize_and_center_crop_fn,
    device: torch.device,
    block2_length: int,
    special: SpecialTokenIds,
    ctx_limit: int,
    debug: bool = False,
) -> GenerationState:
    if not images:
        raise ValueError("No images were provided for generation state building.")
    if len(images) != len(page_numbers):
        raise ValueError(
            f"images ({len(images)}) and page_numbers ({len(page_numbers)}) must match."
        )

    page_blocks, _rel_spans, grids = tokenize_and_encode_pages(
        images=images,
        page_numbers=page_numbers,
        profile_name=profile_name,
        image_tokenizer=image_tokenizer,
        smart_resize_fn=smart_resize_fn,
        resize_and_center_crop_fn=resize_and_center_crop_fn,
        gen_tokenizer=gen_tokenizer,
        special=special,
    )

    (
        full_ids,
        abs_spans,
        block2_positions,
        block2_native_indices,
        block2_question_positions,
        keywords_label_abs_start,
        post_image_start,
        block2_question_abs_start,
    ) = build_prompt_token_ids(
        gen_tokenizer=gen_tokenizer,
        special=special,
        page_blocks=page_blocks,
        page_numbers=page_numbers,
        block2_question_text=query,
        block2_length=block2_length,
    )

    total_len = len(full_ids)
    if total_len > ctx_limit:
        raise RuntimeError(
            "Constructed sequence length exceeds --ctx_limit after dynamic-resolution "
            f"selection. seq_len={total_len}, ctx_limit={ctx_limit}, "
            f"block2_length={block2_length}, "
            f"num_pages={len(page_numbers)}, profile={profile_name!r}."
        )
    if total_len % NATIVE_BLOCK_LENGTH != 0:
        raise RuntimeError(
            f"Total sequence length {total_len} is not aligned to "
            f"NATIVE_BLOCK_LENGTH ({NATIVE_BLOCK_LENGTH}); padding logic is broken."
        )

    x_tokens = torch.tensor(full_ids, dtype=torch.long, device=device).unsqueeze(0)
    attn_base = build_block_diffusion_attention_mask(total_len, device=device)
    attn_4d = attn_base.clone()
    position_ids = torch.arange(total_len, dtype=torch.long, device=device).unsqueeze(0)

    page_token_records = [
        PageTokenRecord(page_number=int(pn), token_start=int(s), token_end=int(e))
        for pn, (s, e) in zip(page_numbers, abs_spans)
    ]
    page_to_token_span = {
        rec.page_number: (rec.token_start, rec.token_end) for rec in page_token_records
    }

    if debug:
        print(
            f"[DEBUG] build_generation_state: pages={list(page_numbers)} "
            f"profile={profile_name} grids={grids} total_len={total_len} "
            f"answer={block2_length}@native_blocks_{block2_native_indices}"
        )

    return GenerationState(
        x_tokens=x_tokens,
        attn_4d=attn_4d,
        attn_base=attn_base,
        position_ids=position_ids,
        block2_question_positions=block2_question_positions,
        block2_positions=block2_positions,
        block2_native_indices=block2_native_indices,
        page_numbers=list(page_numbers),
        page_token_records=page_token_records,
        page_to_token_span=page_to_token_span,
        mask_id=special.mask_id,
        keywords_label_abs_start=keywords_label_abs_start,
        post_image_start=int(post_image_start),
        block2_question_start=int(block2_question_abs_start),
    )


# ---------------------------------------------------------------------------
# Pruning schedule helpers + controller.
# ---------------------------------------------------------------------------


def parse_prune_fractions(spec: str) -> List[float]:
    values: List[float] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        values.append(float(part))
    if not values:
        raise ValueError("prune_fractions must contain at least one value.")
    for v in values:
        if v <= 0 or v >= 1:
            raise ValueError("Each prune fraction must be in (0, 1).")
    return values


def prune_fractions_to_b2_offsets(
    fractions: Sequence[float],
    num_b2_native_blocks: int,
    steps_per_native_block: int,
) -> List[int]:
    """Map pruning fractions to completed Block2 native-block offsets."""
    if num_b2_native_blocks <= 0:
        raise ValueError("num_b2_native_blocks must be >= 1.")
    if steps_per_native_block <= 0:
        raise ValueError("steps_per_native_block must be >= 1.")

    total_steps = num_b2_native_blocks * steps_per_native_block
    offsets = set()
    for frac in fractions:
        target_step = int(math.ceil(frac * total_steps))
        boundary_step = (
            int(math.ceil(target_step / steps_per_native_block)) * steps_per_native_block
        )
        boundary_step = max(
            steps_per_native_block,
            min(total_steps, boundary_step),
        )
        offsets.add(boundary_step // steps_per_native_block - 1)
    return sorted(offsets)


class PruneController:
    """Per-page attention pruning at native-block boundaries within Block2.

    ``prune_after_b2_offsets`` is a set of 0-indexed offsets into
    ``state.block2_native_indices`` where pruning should fire.
    """

    def __init__(
        self,
        strategy: int,
        threshold: float,
        ratio: float,
        prune_after_b2_offsets: Sequence[int],
    ) -> None:
        self.strategy = strategy
        self.threshold = threshold
        self.ratio = ratio
        self.prune_after_b2_offsets = set(int(o) for o in prune_after_b2_offsets)
        self.active_page_numbers: List[int] = []

    def init_pages(self, page_numbers: Sequence[int]) -> None:
        self.active_page_numbers = list(page_numbers)

    def should_prune_after_b2_offset(self, offset: int) -> bool:
        return offset in self.prune_after_b2_offsets and len(self.active_page_numbers) > 1

    def maybe_prune(
        self,
        b2_offset: int,
        last_hidden: torch.Tensor,
        answer_positions_filled: Sequence[int],
        state: GenerationState,
        debug: bool,
    ) -> None:
        if not self.should_prune_after_b2_offset(b2_offset):
            return
        if last_hidden is None or last_hidden.ndim != 3:
            return
        if not answer_positions_filled or not state.page_token_records:
            return

        device = last_hidden.device
        ans_pos = torch.tensor(list(answer_positions_filled), device=device, dtype=torch.long)
        if ans_pos.numel() == 0:
            return

        answer_h = F.normalize(last_hidden[0, ans_pos, :].mean(dim=0).float(), dim=-1)

        scores: List[Tuple[int, float]] = []
        for page_number in self.active_page_numbers:
            if page_number not in state.page_to_token_span:
                continue
            start, end = state.page_to_token_span[page_number]
            if end <= start:
                continue
            page_h = F.normalize(last_hidden[0, start:end, :].mean(dim=0).float(), dim=-1)
            scores.append((page_number, float(torch.dot(answer_h, page_h).item())))

        if len(scores) <= 1:
            return

        to_prune: List[int] = []
        if self.strategy == 1:
            to_prune = [pn for pn, sc in scores if sc < self.threshold]
        else:
            prune_n = int(math.floor(len(scores) * self.ratio))
            prune_n = max(prune_n, 1) if self.ratio > 0 else 0
            prune_n = min(prune_n, len(scores) - 1)
            if prune_n > 0:
                sorted_scores = sorted(scores, key=lambda x: x[1])
                to_prune = [pn for pn, _ in sorted_scores[:prune_n]]

        if not to_prune:
            return

        if len(to_prune) >= len(self.active_page_numbers):
            to_prune = to_prune[: len(self.active_page_numbers) - 1]
        if not to_prune:
            return

        for page_number in to_prune:
            if page_number not in state.page_to_token_span:
                continue
            start, end = state.page_to_token_span[page_number]
            state.attn_4d[:, :, :, start:end] = False
            if page_number in self.active_page_numbers:
                self.active_page_numbers.remove(page_number)
            if debug:
                print(
                    f"[DEBUG] Pruned page {page_number} after B2 native "
                    f"sub-block offset {b2_offset} (span [{start}, {end}))."
                )


# ---------------------------------------------------------------------------
# Denoising primitives.
# ---------------------------------------------------------------------------


def build_transfer_schedule(mask_count: int, steps: int) -> List[int]:
    if steps <= 0:
        raise ValueError("steps must be >= 1.")
    base = mask_count // steps
    remainder = mask_count % steps
    return [base + (1 if i < remainder else 0) for i in range(steps)]


def add_gumbel_noise(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Mirrors ``modeling_llada2uni_moe.add_gumbel_noise``."""
    if temperature == 0:
        return logits
    logits = logits.to(torch.float64)
    noise = torch.rand_like(logits, dtype=torch.float64)
    gumbel_noise = (-torch.log(noise)) ** temperature
    return logits.exp() / gumbel_noise


def suppress_forbidden_inplace(
    block_logits: torch.Tensor,
    active_mask_in_block: torch.Tensor,
    forbidden_special_ids: Sequence[int],
    image_token_offset: int,
) -> None:
    """Set logits to -inf on actively-decoded positions for tokens we never
    want generated (image-codebook range + scaffolding tokens). In-place.
    """
    if not active_mask_in_block.any():
        return
    vocab_size = block_logits.shape[-1]
    neg_inf = -float("inf")
    if 0 <= image_token_offset < vocab_size:
        block_logits[:, :, image_token_offset:vocab_size].masked_fill_(
            active_mask_in_block.unsqueeze(-1), neg_inf
        )
    for token_id in forbidden_special_ids:
        if 0 <= token_id < vocab_size:
            block_logits[:, :, token_id].masked_fill_(active_mask_in_block, neg_inf)


def restrict_first_active_position_inplace(
    block_logits: torch.Tensor,
    active_mask_in_block: torch.Tensor,
    allowed_token_ids: Optional[Sequence[int]],
) -> None:
    """Restrict local position 0 of the current native block to a small set."""
    if not allowed_token_ids:
        return
    if not bool(active_mask_in_block[0, 0].item()):
        return
    vocab_size = block_logits.shape[-1]
    allowed = [int(t) for t in allowed_token_ids if 0 <= int(t) < vocab_size]
    if not allowed:
        return
    constrained = torch.full_like(block_logits[:, 0, :], -float("inf"))
    constrained[:, allowed] = block_logits[:, 0, allowed]
    block_logits[:, 0, :] = constrained


@torch.no_grad()
def _denoise_native_block(
    gen_model,
    state: GenerationState,
    native_block_idx: int,
    steps: int,
    temperature: float,
    remasking: str,
    forbidden_special_ids: Sequence[int],
    image_token_offset: int,
    threshold: float = 0.95,
    first_position_allowed_token_ids: Optional[Sequence[int]] = None,
) -> Optional[torch.Tensor]:
    """Denoise a single native (32-token) block; returns last hidden state."""
    bl = NATIVE_BLOCK_LENGTH
    window_end = (native_block_idx + 1) * bl
    block_start = window_end - bl

    initial_active = state.x_tokens[:, block_start:window_end] == state.mask_id
    if not bool(initial_active.any()):
        return None

    transfer_schedule = build_transfer_schedule(int(initial_active.sum().item()), steps)

    last_hidden_full: Optional[torch.Tensor] = None

    for step in range(steps):
        active_in_block = state.x_tokens[:, block_start:window_end] == state.mask_id
        remaining = int(active_in_block.sum().item())
        if remaining <= 0:
            break

        cur_x = state.x_tokens[:, :window_end]
        cur_attn = state.attn_4d[:, :, :window_end, :window_end]
        cur_pos = state.position_ids[:, :window_end]

        outputs = gen_model.model(
            input_ids=cur_x,
            attention_mask=cur_attn,
            position_ids=cur_pos,
            use_cache=False,
        )
        last_hidden_full = outputs[0]
        block_logits = gen_model.lm_head(last_hidden_full[:, -bl:, :]).float()

        suppress_forbidden_inplace(
            block_logits=block_logits,
            active_mask_in_block=active_in_block,
            forbidden_special_ids=forbidden_special_ids,
            image_token_offset=image_token_offset,
        )
        restrict_first_active_position_inplace(
            block_logits=block_logits,
            active_mask_in_block=active_in_block,
            allowed_token_ids=first_position_allowed_token_ids,
        )

        logits_for_argmax = add_gumbel_noise(block_logits, temperature=temperature)
        x0_block = torch.argmax(logits_for_argmax, dim=-1)

        if remasking == "low_confidence":
            probs = F.softmax(block_logits.to(torch.float64), dim=-1)
            x0_p = torch.gather(probs, dim=-1, index=x0_block.unsqueeze(-1)).squeeze(-1)
            x0_p = x0_p.to(block_logits.dtype)
        elif remasking == "random":
            x0_p = torch.rand_like(x0_block, dtype=block_logits.dtype)
        else:
            raise ValueError(f"Unsupported remasking strategy: {remasking}")

        neg_inf = -float("inf")
        confidence = torch.where(
            active_in_block,
            x0_p,
            torch.full_like(x0_p, neg_inf),
        )
        num_to_transfer = int(transfer_schedule[step])
        high_conf_count = int((confidence[0] > threshold).sum().item())
        transfer_index = torch.zeros_like(x0_block, dtype=torch.bool)
        if high_conf_count >= num_to_transfer and high_conf_count > 0:
            transfer_index[0] = confidence[0] > threshold
        else:
            k = min(num_to_transfer, remaining)
            if k <= 0:
                continue
            _, idx = torch.topk(confidence[0], k=k)
            transfer_index[0, idx] = True

        if transfer_index.any():
            state.x_tokens[:, block_start:window_end][transfer_index] = x0_block[transfer_index]

    return last_hidden_full


@torch.no_grad()
def denoise_block2_phase(
    gen_model,
    state: GenerationState,
    steps_per_native_block: int,
    temperature: float,
    remasking: str,
    forbidden_special_ids: Sequence[int],
    image_token_offset: int,
    prune_controller: Optional[PruneController] = None,
    threshold: float = 0.95,
    debug: bool = False,
) -> None:
    """Denoise Block2's native sub-blocks left-to-right; optionally prune
    after each completed sub-block."""
    apply_block2_global_mid_gap_mask(state)
    bl = NATIVE_BLOCK_LENGTH
    block2_mask_positions = set(state.block2_positions)
    for offset, nb_idx in enumerate(state.block2_native_indices):
        last_hidden_full = _denoise_native_block(
            gen_model=gen_model,
            state=state,
            native_block_idx=nb_idx,
            steps=steps_per_native_block,
            temperature=temperature,
            remasking=remasking,
            forbidden_special_ids=forbidden_special_ids,
            image_token_offset=image_token_offset,
            threshold=threshold,
            first_position_allowed_token_ids=None,
        )
        if prune_controller is None or last_hidden_full is None:
            continue
        if not prune_controller.should_prune_after_b2_offset(offset):
            continue

        block_start = (nb_idx + 1) * bl - bl
        block_end = block_start + bl
        answer_filled = [
            p
            for p in range(block_start, block_end)
            if p in block2_mask_positions and int(state.x_tokens[0, p].item()) != state.mask_id
        ]
        prune_controller.maybe_prune(
            b2_offset=offset,
            last_hidden=last_hidden_full,
            answer_positions_filled=answer_filled,
            state=state,
            debug=debug,
        )


def decode_positions(
    token_ids_tensor: torch.Tensor,
    positions: Sequence[int],
    tokenizer,
    mask_id: int,
    eos_id: int,
) -> str:
    ids = [int(token_ids_tensor[0, p].item()) for p in positions]
    clean_ids: List[int] = []
    for tok in ids:
        if tok == eos_id:
            break
        if tok == mask_id or tok < 0:
            continue
        clean_ids.append(tok)
    if not clean_ids:
        return ""
    return tokenizer.decode(clean_ids, skip_special_tokens=True).strip()


@torch.no_grad()
def compute_page_relevance_scores(
    gen_model,
    state: GenerationState,
    query_positions: Sequence[int],
) -> List[Tuple[int, float]]:
    """Hidden-state cosine between aggregated query positions and each page."""
    prev_attn = state.attn_4d.clone()
    try:
        apply_block2_global_mid_gap_mask(state)
        outputs = gen_model.model(
            input_ids=state.x_tokens,
            attention_mask=state.attn_4d,
            position_ids=state.position_ids,
            use_cache=False,
        )
    finally:
        state.attn_4d = prev_attn
    last_hidden = outputs[0]

    q_pos = torch.tensor(list(query_positions), device=last_hidden.device, dtype=torch.long)
    if q_pos.numel() == 0:
        return []
    q_h = F.normalize(last_hidden[0, q_pos, :].mean(dim=0).float(), dim=-1)

    scores: List[Tuple[int, float]] = []
    for page_number in state.page_numbers:
        if page_number not in state.page_to_token_span:
            continue
        start, end = state.page_to_token_span[page_number]
        if end <= start:
            continue
        page_h = F.normalize(last_hidden[0, start:end, :].mean(dim=0).float(), dim=-1)
        scores.append((page_number, float(torch.dot(q_h, page_h).item())))
    return scores
