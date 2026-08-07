"""LLaDA2.0-Uni backend preserving the released ECF and fixed-topk paths."""

from __future__ import annotations

import importlib.util
import math
import tempfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from ecf.backends.base import BackendConfig, DLMBackend, DLMState
from ecf.backends.llada2.denoise import (
    GenerationState,
    PruneController,
    build_generation_state,
    decode_positions,
    denoise_block2_phase,
    prune_fractions_to_b2_offsets,
    suppress_forbidden_inplace,
)
from ecf.backends.llada2.image_tokenizer import RESOLUTION_PROFILES, resolve_resolution_profile
from ecf.backends.llada2.model_io import (
    NATIVE_BLOCK_LENGTH,
    build_forbidden_special_token_ids,
    load_llada2_generator,
    resolve_special_tokens,
)
from ecf.data.loader import format_generation_prompt
from ecf.policy.entropy import weighted_block_mean


class LLaDA2UniBackend(DLMBackend):
    def __init__(self, config: BackendConfig, image_by_page) -> None:
        super().__init__(config, image_by_page)
        if config.source_path is None:
            raise ValueError("LLaDA2.0-Uni requires --model-source")
        (
            self.model,
            self.tokenizer,
            self.image_tokenizer,
            self.smart_resize,
            self.resize_and_center_crop,
        ) = load_llada2_generator(config.model_path, config.device, str(config.source_path))
        self.special = resolve_special_tokens(self.tokenizer, self.model)
        self.forbidden_ids = build_forbidden_special_token_ids(self.special)
        self.device = torch.device(config.device)
        self.smart_resize_images = _load_smart_resize_images(config.source_path)
        self.last_active_pages: list[int] = []

    def _resolution_args(self) -> SimpleNamespace:
        return SimpleNamespace(
            image_resolution=self.config.image_resolution,
            single_max_pixels=self.config.single_max_pixels,
            no_dynamic_resolution=not self.config.dynamic_resolution,
            block2_length=self.config.answer_length,
            ctx_limit=self.config.context_limit,
            ctx_safety=self.config.context_safety,
        )

    def build_state(self, task_text: str, page_ids: Sequence[int]) -> DLMState:
        args = self._resolution_args()
        profile = resolve_resolution_profile(
            args,
            self.tokenizer,
            block2_question_text=task_text,
            page_numbers=page_ids,
            debug=self.config.debug,
        )
        names = [name for name, _pixels, _tokens in RESOLUTION_PROFILES]
        candidates = (
            [profile] if not self.config.dynamic_resolution else names[names.index(profile) :]
        )
        images = [
            Image.open(BytesIO(self.image_by_page[int(page)])).convert("RGB") for page in page_ids
        ]
        try:
            last_error = None
            for candidate in candidates:
                try:
                    state = build_generation_state(
                        query=task_text,
                        page_numbers=page_ids,
                        images=images,
                        profile_name=candidate,
                        gen_tokenizer=self.tokenizer,
                        gen_model=self.model,
                        image_tokenizer=self.image_tokenizer,
                        smart_resize_fn=self.smart_resize,
                        resize_and_center_crop_fn=self.resize_and_center_crop,
                        device=self.device,
                        block2_length=self.config.answer_length,
                        special=self.special,
                        ctx_limit=self.config.context_limit,
                        debug=self.config.debug,
                    )
                    return DLMState(task_text, tuple(int(page) for page in page_ids), state)
                except RuntimeError as error:
                    if (
                        "exceeds --ctx_limit" not in str(error)
                        or not self.config.dynamic_resolution
                    ):
                        raise
                    last_error = error
            assert last_error is not None
            raise last_error
        finally:
            for image in images:
                image.close()

    @torch.no_grad()
    def entropy(self, state: DLMState) -> float:
        generation: GenerationState = state.payload
        if not generation.block2_positions:
            return float("inf")
        first_position = int(generation.block2_positions[0])
        block_start = first_position // NATIVE_BLOCK_LENGTH * NATIVE_BLOCK_LENGTH
        window_end = block_start + NATIVE_BLOCK_LENGTH
        relative_positions = [
            int(position) - block_start
            for position in generation.block2_positions
            if block_start <= int(position) < window_end
            and int(generation.x_tokens[0, int(position)]) == generation.mask_id
        ]
        active = generation.x_tokens[:, block_start:window_end] == generation.mask_id
        output = self.model.model(
            input_ids=generation.x_tokens[:, :window_end],
            attention_mask=generation.attn_base[:, :, :window_end, :window_end],
            position_ids=generation.position_ids[:, :window_end],
            use_cache=False,
        )
        logits = self.model.lm_head(output[0][:, -NATIVE_BLOCK_LENGTH:, :]).float()
        suppress_forbidden_inplace(
            block_logits=logits,
            active_mask_in_block=active,
            forbidden_special_ids=self.forbidden_ids,
            image_token_offset=self.special.image_token_offset,
        )
        entropies = []
        for relative_position in relative_positions:
            probs = F.softmax(logits[0, relative_position].to(torch.float64), dim=-1)
            entropies.append(float(-(probs * torch.log(probs.clamp_min(1e-40))).sum()))
        return weighted_block_mean(entropies)

    @torch.no_grad()
    def generate(self, state: DLMState) -> str:
        generation: GenerationState = state.payload
        offsets = prune_fractions_to_b2_offsets(
            fractions=[0.5, 0.75, 0.875],
            num_b2_native_blocks=max(1, math.ceil(self.config.answer_length / NATIVE_BLOCK_LENGTH)),
            steps_per_native_block=self.config.steps,
        )
        controller = PruneController(
            strategy=self.config.prune_strategy,
            threshold=self.config.prune_threshold,
            ratio=self.config.prune_ratio,
            prune_after_b2_offsets=offsets,
        )
        controller.init_pages(generation.page_numbers)
        denoise_block2_phase(
            gen_model=self.model,
            state=generation,
            steps_per_native_block=self.config.steps,
            temperature=self.config.temperature,
            remasking=self.config.remasking,
            forbidden_special_ids=self.forbidden_ids,
            image_token_offset=self.special.image_token_offset,
            prune_controller=controller,
            threshold=self.config.accept_threshold,
            debug=self.config.debug,
        )
        self.last_active_pages = list(controller.active_page_numbers)
        return decode_positions(
            generation.x_tokens,
            generation.block2_positions,
            self.tokenizer,
            mask_id=generation.mask_id,
            eos_id=self.special.eos_id,
        )

    @torch.no_grad()
    def generate_fixed(self, task_text: str, page_ids: Sequence[int]) -> str:
        images = [
            Image.open(BytesIO(self.image_by_page[int(page)])).convert("RGB") for page in page_ids
        ]
        try:
            input_ids = _fixed_input_ids(
                images=images,
                prompt=format_generation_prompt(task_text),
                tokenizer=self.tokenizer,
                model=self.model,
                image_tokenizer=self.image_tokenizer,
                smart_resize_images=self.smart_resize_images,
                single_max_pixels=self.config.single_max_pixels,
            )
            output = self.model.generate_bd(
                data={
                    "input_ids": torch.tensor(input_ids, dtype=torch.long)
                    .unsqueeze(0)
                    .to(self.model.device)
                },
                block_length=self.config.block_length,
                steps=self.config.steps,
                gen_length=self.config.answer_length,
                threshold=self.config.accept_threshold,
                use_sprint=False,
                remasking=self.config.remasking,
                keep_ratio=0.7,
                cache_warmup_steps=2,
                confidence_alpha=0.5,
                image_keep_ratio=None,
                text_keep_ratio=None,
                show_progress=False,
            )
            return self.tokenizer.decode(
                output[0][len(input_ids) :], skip_special_tokens=True
            ).strip()
        finally:
            for image in images:
                image.close()

    def close(self) -> None:
        del self.model, self.tokenizer, self.image_tokenizer


def _load_smart_resize_images(source_path: Path):
    path = source_path / "decoder" / "smart_img_process.py"
    spec = importlib.util.spec_from_file_location("ecf_llada2_smart_img_process", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.smart_resize_images


def _image_special_tokens(tokenizer, image_height: int, image_width: int) -> dict[str, list[int]]:
    return {
        "soi": tokenizer("<|image|>").input_ids,
        "eoi": tokenizer("<|/image|>").input_ids,
        "boi": tokenizer("<boi>").input_ids,
        "h": tokenizer(f"<|reserved_token_{image_height}|>").input_ids,
        "w": tokenizer(f"<|reserved_token_{image_width}|>").input_ids,
    }


def _fixed_input_ids(
    *,
    images: Sequence[Image.Image],
    prompt: str,
    tokenizer,
    model,
    image_tokenizer,
    smart_resize_images,
    single_max_pixels: int,
) -> list[int]:
    with tempfile.TemporaryDirectory() as temporary_directory:
        paths = []
        for index, image in enumerate(images):
            path = Path(temporary_directory) / f"{index}.png"
            image.save(path, format="PNG")
            paths.append(str(path))
        resized = smart_resize_images(
            paths,
            single_max_pixels=single_max_pixels,
            multi_max_pixels=single_max_pixels,
        )
    token_ids: list[int] = []
    offset = int(model.config.image_token_offset)
    for image in resized:
        info = image_tokenizer.encode_with_info(image)
        _, image_height, image_width = info["grid_thw"]
        image_tokens = [int(token_id) + offset for token_id in info["token_ids"]]
        special = _image_special_tokens(tokenizer, int(image_height), int(image_width))
        token_ids.extend(
            special["soi"]
            + special["h"]
            + special["w"]
            + special["boi"]
            + image_tokens
            + special["eoi"]
        )
    token_ids.extend(tokenizer(prompt).input_ids if prompt else [])
    return token_ids
