"""LLaDA-V official multi-image prompt, probe, and denoising backend."""

from __future__ import annotations

import copy
import sys
from io import BytesIO
from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image

from ecf.backends.base import BackendConfig, DLMBackend, DLMState
from ecf.data.loader import format_generation_prompt
from ecf.policy.entropy import weighted_block_mean

MASK_TOKEN_ID = 126336
FORBIDDEN_TOKEN_IDS = (126081, 126080, 126346, 126347)


class LLaDAVBackend(DLMBackend):
    def __init__(self, config: BackendConfig, image_by_page) -> None:
        super().__init__(config, image_by_page)
        if config.source_path is None or not config.source_path.is_dir():
            raise FileNotFoundError(
                "LLaDA-V requires --model-source pointing to its train directory"
            )
        sys.path.insert(0, str(config.source_path)) if str(
            config.source_path
        ) not in sys.path else None
        from llava.model.builder import load_pretrained_model

        self.tokenizer, self.model, self.image_processor, _ = load_pretrained_model(
            config.model_path,
            model_base=None,
            model_name="llava_llada",
            attn_implementation="sdpa",
            device_map=config.device,
        )
        self.model.eval()
        self.device = torch.device(config.device)

    def _embeddings(self, task_text: str, page_ids: Sequence[int]):
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        images = [
            Image.open(BytesIO(self.image_by_page[int(page)])).convert("RGB") for page in page_ids
        ]
        try:
            tensors = process_images(images, self.image_processor, self.model.config)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            tensors = [tensor.to(dtype=dtype, device=self.device) for tensor in tensors]
            prompt = (DEFAULT_IMAGE_TOKEN + "\n") * len(images) + format_generation_prompt(
                task_text
            )
            conversation = copy.deepcopy(conv_templates["llava_llada"])
            conversation.append_message(conversation.roles[0], prompt)
            conversation.append_message(conversation.roles[1], None)
            conversation.tokenizer = self.tokenizer
            input_ids = (
                tokenizer_image_token(
                    conversation.get_prompt(),
                    self.tokenizer,
                    IMAGE_TOKEN_INDEX,
                    return_tensors="pt",
                )
                .unsqueeze(0)
                .to(self.device)
            )
            prepared = self.model.prepare_inputs_labels_for_multimodal(
                input_ids,
                position_ids=None,
                attention_mask=None,
                past_key_values=None,
                labels=None,
                images=tensors,
                modalities=["image"] * len(images),
                image_sizes=[image.size for image in images],
            )
            embeddings = prepared[4]
            if embeddings is None:
                embeddings = self.model.get_model().embed_tokens(input_ids)
            return input_ids, embeddings, tensors
        finally:
            for image in images:
                image.close()

    def build_state(self, task_text: str, page_ids: Sequence[int]) -> DLMState:
        return DLMState(
            task_text, tuple(int(page) for page in page_ids), self._embeddings(task_text, page_ids)
        )

    @torch.no_grad()
    def entropy(self, state: DLMState) -> float:
        _input_ids, prompt_embeddings, _images = state.payload
        mask_embedding = self.model.get_model().embed_tokens(
            torch.tensor([MASK_TOKEN_ID], device=prompt_embeddings.device)
        )
        answer_length = self.config.answer_length
        embeddings = torch.cat(
            [
                prompt_embeddings,
                mask_embedding.repeat(1, answer_length, 1).to(prompt_embeddings.device),
            ],
            dim=1,
        )
        outputs = self.model.model(inputs_embeds=embeddings)
        logits = self.model.lm_head(outputs[0]).float()
        start = prompt_embeddings.shape[1]
        active = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)
        active[:, start : start + answer_length] = True
        for token_id in FORBIDDEN_TOKEN_IDS:
            logits[:, :, token_id] = torch.where(
                active,
                torch.full_like(logits[:, :, token_id], -float("inf")),
                logits[:, :, token_id],
            )
        values = []
        for position in range(start, start + answer_length):
            probs = F.softmax(logits[0, position].to(torch.float64), dim=-1)
            values.append(float(-(probs * torch.log(probs.clamp_min(1e-40))).sum()))
        return weighted_block_mean(values)

    @torch.no_grad()
    def generate(self, state: DLMState) -> str:
        _input_ids, prompt_embeddings, _images = state.payload
        output = self.model.generate_with_embeds(
            inputs_embeds=prompt_embeddings,
            steps=self.config.steps,
            gen_length=self.config.answer_length,
            block_length=self.config.answer_length,
            tokenizer=self.tokenizer,
            stopping_criteria=["<|eot_id|>"],
            prefix_refresh_interval=32,
            threshold=1,
            temperature=self.config.temperature,
            remasking=self.config.remasking,
        )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)[0].strip()

    @torch.no_grad()
    def generate_fixed(self, task_text: str, page_ids: Sequence[int]) -> str:
        """Use the official fixed-topk path used by the released baselines."""
        from llava.constants import DEFAULT_IMAGE_TOKEN, IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import process_images, tokenizer_image_token

        images = [
            Image.open(BytesIO(self.image_by_page[int(page)])).convert("RGB") for page in page_ids
        ]
        try:
            image_tensors = process_images(images, self.image_processor, self.model.config)
            dtype = torch.float16 if self.device.type == "cuda" else torch.float32
            image_tensors = [tensor.to(dtype=dtype, device=self.device) for tensor in image_tensors]
            prompt = (DEFAULT_IMAGE_TOKEN + "\n") * len(images) + format_generation_prompt(
                task_text
            )
            conversation = copy.deepcopy(conv_templates["llava_llada"])
            conversation.append_message(conversation.roles[0], prompt)
            conversation.append_message(conversation.roles[1], None)
            conversation.tokenizer = self.tokenizer
            input_ids = (
                tokenizer_image_token(
                    conversation.get_prompt(),
                    self.tokenizer,
                    IMAGE_TOKEN_INDEX,
                    return_tensors="pt",
                )
                .unsqueeze(0)
                .to(self.device)
            )
            output = self.model.generate(
                input_ids,
                images=image_tensors,
                image_sizes=[image.size for image in images],
                steps=self.config.steps,
                gen_length=self.config.answer_length,
                block_length=self.config.block_length,
                tokenizer=self.tokenizer,
                stopping_criteria=["<|eot_id|>"],
                prefix_refresh_interval=32,
                threshold=1,
            )
            generated = (
                output[:, input_ids.shape[1] :] if output.shape[1] > input_ids.shape[1] else output
            )
            return self.tokenizer.batch_decode(generated, skip_special_tokens=True)[0].strip()
        finally:
            for image in images:
                image.close()

    def close(self) -> None:
        del self.model, self.tokenizer, self.image_processor
