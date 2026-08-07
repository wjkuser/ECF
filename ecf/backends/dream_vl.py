"""Dream-VL official multi-image prompt, probe, and generation backend."""

from __future__ import annotations

from io import BytesIO
from typing import Sequence

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

from ecf.backends.base import BackendConfig, DLMBackend, DLMState
from ecf.data.loader import format_generation_prompt
from ecf.metrics.answers import extract_answer
from ecf.policy.entropy import weighted_block_mean


class DreamVLBackend(DLMBackend):
    def __init__(self, config: BackendConfig, image_by_page) -> None:
        super().__init__(config, image_by_page)
        device = torch.device(config.device)
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        self.model = (
            AutoModel.from_pretrained(config.model_path, torch_dtype=dtype, trust_remote_code=True)
            .to(device)
            .eval()
        )
        self.processor = AutoProcessor.from_pretrained(config.model_path, trust_remote_code=True)
        self.tokenizer = self.processor.tokenizer
        self.mask_token_id = int(
            getattr(self.tokenizer, "mask_token_id", None)
            or getattr(self.model.config, "mask_token_id", None)
            or 151666
        )
        self.device = device

    def build_state(self, task_text: str, page_ids: Sequence[int]) -> DLMState:
        images = [
            Image.open(BytesIO(self.image_by_page[int(page)])).convert("RGB") for page in page_ids
        ]
        try:
            messages = [
                {
                    "role": "user",
                    "content": [
                        *({"type": "image"} for _ in images),
                        {"type": "text", "text": format_generation_prompt(task_text)},
                    ],
                }
            ]
            text = self.processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = self.processor(
                text=[text], images=images, padding=True, return_tensors="pt"
            ).to(self.device)
            input_ids = inputs.pop("input_ids")
            return DLMState(task_text, tuple(int(page) for page in page_ids), (inputs, input_ids))
        finally:
            for image in images:
                image.close()

    @torch.no_grad()
    def entropy(self, state: DLMState) -> float:
        inputs, input_ids = state.payload
        answer_length = self.config.answer_length
        masks = torch.full(
            (input_ids.shape[0], answer_length),
            self.mask_token_id,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        sequence = torch.cat([input_ids, masks], dim=1)
        probe_inputs = dict(inputs)
        if "attention_mask" in inputs:
            probe_inputs["attention_mask"] = torch.cat(
                [
                    inputs["attention_mask"],
                    torch.ones(
                        (inputs["attention_mask"].shape[0], answer_length),
                        dtype=inputs["attention_mask"].dtype,
                        device=inputs["attention_mask"].device,
                    ),
                ],
                dim=1,
            )
        logits = self.model(input_ids=sequence, use_cache=False, **probe_inputs).logits.float()
        values = []
        for position in range(input_ids.shape[1], input_ids.shape[1] + answer_length):
            probs = F.softmax(logits[0, position].to(torch.float64), dim=-1)
            values.append(float(-(probs * torch.log(probs.clamp_min(1e-40))).sum()))
        return weighted_block_mean(values)

    @torch.no_grad()
    def generate(self, state: DLMState) -> str:
        inputs, input_ids = state.payload
        output = self.model.diffusion_generate(
            input_ids,
            max_new_tokens=self.config.answer_length,
            output_history=False,
            return_dict_in_generate=True,
            steps=self.config.steps,
            temperature=self.config.temperature,
            top_p=1,
            alg="maskgit_plus",
            alg_temp=0,
            use_cache=False,
            **dict(inputs),
        )
        sequences = output.sequences if hasattr(output, "sequences") else output
        raw = self.tokenizer.decode(
            sequences[0][len(input_ids[0]) :].detach().cpu().tolist(), skip_special_tokens=False
        )
        if self.tokenizer.eos_token and self.tokenizer.eos_token in raw:
            raw = raw.split(self.tokenizer.eos_token, 1)[0]
        answer = self.tokenizer.decode(
            self.tokenizer(raw, add_special_tokens=False).input_ids, skip_special_tokens=True
        ).strip()
        return extract_answer(answer)

    def close(self) -> None:
        del self.model, self.processor, self.tokenizer
