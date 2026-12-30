from contextlib import nullcontext
from random import Random

from modules.model.BaseModel import BaseModel
from modules.model.solstice.transformer_solstice import SolsticeTransformer
from modules.module.LoRAModule import LoRAModuleWrapper
from modules.util.enum.ModelType import ModelType

import torch
from torch import Tensor

from transformers import GemmaTokenizer, T5GemmaEncoderModel

RELEASE = "d62-1224"
IMAGE_SIZE = 32
PROMPT_MAX_LENGTH = 64
PROMPT_TEMPLATE = "pixel art, 32px, {}"


class SolsticeModel(BaseModel):
    supports_caption_dropout = True

    # base model data
    tokenizer: GemmaTokenizer | None
    text_encoder: T5GemmaEncoderModel | None
    transformer: SolsticeTransformer | None

    # autocast context
    text_encoder_autocast_context: torch.autocast | nullcontext

    transformer_lora: LoRAModuleWrapper | None
    lora_state_dict: dict | None

    def __init__(
            self,
            model_type: ModelType,
    ):
        super().__init__(
            model_type=model_type,
        )

        self.tokenizer = None
        self.text_encoder = None
        self.transformer = None

        self.text_encoder_autocast_context = nullcontext()

        self.transformer_lora = None
        self.lora_state_dict = None

    def encode_text(
            self,
            train_device: torch.device,
            batch_size: int = 1,
            rand: Random | None = None,
            text: str | list[str] | None = None,
            tokens: Tensor | None = None,
            tokens_mask: Tensor | None = None,
            text_encoder_dropout_probability: float | None = None,
            text_encoder_output: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        if tokens is None and text is not None:
            if isinstance(text, str):
                text = [text]

            # the empty prompt is the unconditional prompt, and is used without the template
            text = [PROMPT_TEMPLATE.format(prompt) if prompt else "" for prompt in text]

            tokenizer_output = self.tokenizer(
                text,
                padding='max_length',
                max_length=PROMPT_MAX_LENGTH,
                truncation=True,
                return_tensors='pt',
            )
            tokens = tokenizer_output.input_ids.to(self.text_encoder.device)
            tokens_mask = tokenizer_output.attention_mask.to(self.text_encoder.device)

        text_encoder_dropout_mask, tokens, tokens_mask = self._prepare_caption_dropout(
            "text_encoder", text_encoder_dropout_probability, rand, text_encoder_output,
            tokens, tokens_mask,
        )

        if text_encoder_output is None and self.text_encoder is not None:
            with self.text_encoder_autocast_context:
                text_encoder_output = self.text_encoder(
                    tokens,
                    attention_mask=tokens_mask,
                ).last_hidden_state

        text_encoder_output, tokens_mask = self._apply_caption_dropout(
            "text_encoder", text_encoder_dropout_mask, text_encoder_output, tokens_mask,
        )

        # padding is zeroed, and the pooled output is the mean of the remaining tokens
        tokens_mask = tokens_mask.bool()
        text_encoder_output = torch.where(tokens_mask[..., None], text_encoder_output.float(), 0.0)
        pooled_text_encoder_output = text_encoder_output.sum(1) / tokens_mask.sum(1).clamp(min=1)[:, None]
        return text_encoder_output, tokens_mask, pooled_text_encoder_output
