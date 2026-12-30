import json
import os

from modules.model.solstice.transformer_solstice import SolsticeTransformer
from modules.model.SolsticeModel import RELEASE, SolsticeModel
from modules.modelLoader.mixin.HFModelLoaderMixin import HFModelLoaderMixin
from modules.util.config.TrainConfig import QuantizationConfig
from modules.util.enum.ModelType import ModelType
from modules.util.ModelNames import ModelNames
from modules.util.ModelWeightDtypes import ModelWeightDtypes

import torch

from transformers import AutoTokenizer, T5GemmaEncoderModel

import huggingface_hub
from safetensors.torch import load_file


class SolsticeModelLoader(
    HFModelLoaderMixin,
):
    def __init__(self):
        super().__init__()

    @staticmethod
    def __resolve_file(base_model_name: str, filename: str) -> str:
        if os.path.isdir(base_model_name):
            return os.path.join(base_model_name, filename)
        return huggingface_hub.hf_hub_download(base_model_name, filename)

    def load(
            self,
            model: SolsticeModel,
            model_type: ModelType,
            model_names: ModelNames,
            weight_dtypes: ModelWeightDtypes,
            quantization: QuantizationConfig,
            stream_from_disk: bool = False,
    ):
        if weight_dtypes.transformer.is_quantized():
            raise NotImplementedError("The Solstice transformer has only 62M parameters and can't be quantized.")

        with open(self.__resolve_file(model_names.base_model, f"configs/{RELEASE}.json"), "r") as f:
            text_encoder_name = json.load(f)["text_encoder"]["name"]

        model.transformer = SolsticeTransformer()
        model.transformer.load_state_dict(
            load_file(self.__resolve_file(model_names.base_model, f"pytorch/{RELEASE}/teacher.safetensors")))
        model.transformer.to(dtype=weight_dtypes.transformer.torch_dtype())

        # the text encoder is the encoder half of an encoder-decoder checkpoint, and lives in its own repository
        self._validate_hf_repo_access(text_encoder_name)
        model.tokenizer = AutoTokenizer.from_pretrained(text_encoder_name, padding_side="right")
        model.text_encoder = self._convert_transformers_sub_module_to_dtype(
            T5GemmaEncoderModel.from_pretrained(text_encoder_name, is_encoder_decoder=False, dtype=torch.bfloat16),
            weight_dtypes.text_encoder,
            weight_dtypes.fallback_train_dtype,
        )
