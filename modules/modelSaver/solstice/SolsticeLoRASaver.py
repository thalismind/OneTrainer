import json
import os
import re
from pathlib import Path

from modules.model.SolsticeModel import PROMPT_TEMPLATE, RELEASE, SolsticeModel
from modules.modelSaver.mixin.LoRASaverMixin import LoRASaverMixin

import torch
from torch import Tensor

from safetensors.torch import save_file

# names the reference trainer uses for the trained blocks and layers
BLOCKS = {
    frozenset({"outer_encoder", "bottleneck", "outer_decoder", "pix_blocks"}): "all+pix",
    frozenset({"outer_encoder", "bottleneck", "outer_decoder"}): "all",
    frozenset({"outer_encoder", "outer_decoder"}): "outer",
    frozenset({"bottleneck"}): "core",
}
CROSS_ATTENTION = frozenset({"cross_attn.q", "cross_attn.k", "cross_attn.v", "cross_attn.proj"})
LAYERS = {
    CROSS_ATTENTION | {"self_attn.qkv", "self_attn.proj", "mlp.w12", "mlp.w3"}: "attn+mlp",
    CROSS_ATTENTION: "cross",
}


class SolsticeLoRASaver(
    LoRASaverMixin,
):
    def __init__(self):
        super().__init__()

    def _get_state_dict(
            self,
            model: SolsticeModel,
    ) -> dict[str, Tensor]:
        state_dict = {}
        if model.transformer_lora is not None:
            state_dict |= model.transformer_lora.state_dict()
        if model.lora_state_dict is not None:
            state_dict |= model.lora_state_dict
        return state_dict

    def _save_original(self, model: SolsticeModel, destination: str, dtype: torch.dtype | None):
        # The original format has only <module>.A and <module>.B tensors. Rank and alpha are in the metadata.
        save_state_dict = {}
        alphas = set()
        for key, value in self._get_state_dict(model).items():
            key = key.removeprefix("transformer.")
            if key.endswith(".lora_down.weight"):
                save_state_dict[key.removesuffix(".lora_down.weight") + ".A"] = value
            elif key.endswith(".lora_up.weight"):
                save_state_dict[key.removesuffix(".lora_up.weight") + ".B"] = value
            elif key.endswith(".alpha"):
                alphas.add(float(value))
            else:
                raise NotImplementedError(f"The Solstice LoRA format only supports plain LoRA, but found {key}")

        save_state_dict = self._convert_state_dict_dtype(save_state_dict, dtype)
        self._convert_state_dict_to_contiguous(save_state_dict)
        alpha, = alphas

        os.makedirs(Path(destination).parent.absolute(), exist_ok=True)
        header = self._create_safetensors_header(model, save_state_dict)
        save_file(save_state_dict, destination, header | self.__create_lora_metadata(model, save_state_dict, alpha))

    @staticmethod
    def __create_lora_metadata(model: SolsticeModel, state_dict: dict[str, Tensor], alpha: float) -> dict[str, str]:
        down_keys = [key for key in state_dict if key.endswith(".A")]
        modules = [re.sub(r"\.\d+\.", " ", key.removesuffix(".A")).partition(" ") for key in down_keys]
        blocks = BLOCKS.get(frozenset(stack for stack, _, _ in modules), "custom")
        layers = LAYERS.get(frozenset(layer for _, _, layer in modules), "custom")
        rank = str(state_dict[down_keys[0]].shape[0])

        return {
            "format": "<module>.A [rank, in], <module>.B [out, rank]; W += strength * alpha / rank * B @ A",
            "base": f"{RELEASE} teacher",
            "rank": rank,
            "alpha": f"{alpha:g}",
            "blocks": blocks,
            "layers": layers,
            "caption": PROMPT_TEMPLATE.format("<caption>"),
            "train_steps": str(model.train_progress.global_step),
            "ss_base_model_version": f"solstice-{RELEASE}",
            "ss_network_module": "solstice.lora",
            "ss_network_dim": rank,
            "ss_network_alpha": f"{alpha:g}",
            "ss_network_args": json.dumps({"blocks": blocks, "layers": layers}),
        }
