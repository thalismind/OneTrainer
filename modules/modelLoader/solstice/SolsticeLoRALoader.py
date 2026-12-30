from modules.model.SolsticeModel import SolsticeModel
from modules.modelLoader.mixin.LoRALoaderMixin import LoRALoaderMixin
from modules.util.ModelNames import ModelNames

import torch

from safetensors import safe_open


class SolsticeLoRALoader(
    LoRALoaderMixin
):
    def __init__(self):
        super().__init__()

    def load(
            self,
            model: SolsticeModel,
            model_names: ModelNames,
    ):
        if not model_names.lora.endswith(".safetensors"):
            self._load(model, model_names)
            return

        # the inverse of SolsticeLoRASaver._save_original
        state_dict = {}
        with safe_open(model_names.lora, framework="pt") as f:
            alpha = float(f.metadata()["alpha"])
            for key in f.keys():  # noqa: SIM118 -- safe_open handle, not a dict
                name, _, suffix = key.rpartition(".")
                target = {"A": "lora_down.weight", "B": "lora_up.weight"}[suffix]
                state_dict[f"transformer.{name}.{target}"] = f.get_tensor(key)
                state_dict[f"transformer.{name}.alpha"] = torch.tensor(alpha)
        model.lora_state_dict = state_dict
