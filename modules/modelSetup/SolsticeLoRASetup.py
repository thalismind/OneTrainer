from modules.model.SolsticeModel import SolsticeModel
from modules.modelSetup.BaseModelSetup import BaseModelSetup
from modules.modelSetup.BaseSolsticeSetup import BaseSolsticeSetup
from modules.module.LoRAModule import LoRAModuleWrapper
from modules.util import factory
from modules.util.config.TrainConfig import TrainConfig
from modules.util.enum.ModelType import ModelType, PeftType
from modules.util.enum.TrainingMethod import TrainingMethod
from modules.util.NamedParameterGroup import NamedParameterGroupCollection
from modules.util.optimizer_util import init_model_parameters
from modules.util.TrainProgress import TrainProgress

from torch import nn


@factory.register(BaseModelSetup, ModelType.SOLSTICE, TrainingMethod.LORA)
class SolsticeLoRASetup(
    BaseSolsticeSetup,
):
    def create_parameters(
            self,
            model: SolsticeModel,
            config: TrainConfig,
    ) -> NamedParameterGroupCollection:
        parameter_group_collection = NamedParameterGroupCollection()
        self._create_model_part_parameters(parameter_group_collection, "transformer", model.transformer_lora, config.transformer)
        return parameter_group_collection

    def __setup_requires_grad(
            self,
            model: SolsticeModel,
            config: TrainConfig,
    ):
        model.text_encoder.requires_grad_(False)
        model.transformer.requires_grad_(False)
        self._setup_model_part_requires_grad("transformer", model.transformer_lora, config.transformer, model.train_progress)

    def setup_model(
            self,
            model: SolsticeModel,
            config: TrainConfig,
    ):
        if config.peft_type != PeftType.LORA or config.lora_decompose:
            raise NotImplementedError("The Solstice LoRA format only supports plain LoRA")

        model.transformer_lora = LoRAModuleWrapper(
            model.transformer, "transformer", config, config.layer_filter.split(",")
        )
        if any(isinstance(module.orig_module, nn.Conv2d) for module in model.transformer_lora.lora_modules.values()):
            raise NotImplementedError("The Solstice LoRA format only supports linear layers, use the attn-mlp layer filter")

        if model.lora_state_dict:
            model.transformer_lora.load_state_dict(model.lora_state_dict)
            model.lora_state_dict = None

        model.transformer_lora.set_dropout(config.dropout_probability)
        model.transformer_lora.to(dtype=config.lora_weight_dtype.torch_dtype())
        model.transformer_lora.hook_to_module()

        params = self.create_parameters(model, config)
        self.__setup_requires_grad(model, config)
        init_model_parameters(model, params, self.train_device)

    def setup_train_device(
            self,
            model: SolsticeModel,
            config: TrainConfig,
    ):
        parts = ["transformer"]
        if not config.latent_caching:
            parts.append("text_encoder")
        model.materialize_only(*parts)

        model.text_encoder.eval()

        if config.transformer.train:
            model.transformer.train()
        else:
            model.transformer.eval()

    def after_optimizer_step(
            self,
            model: SolsticeModel,
            config: TrainConfig,
            train_progress: TrainProgress,
    ):
        self.__setup_requires_grad(model, config)
