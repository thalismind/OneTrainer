from abc import ABCMeta
from random import Random

import modules.util.multi_gpu_util as multi
from modules.model.SolsticeModel import SolsticeModel
from modules.modelSetup.BaseModelSetup import BaseModelSetup
from modules.modelSetup.mixin.ModelSetupDebugMixin import ModelSetupDebugMixin
from modules.modelSetup.mixin.ModelSetupDiffusionLossMixin import ModelSetupDiffusionLossMixin
from modules.modelSetup.mixin.ModelSetupFlowMatchingMixin import ModelSetupFlowMatchingMixin
from modules.modelSetup.mixin.ModelSetupNoiseMixin import ModelSetupNoiseMixin
from modules.util.config.TrainConfig import TrainConfig
from modules.util.TrainProgress import TrainProgress

import torch
import torch.nn.functional as F
from torch import Tensor


class BaseSolsticeSetup(
    BaseModelSetup,
    ModelSetupDiffusionLossMixin,
    ModelSetupDebugMixin,
    ModelSetupNoiseMixin,
    ModelSetupFlowMatchingMixin,
    metaclass=ABCMeta
):
    LAYER_PRESETS = {
        "attn-mlp": ["self_attn", "cross_attn", ".mlp."],
        "cross-attn-only": ["cross_attn"],
        "full": [],
    }

    def setup_optimizations(
            self,
            model: SolsticeModel,
            config: TrainConfig,
    ):
        super().setup_optimizations(model, config)
        # no checkpointing or layer offloading: the transformer is 235MB, and the text encoder is only used for caching
        self._setup_model_part(model, config, "transformer", config.transformer)
        self._setup_model_part(model, config, "text_encoder", config.text_encoder, disable_fp16_autocast=True)

    def predict(
            self,
            model: SolsticeModel,
            batch: dict,
            config: TrainConfig,
            train_progress: TrainProgress,
            *,
            deterministic: bool = False,
    ) -> dict:
        batch_seed = 0 if deterministic else train_progress.global_step * multi.world_size() + multi.rank()
        generator = torch.Generator(device=config.train_device)
        generator.manual_seed(batch_seed)
        rand = Random(batch_seed)

        with model.autocast_context:
            text_encoder_output, text_encoder_mask, pooled_text_encoder_output = model.encode_text(
                train_device=self.train_device,
                batch_size=batch['latent_image'].shape[0],
                rand=rand,
                tokens=batch.get('tokens'),
                tokens_mask=batch.get('tokens_mask'),
                text_encoder_output=batch.get('text_encoder_hidden_state'),
                text_encoder_dropout_probability=config.text_encoder.dropout_probability if not deterministic else None,
            )

        if config.cep_gamma > 0 and not deterministic:
            text_encoder_output = self._apply_conditional_embedding_perturbation(
                text_encoder_output, config.cep_gamma, generator
            )

        image = batch['latent_image'].float()
        noise = self._create_noise(image, config, generator)
        timestep = self._get_timestep_continuous(deterministic, generator, image.shape[0], config)
        noisy_image, sigma = self._add_noise_continuous(image, noise, timestep)

        def predict_flow(self_condition: Tensor | None) -> Tensor:
            # a separate autocast region per call: weights cast without gradients must not be reused from its cache
            with model.autocast_context:
                return model.transformer(
                    sample=noisy_image,
                    timestep=timestep,
                    encoder_hidden_states=text_encoder_output,
                    encoder_attention_mask=text_encoder_mask,
                    pooled_projections=pooled_text_encoder_output,
                    self_condition=self_condition,
                ).float()

        # self-conditioning: half of the samples also see the model's own estimate of the image
        self_condition = None
        if not deterministic:
            with torch.no_grad():
                predicted_image = (noisy_image - predict_flow(None) * sigma).clamp(-1, 1)
            use_self_condition = torch.rand(image.shape[0], generator=generator, device=generator.device) < 0.5
            self_condition = predicted_image * use_self_condition.view(-1, 1, 1, 1)

        predicted_flow = predict_flow(self_condition)
        flow = noise - image

        if config.debug_mode:
            with torch.no_grad():
                self._save_tokens('7-prompt', batch['tokens'], model.tokenizer, config, train_progress)
                self._save_latent('1-noise', noise, config, train_progress)
                self._save_latent('2-noisy_image', noisy_image, config, train_progress)
                self._save_latent('3-predicted_flow', predicted_flow, config, train_progress)
                self._save_latent('4-flow', flow, config, train_progress)
                self._save_latent('5-predicted_image', noisy_image - predicted_flow * sigma, config, train_progress)
                self._save_latent('6-image', image, config, train_progress)

        return {
            'loss_type': 'target',
            'timestep': timestep,
            'predicted': predicted_flow,
            'target': flow,
        }

    @staticmethod
    def _pixel_loss_weight(image: Tensor) -> Tensor:
        # The loss weights of the base model: colors count less on the transparent background,
        # and everything counts more on the outline (the pixels on both sides of the alpha edge).
        opaque = (image[:, 3:4] > 0).float()
        padded = F.pad(opaque, (1, 1, 1, 1))
        outline = (F.max_pool2d(padded, 3, 1) + F.max_pool2d(-padded, 3, 1)).clamp(0, 1)
        color_weight = 0.15 * (1 - opaque) + opaque + 0.5 * outline
        return torch.cat([color_weight.expand(-1, 3, -1, -1), 1 + outline], 1)

    def calculate_loss(
            self,
            model: SolsticeModel,
            batch: dict,
            data: dict,
            config: TrainConfig,
    ) -> Tensor:
        # scaling prediction and target by the square root applies the weight to the squared error
        scale = self._pixel_loss_weight(batch['latent_image'].float()).sqrt()
        return self._flow_matching_losses(
            batch=batch,
            data=data | {'predicted': data['predicted'] * scale, 'target': data['target'] * scale},
            config=config,
        ).mean()

    def prepare_text_caching(self, model: SolsticeModel, config: TrainConfig):
        model.materialize_only("text_encoder")
        model.eval()
