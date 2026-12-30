import os

from modules.dataLoader.BaseDataLoader import BaseDataLoader
from modules.dataLoader.mixin.DataLoaderText2ImageMixin import DataLoaderText2ImageMixin
from modules.model.SolsticeModel import IMAGE_SIZE, PROMPT_MAX_LENGTH, PROMPT_TEMPLATE, SolsticeModel
from modules.modelSetup.BaseSolsticeSetup import BaseSolsticeSetup
from modules.util import factory, path_util
from modules.util.config.TrainConfig import TrainConfig
from modules.util.enum.DataType import DataType
from modules.util.enum.ModelType import ModelType
from modules.util.TrainProgress import TrainProgress

from mgds.pipelineModules.DecodeTokens import DecodeTokens
from mgds.pipelineModules.EncodeGemmaText import EncodeGemmaText
from mgds.pipelineModules.LoadImage import LoadImage
from mgds.pipelineModules.MapData import MapData
from mgds.pipelineModules.SaveImage import SaveImage
from mgds.pipelineModules.SaveText import SaveText
from mgds.pipelineModules.ScaleImage import ScaleImage
from mgds.pipelineModules.Tokenize import Tokenize

import torch
from torch import Tensor
from torchvision.io import ImageReadMode


class LoadSprite(LoadImage):
    # keeps the alpha channel, and rejects images that would be blurred by scaling them to the size of the model
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.mode = ImageReadMode.RGB_ALPHA
        self.pillow_mode = 'RGBA'

    def get_item(self, variation: int, index: int, requested_name: str = None) -> dict:
        item = super().get_item(variation, index, requested_name)
        image = item[self.image_out_name]
        if image is not None and image.shape[-2:] != (IMAGE_SIZE, IMAGE_SIZE):
            path = self._get_previous_item(variation, self.path_in_name, index)
            raise ValueError(f"Solstice is trained on {IMAGE_SIZE}x{IMAGE_SIZE} images, "
                             f"but {path} is {image.shape[-1]}x{image.shape[-2]}")
        return item


def encode_sprite(image: Tensor) -> Tensor:
    # RGBA in [0, 1] to the channels of the model: colors in [-1, 1], 0 where transparent, and a binary alpha of -1 or 1
    opaque = (image[3:] > 0.5).to(image.dtype)
    return torch.cat([(image[:3] * 2 - 1) * opaque, opaque * 2 - 1])


@factory.register(BaseDataLoader, ModelType.SOLSTICE)
class SolsticeBaseDataLoader(
    BaseDataLoader,
    DataLoaderText2ImageMixin,
):
    def _load_input_modules(self, config: TrainConfig, train_dtype: DataType, vae_frame_dim: bool = False) -> list:
        load_sprite = LoadSprite(path_in_name='image_path', image_out_name='image', range_min=0, range_max=1, supported_extensions=path_util.supported_image_extensions(), dtype=torch.float32, skip_corrupt=config.skip_corrupt_images)
        modules = super()._load_input_modules(config, train_dtype, vae_frame_dim)
        return [load_sprite] + [module for module in modules if 'image' not in module.get_outputs()]

    def _preparation_modules(self, config: TrainConfig, model: SolsticeModel):
        encode_image = MapData(in_name='image', out_name='latent_image', map_fn=encode_sprite)
        latent_mask = ScaleImage(in_name='mask', out_name='latent_mask', factor=1.0)
        tokenize_prompt = Tokenize(in_name='prompt', tokens_out_name='tokens', mask_out_name='tokens_mask', tokenizer=model.tokenizer, max_token_length=PROMPT_MAX_LENGTH,
                                   format_text=PROMPT_TEMPLATE, additional_format_text_tokens=0)
        encode_prompt = EncodeGemmaText(tokens_in_name='tokens', tokens_attention_mask_in_name='tokens_mask', hidden_state_out_name='text_encoder_hidden_state',
                                        text_encoder=model.text_encoder, add_layer_norm=False, hidden_state_output_index=-1, autocast_contexts=[model.autocast_context, model.text_encoder_autocast_context], dtype=model.train_dtype.torch_dtype())

        modules = [encode_image]
        if config.masked_training:
            modules.append(latent_mask)
        modules += [tokenize_prompt, encode_prompt]

        return modules

    def _cache_modules(self, config: TrainConfig, model: SolsticeModel, model_setup: BaseSolsticeSetup):
        image_split_names = ['latent_image', 'original_resolution', 'crop_offset']

        if config.masked_training:
            image_split_names.append('latent_mask')

        image_aggregate_names = ['crop_resolution', 'image_path']

        text_split_names = ['tokens', 'tokens_mask', 'text_encoder_hidden_state']

        sort_names = image_aggregate_names + image_split_names + ['prompt'] + text_split_names + ['concept']

        return self._cache_modules_from_names(
            model, model_setup,
            image_split_names=image_split_names,
            image_aggregate_names=image_aggregate_names,
            text_split_names=text_split_names,
            sort_names=sort_names,
            config=config,
            text_caching=True,
            before_cache_image_fun=model.evict,
        )

    def _output_modules(self, config: TrainConfig, model: SolsticeModel, model_setup: BaseSolsticeSetup):
        output_names = [
            'image_path', 'latent_image',
            'prompt',
            'tokens',
            'tokens_mask',
            'text_encoder_hidden_state',
            'original_resolution', 'crop_resolution', 'crop_offset',
        ]

        if config.masked_training:
            output_names.append('latent_mask')

        return self._output_modules_from_out_names(
            model, model_setup,
            output_names=output_names,
            config=config,
            before_cache_image_fun=model.evict,
            autocast_context=[model.autocast_context],
            train_dtype=model.train_dtype,
        )

    def _debug_modules(self, config: TrainConfig, model: SolsticeModel):
        debug_dir = os.path.join(config.debug_dir, "dataloader")

        decode_prompt = DecodeTokens(in_name='tokens', out_name='decoded_prompt', tokenizer=model.tokenizer)
        save_image = SaveImage(image_in_name='latent_image', original_path_in_name='image_path', path=debug_dir, in_range_min=-1, in_range_max=1)
        save_mask = SaveImage(image_in_name='latent_mask', original_path_in_name='image_path', path=debug_dir, in_range_min=0, in_range_max=1)
        save_prompt = SaveText(text_in_name='decoded_prompt', original_path_in_name='image_path', path=debug_dir)

        modules = [save_image]

        if config.masked_training:
            modules.append(save_mask)

        modules.append(decode_prompt)
        modules.append(save_prompt)

        return modules

    def _create_dataset(
            self,
            config: TrainConfig,
            model: SolsticeModel,
            model_setup: BaseSolsticeSetup,
            train_progress: TrainProgress,
            is_validation: bool = False,
    ):
        return DataLoaderText2ImageMixin._create_dataset(self,
            config, model, model_setup, train_progress, is_validation,
            aspect_bucketing_quantization=IMAGE_SIZE,
        )
