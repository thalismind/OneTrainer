from collections.abc import Callable

from modules.model.SolsticeModel import IMAGE_SIZE, SolsticeModel
from modules.modelSampler.BaseModelSampler import BaseModelSampler, ModelSamplerOutput
from modules.util import factory
from modules.util.config.SampleConfig import SampleConfig
from modules.util.enum.AudioFormat import AudioFormat
from modules.util.enum.FileType import FileType
from modules.util.enum.ImageFormat import ImageFormat
from modules.util.enum.ModelType import ModelType
from modules.util.enum.VideoFormat import VideoFormat
from modules.util.tqdm_util import tqdm

import torch
from torch import Tensor

from PIL import Image

# classifier free guidance is only used at and below this noise level
GUIDANCE_MAX_SIGMA = 0.75


@factory.register(BaseModelSampler, ModelType.SOLSTICE)
class SolsticeSampler(BaseModelSampler):
    def __init__(
            self,
            train_device: torch.device,
            temp_device: torch.device,
            model: SolsticeModel,
            model_type: ModelType,
    ):
        super().__init__(train_device, temp_device)

        self.model = model
        self.model_type = model_type

    @torch.no_grad()
    def __sample_base(
            self,
            prompt: str,
            negative_prompt: str,
            seed: int,
            random_seed: bool,
            diffusion_steps: int,
            cfg_scale: float,
            on_update_progress: Callable[[int, int], None] = lambda _, __: None,
    ) -> ModelSamplerOutput:
        generator = torch.Generator(device=self.train_device)
        if random_seed:
            generator.seed()
        else:
            generator.manual_seed(seed)

        with self.model.autocast_context:
            self.model.materialize_only("text_encoder")
            text_encoder_output = self.model.encode_text(
                train_device=self.train_device,
                text=[prompt, negative_prompt],
            )
            conditional, unconditional = zip(*(output.split(1) for output in text_encoder_output), strict=True)

            self.model.materialize_only("transformer")
            transformer = self.model.transformer
            self_condition = None

            def predict_flow(image: Tensor, sigma: float) -> Tensor:
                nonlocal self_condition

                def predict(condition: tuple[Tensor, ...]) -> Tensor:
                    timestep = torch.full((1,), sigma, device=self.train_device)
                    return transformer(image, timestep, *condition, self_condition=self_condition).float()

                flow = predict(conditional)
                if cfg_scale != 1.0 and sigma <= GUIDANCE_MAX_SIGMA + 1e-5:
                    unconditional_flow = predict(unconditional)
                    flow = unconditional_flow + cfg_scale * (flow - unconditional_flow)

                self_condition = (image - sigma * flow).clamp(-1, 1)
                return flow

            # Heun's method on a uniform grid, the last step is an Euler step
            image = torch.randn(
                size=(1, 4, IMAGE_SIZE, IMAGE_SIZE),
                generator=generator,
                device=self.train_device,
                dtype=torch.float32,
            )
            sigmas = torch.linspace(1, 0, diffusion_steps + 1).tolist()
            for i in tqdm(range(diffusion_steps), desc="sampling"):
                step = sigmas[i + 1] - sigmas[i]
                flow = predict_flow(image, sigmas[i])
                if i < diffusion_steps - 1:
                    flow = 0.5 * (flow + predict_flow(image + step * flow, sigmas[i + 1]))
                image = image + step * flow

                on_update_progress(i + 1, diffusion_steps)

        # previews are shown on a white background, because not every sample format supports transparency
        opaque = image[0, 3:] > 0
        color = ((image[0, :3].clamp(-1, 1) + 1) * 127.5).round()
        image = torch.where(opaque, color, 255).to(torch.uint8).cpu()

        return ModelSamplerOutput(
            file_type=FileType.IMAGE,
            data=Image.fromarray(image.permute(1, 2, 0).numpy()),
        )

    def sample(
            self,
            sample_config: SampleConfig,
            destination: str,
            image_format: ImageFormat | None = None,
            video_format: VideoFormat | None = None,
            audio_format: AudioFormat | None = None,
            on_sample: Callable[[ModelSamplerOutput], None] = lambda _: None,
            on_update_progress: Callable[[int, int], None] = lambda _, __: None,
    ):
        sampler_output = self.__sample_base(
            prompt=sample_config.prompt,
            negative_prompt=sample_config.negative_prompt,
            seed=sample_config.seed,
            random_seed=sample_config.random_seed,
            diffusion_steps=sample_config.diffusion_steps,
            cfg_scale=sample_config.cfg_scale,
            on_update_progress=on_update_progress,
        )

        self.save_sampler_output(
            sampler_output, destination,
            image_format, video_format, audio_format,
        )

        on_sample(sampler_output)
