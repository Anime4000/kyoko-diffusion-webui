"""SDXL checkpoints (safetensors, original key names).

Detection rules from AUTOMATIC1111/stable-diffusion-webui modules/sd_models_config.py and
sd_models.py (AGPL-3.0). A yaml file beside the checkpoint is not read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import torch
from safetensors import safe_open

from kyoko.engine.text import ClipG, ClipL
from kyoko.engine.unet import UNet
from kyoko.engine.vae import VAE

UNET_PREFIX = "model.diffusion_model."
VAE_PREFIX = "first_stage_model."
CLIP_L_PREFIX = "conditioner.embedders.0."
CLIP_G_PREFIX = "conditioner.embedders.1."


class CheckpointError(ValueError):
    pass


@dataclass
class SDXLModel:
    unet: UNet
    vae: VAE
    clip_l: ClipL
    clip_g: ClipG
    v_prediction: bool = False
    ztsnr: bool = False
    path: Path | None = None
    ignored_keys: list[str] = field(default_factory=list)

    @property
    def parts(self):
        return {UNET_PREFIX: self.unet, VAE_PREFIX: self.vae, CLIP_L_PREFIX: self.clip_l, CLIP_G_PREFIX: self.clip_g}

    def to(self, device):
        for module in self.parts.values():
            module.to(device)
        return self


def check_sdxl(shapes: dict[str, tuple[int, ...]]):
    """Raises CheckpointError with the reason if the keys are not those of an SDXL base model."""
    first_conv = shapes.get(UNET_PREFIX + "input_blocks.0.0.weight")
    if UNET_PREFIX + "x_embedder.proj.weight" in shapes or any("double_blocks." in key for key in shapes):
        raise CheckpointError("SD3 or Flux checkpoint. Only SDXL is supported.")
    if CLIP_G_PREFIX + "model.ln_final.weight" not in shapes:
        if CLIP_L_PREFIX + "model.ln_final.weight" in shapes:
            raise CheckpointError("SDXL refiner or SD2 Turbo checkpoint. Only SDXL base models are supported.")
        if any(key.startswith("cond_stage_model.") for key in shapes):
            raise CheckpointError("SD1.5 or SD2 checkpoint. Only SDXL is supported.")
        if first_conv is not None:
            raise CheckpointError("The checkpoint has no SDXL text encoders.")
        raise CheckpointError("Not an SDXL checkpoint.")
    if first_conv is None:
        raise CheckpointError("The checkpoint has no UNet.")
    if first_conv[1] != 4:
        raise CheckpointError(f"The UNet takes {first_conv[1]} channels. Inpainting models are not supported.")
    if UNET_PREFIX + "middle_block.1.transformer_blocks.0.attn1.to_q.weight" not in shapes:
        raise CheckpointError("SSD-1B checkpoint. Only SDXL is supported.")


def load_checkpoint(path: str | Path, dtype=torch.float16, vae_dtype=torch.float16, device="cpu") -> SDXLModel:
    path = Path(path)
    if path.suffix != ".safetensors":
        raise CheckpointError(f"{path.name}: only safetensors files are supported.")

    with torch.device("meta"):
        model = SDXLModel(UNet(), VAE(), ClipL(), ClipG(), path=path)

    with safe_open(path, framework="pt", device=str(device)) as file:
        keys = list(file.keys())
        check_sdxl({key: tuple(file.get_slice(key).get_shape()) for key in keys})
        model.v_prediction = "v_pred" in keys
        model.ztsnr = "ztsnr" in keys

        used = {"v_pred", "ztsnr"}
        missing = []
        for prefix, module in model.parts.items():
            wanted = module.state_dict().keys()
            target = vae_dtype if module is model.vae else dtype
            missing += [prefix + name for name in wanted if prefix + name not in keys]
            used.update(prefix + name for name in wanted)
            if not missing:
                module.load_state_dict({name: file.get_tensor(prefix + name).to(target) for name in wanted}, assign=True)

    if missing:
        raise CheckpointError(f"{path.name}: {len(missing)} keys are missing, first: {missing[0]}")
    model.ignored_keys = sorted(set(keys) - used)
    for module in model.parts.values():
        module.requires_grad_(False).eval()
    return model
