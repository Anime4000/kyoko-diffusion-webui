"""KYOKO_CHECKPOINTS: folder or file with real SDXL checkpoints. Default: the models folder of an
A1111 install beside this repository."""

import os
from pathlib import Path

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from conftest import ROOT
from kyoko.engine import checkpoint
from kyoko.engine.checkpoint import CheckpointError, check_sdxl, load_checkpoint

SOURCE = Path(os.environ.get("KYOKO_CHECKPOINTS", ROOT.parent / "stable-diffusion-webui/models/Stable-diffusion"))
FILES = sorted(SOURCE.glob("*.safetensors")) if SOURCE.is_dir() else [SOURCE] if SOURCE.is_file() else []

# In some files. Not weights of a layer that is used.
KNOWN_IGNORED = {"conditioner.embedders.0.transformer.text_model.embeddings.position_ids",
                 "conditioner.embedders.1.model.logit_scale"}


def header(path):
    with safe_open(path, framework="pt") as file:
        return {key: tuple(file.get_slice(key).get_shape()) for key in file.keys()}


def is_sdxl(path):
    return "conditioner.embedders.1.model.ln_final.weight" in header(path)


SDXL_FILES = [path for path in FILES if is_sdxl(path)]


@pytest.mark.parametrize("real_file", SDXL_FILES or [None], ids=lambda path: path.stem if path else "none")
def test_real_checkpoint(real_file):
    if real_file is None:
        pytest.skip(f"No SDXL checkpoint in {SOURCE}. Set KYOKO_CHECKPOINTS.")
    model = load_checkpoint(real_file)
    print("ignored:", model.ignored_keys)
    assert set(model.ignored_keys) <= KNOWN_IGNORED
    count = 0
    with safe_open(real_file, framework="pt") as file:
        for prefix, module in model.parts.items():
            for name, tensor in module.state_dict().items():
                assert tensor.device.type == "cpu" and tensor.dtype == torch.float16
                assert tensor.shape == tuple(file.get_slice(prefix + name).get_shape())
                count += 1
        for key in ["model.diffusion_model.out.2.weight", "first_stage_model.decoder.conv_out.bias"]:
            prefix = next(p for p in model.parts if key.startswith(p))
            assert torch.equal(model.parts[prefix].state_dict()[key[len(prefix):]], file.get_tensor(key).half())
    assert count + len(model.ignored_keys) == len(header(real_file)) - model.v_prediction - model.ztsnr


def test_all_headers():
    """Every local file is either accepted with all keys present, or refused with a reason."""
    if not FILES:
        pytest.skip(f"No checkpoints in {SOURCE}. Set KYOKO_CHECKPOINTS.")
    with torch.device("meta"):
        model = checkpoint.SDXLModel(checkpoint.UNet(), checkpoint.VAE(), checkpoint.ClipL(), checkpoint.ClipG())
    for path in FILES:
        shapes = header(path)
        if not is_sdxl(path):
            with pytest.raises(CheckpointError):
                check_sdxl(shapes)
            continue
        check_sdxl(shapes)
        for prefix, module in model.parts.items():
            for name, tensor in module.state_dict().items():
                assert shapes[prefix + name] == tuple(tensor.shape), (path.name, name)


BASE = {"conditioner.embedders.1.model.ln_final.weight": (1280,), "model.diffusion_model.input_blocks.0.0.weight": (320, 4, 3, 3),
        "model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.weight": (1280, 1280)}


@pytest.mark.parametrize("change, reason", [
    ({}, None),
    ({"model.diffusion_model.input_blocks.0.0.weight": (320, 9, 3, 3)}, "channels"),
    ({"model.diffusion_model.middle_block.1.transformer_blocks.0.attn1.to_q.weight": None}, "SSD"),
    ({"model.diffusion_model.x_embedder.proj.weight": (1,)}, "SD3"),
    ({"model.diffusion_model.input_blocks.0.0.weight": None}, "no UNet"),
    ({"conditioner.embedders.1.model.ln_final.weight": None}, "no SDXL text encoders"),
    ({"conditioner.embedders.1.model.ln_final.weight": None, "conditioner.embedders.0.model.ln_final.weight": (1280,)}, "refiner"),
    ({"conditioner.embedders.1.model.ln_final.weight": None, "cond_stage_model.x": (1,)}, "SD1.5"),
])
def test_detection(change, reason):
    shapes = {key: shape for key, shape in {**BASE, **change}.items() if shape}
    if reason is None:
        check_sdxl(shapes)
    else:
        with pytest.raises(CheckpointError, match=reason):
            check_sdxl(shapes)


@pytest.fixture
def tiny(monkeypatch):
    """The four parts with one small layer each, so whole files can be written in a test."""
    class Tiny(torch.nn.Module):
        def __init__(self, names):
            super().__init__()
            for name in names:
                self.register_parameter(name.replace(".", "_"), torch.nn.Parameter(torch.zeros(2)))

    for name in ["UNet", "VAE", "ClipL", "ClipG"]:
        monkeypatch.setattr(checkpoint, name, lambda: Tiny(["a", "b"]))
    return {**{key: torch.zeros(shape) for key, shape in BASE.items()},
            **{prefix + name: torch.ones(2) for prefix in
               ("model.diffusion_model.", "first_stage_model.", "conditioner.embedders.0.", "conditioner.embedders.1.")
               for name in "ab"}}


@pytest.mark.parametrize("flags", [(), ("v_pred",), ("v_pred", "ztsnr")])
def test_flags(tiny, tmp_path, flags):
    save_file({**tiny, **{flag: torch.zeros(1) for flag in flags}}, tmp_path / "x.safetensors")
    model = load_checkpoint(tmp_path / "x.safetensors")
    assert (model.v_prediction, model.ztsnr) == ("v_pred" in flags, "ztsnr" in flags)
    assert model.ignored_keys == sorted(BASE)
    assert model.unet.a.dtype == torch.float16 and model.unet.a.tolist() == [1, 1]


def test_missing_key(tiny, tmp_path):
    del tiny["first_stage_model.b"]
    save_file(tiny, tmp_path / "x.safetensors")
    with pytest.raises(CheckpointError, match="first_stage_model.b"):
        load_checkpoint(tmp_path / "x.safetensors")


def test_only_safetensors(tmp_path):
    with pytest.raises(CheckpointError, match="safetensors"):
        load_checkpoint(tmp_path / "x.ckpt")
