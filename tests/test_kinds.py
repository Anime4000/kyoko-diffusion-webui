"""The model family of a file, read from its weights."""

import json

import pytest
import torch
from safetensors.torch import save_file

from kyoko.server import kinds
from kyoko.server.checkpoints import CheckpointList

KOHYA, DIFFUSERS = "lora_unet_input_blocks_4_1_transformer_blocks_0_attn2_to_k", "unet.down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k"


@pytest.mark.parametrize("width, kind", [(768, "SD1.5"), (1024, "SD2"), (2048, "SDXL")])
def test_lora_by_shape(width, kind):
    lie = {"ss_base_model_version": "sdxl_base_v1-0" if kind != "SDXL" else "sd_v1"}
    for shapes in ({f"{KOHYA}.lora_down.weight": (8, width), f"{KOHYA}.lora_up.weight": (640, 8), f"{KOHYA}.alpha": ()},
                   {f"{DIFFUSERS}.lora_A.weight": (8, width)}, {f"{KOHYA}.hada_w1_b": (4, width)}, {f"{KOHYA}.lokr_w1": (8, 8), f"{KOHYA}.lokr_w2": (80, width // 8)},
                   {f"{KOHYA}.lokr_w1": (8, 8), f"{KOHYA}.lokr_w2_a": (80, 4), f"{KOHYA}.lokr_w2_b": (4, width // 8)}, {f"{KOHYA}.diff": (640, width)}):
        assert kinds.lora_kind(shapes, lie) == kind, shapes


@pytest.mark.parametrize("key, metadata, kind", [
    ("lora_unet_double_blocks_0_img_attn_proj.lora_down.weight", {}, "Flux"),
    ("transformer.single_transformer_blocks.0.attn.to_k.lora_A.weight", {}, "Flux"),
    ("lora_unet_joint_blocks_0_x_block_attn_qkv.lora_down.weight", {}, "SD3"),
    ("lora_unet_blocks_0_cross_attn_k_proj.lora_down.weight", {"ss_base_model_version": "anima"}, "Anima"),
    ("lora_unet_input_blocks_1_0_in_layers_2.lora_down.weight", {}, "Unknown"),
    ("lora_te2_text_model_encoder_layers_0_mlp_fc1.lora_down.weight", {}, "SDXL"),
    ("lora_te_text_model_encoder_layers_0_mlp_fc1.lora_down.weight", {"ss_base_model_version": "sd_v1"}, "SD1.5"),
    ("x", {"ss_v2": "True"}, "SD2"), ("x", {"ss_base_model_version": "sdxl_base_v1-0"}, "SDXL"), ("x", {"ss_base_model_version": "new"}, "Unknown"),
])
def test_lora_by_name(key, metadata, kind):
    assert kinds.lora_kind({key: (4, 64)}, metadata) == kind


def test_file_is_read_again_after_a_change(tmp_path):
    import os
    path = tmp_path / "a.safetensors"
    for i, (width, kind) in enumerate(((768, "SD1.5"), (2048, "SDXL"))):
        save_file({f"{KOHYA}.lora_down.weight": torch.zeros(1, width)}, path)
        os.utime(path, (i + 1, i + 1))
        assert kinds.lora_file_kind(path, {}) == kind
    path.write_text("broken")
    assert kinds.lora_file_kind(path, {}) == "Unknown"


def test_checkpoints(tmp_path):
    unet, attention = "model.diffusion_model.", "model.diffusion_model.input_blocks.4.1.transformer_blocks.0.attn2.to_k.weight"
    clip_g, clip_l = "conditioner.embedders.1.model.ln_final.weight", "conditioner.embedders.0.model.ln_final.weight"
    middle, conv = f"{unet}middle_block.1.transformer_blocks.0.attn1.to_q.weight", f"{unet}input_blocks.0.0.weight"
    files = {
        "good": {clip_g: (1,), conv: (1, 4), middle: (1,), attention: (1, 2048)},
        "inpaint": {clip_g: (1,), conv: (1, 9), middle: (1,), attention: (1, 2048)},
        "old": {"cond_stage_model.x": (1,), conv: (1, 4), attention: (1, 768)},
        "two": {"cond_stage_model.x": (1,), conv: (1, 4), attention: (1, 1024)},
        "refiner": {clip_l: (1,), conv: (1, 4), attention: (1, 1280)},
        "flux": {f"{unet}double_blocks.0.x": (1,)},
        "sd3": {f"{unet}x_embedder.proj.weight": (1,)},
        "some.vae": {"decoder.x": (1,)},
    }
    for name, shapes in files.items():
        save_file({key: torch.zeros(shape) for key, shape in shapes.items()}, tmp_path / f"{name}.safetensors")
    (tmp_path / "broken.safetensors").write_text("no")
    found = CheckpointList(tmp_path, tmp_path / "hashes.json")
    assert [(x.path.stem, x.kind, x.problem) for x in found.items] == [("good", "SDXL", None)]
    assert {x.path.stem: x.kind for x in found.others} == {"inpaint": "SDXL", "old": "SD1.5", "two": "SD2", "refiner": "SDXL refiner", "flux": "Flux", "sd3": "SD3", "broken": "Unknown"}
    assert all(x.problem for x in found.others) and found.find("old") is None
    json.dumps([x.problem for x in found.others])
