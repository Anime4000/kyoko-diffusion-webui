"""The A1111 script runs against stand-ins for A1111 built from the engine, then compare_dumps reads its files.

This tests the two tools. It is not a comparison with A1111.
"""

import contextlib
import json
import sys
import types
from dataclasses import fields
from pathlib import Path

import pytest
import torch
from PIL import Image
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).parent / "parity"))
from conftest import ROOT, _load, _stub  # noqa: E402
from test_lora import Maker  # noqa: E402
from test_pipeline import small  # noqa: E402, F401

from kyoko.config import EngineSettings, GenerationConfig  # noqa: E402
from kyoko.engine import samplers, schedule  # noqa: E402
from kyoko.engine.lora import LoraLibrary, parse_prompts  # noqa: E402
from kyoko.engine.rng import ImageRNG  # noqa: E402
from kyoko.prompt.chunks import tokenize_line  # noqa: E402
from tools import compare_dumps  # noqa: E402

SETTINGS = EngineSettings(randn_source="CPU", CLIP_stop_at_last_layers=2)


@pytest.fixture
def dumped(small, tmp_path, monkeypatch):  # noqa: F811
    """Returns the folder the script wrote."""
    Maker(small.merger.layers).file(tmp_path, "lora", "style")
    small.loras = LoraLibrary(tmp_path)
    saved = {name: module for name, module in sys.modules.items() if name.split(".")[0] in ("modules", "gradio")}

    class P(types.SimpleNamespace):
        def get_token_merging_ratio(self):
            return 0

        def sample(self, conditioning, unconditional_conditioning, seeds):
            sampler = sd_samplers.create_sampler(self.sampler_name, None)
            sigmas = sampler.get_sigmas(self, self.steps)
            from kyoko.engine.denoiser import CFGDenoiser, ModelDenoiser, UNetRunner
            model = schedule.DiscreteSchedule(schedule.sdxl_alphas_cumprod())
            denoiser = CFGDenoiser(ModelDenoiser(UNetRunner(small.model.unet), model), conditioning, unconditional_conditioning,
                                   self.cfg_scale, SETTINGS, self.steps)
            return samplers.sample(denoiser, self.rng, sigmas, schedule.SAMPLERS_MAP[self.sampler_name], SETTINGS)

    class Sampler:
        def __init__(self, name):
            self.info = schedule.SAMPLERS_MAP[name]

        def get_sigmas(self, p, steps):
            return schedule.get_sigmas(schedule.DiscreteSchedule(schedule.sdxl_alphas_cumprod()), self.info, p.scheduler, steps, SETTINGS)

    def process_images(p):
        p.prompts, tags = parse_prompts([p.prompt])
        p.negative_prompts = [p.negative_prompt]
        p.rng = ImageRNG((4, p.height // 8, p.width // 8), [p.seed], SETTINGS)
        small._apply_loras(tags, [])
        cond, uncond, _ = small._encode(p.prompts, p.negative_prompts, p, SETTINGS, p.steps)
        with torch.no_grad():
            latent = p.sample(conditioning=cond, unconditional_conditioning=uncond, seeds=[p.seed])
            from kyoko.engine.pipeline import to_images
            return types.SimpleNamespace(images=to_images(small.decode(latent)), infotexts=["text"])

    embedders = [types.SimpleNamespace(tokenize_line=lambda text, t=t: tokenize_line(text, t, SETTINGS)) for t in small.tokenizers]
    unet = types.SimpleNamespace(diffusion_model=small.model.unet)
    checkpoint = types.SimpleNamespace(name_for_extra="tiny")
    sd_model = types.SimpleNamespace(is_sdxl=True, model=unet, sd_checkpoint_info=checkpoint, sd_model_hash="0123456789",
                                     conditioner=types.SimpleNamespace(embedders=embedders))
    package = _stub("modules")
    _stub("gradio")
    _stub("modules.paths_internal", data_path=str(tmp_path))
    sd_samplers = package.sd_samplers = _stub("modules.sd_samplers", create_sampler=lambda name, model: Sampler(name))
    state = types.SimpleNamespace(interrupted=False, stopping_generation=False)
    package.shared = _stub("modules.shared", sd_model=sd_model, state=state, opts=types.SimpleNamespace(**SETTINGS.__dict__, sd_vae="Automatic"))
    package.devices = _stub("modules.devices", dtype=torch.float16)
    package.scripts = _stub("modules.scripts", Script=object)
    package.sd_hijack = _stub("modules.sd_hijack", model_hijack=types.SimpleNamespace(optimization_method="sdp-no-mem"))
    package.processing = _stub("modules.processing", process_images=process_images, fix_seed=lambda p: None, program_version=lambda: "v0")
    try:
        script = _load("kyoko_dump", ROOT / "tools/a1111_dump/scripts/kyoko_dump.py")
        assert set(script.OPTIONS) == {f.name for f in fields(EngineSettings)}
        config = GenerationConfig(prompt="a [cat:dog:0.5] AND (house:1.2)", negative_prompt="blurry", width=64, height=96, steps=4, seed=5)
        p = P(**config.__dict__, extra_generation_params={}, enable_hr=False)
        result = script.Script().run(p, 2, "<lora:style:0.5>")
        assert len(result.images) == 8
    finally:
        for name in [n for n in sys.modules if n.split(".")[0] in ("modules", "gradio", "kyoko_dump")]:
            del sys.modules[name]
        sys.modules.update(saved)
    folder = next((tmp_path / "outputs/kyoko_dump").iterdir())
    small.model_hash = "0123456789"
    monkeypatch.setattr(compare_dumps.Pipeline, "load", classmethod(lambda cls, *args, loras=None, **kwargs: small))
    monkeypatch.setattr(compare_dumps, "find_checkpoint", lambda folder, name: Path(name))
    return folder


def compare(folder, tmp_path, capsys):
    code = compare_dumps.main([str(folder), "--ckpt-dir", str(tmp_path), "--lora-dir", str(tmp_path), "--out", str(tmp_path / "out"), "--device", "cpu"])
    return code, capsys.readouterr().out


def test_dump_and_compare(dumped, tmp_path, capsys):
    assert len(list(dumped.glob("*.safetensors"))) == len(list(dumped.glob("*.png"))) == 8
    stages = {name.split("/")[0] for name in load_file(dumped / "007.safetensors")}
    assert stages == set(compare_dumps.STAGES) - {"image"}
    code, text = compare(dumped, tmp_path, capsys)
    assert code == 0 and "equal: 8 of 8" in text, text
    assert (tmp_path / "out" / dumped.name / "report.html").exists()

    # a change in one stage is reported as that stage
    info, tensors = compare_dumps.load_dump(dumped / "002.safetensors")
    tensors["unet"][0, 0, 0, 0] += 1
    tensors["latent"][0, 0, 0, 0] += 1
    save_file(tensors, dumped / "002.safetensors", {"run": json.dumps({**info, "torch": "2.1.2"})})
    image = Image.open(dumped / "003.png").convert("RGB")
    image.putpixel((0, 0), tuple((v + 9) % 256 for v in image.getpixel((0, 0))))
    image.save(dumped / "003.png")
    code, text = compare(dumped, tmp_path, capsys)
    assert code == 1
    assert "unet: 1 of 8" in text and "image: 1 of 8" in text and "equal: 6 of 8" in text
    assert "Torch is 2.1.2 in A1111" in text
