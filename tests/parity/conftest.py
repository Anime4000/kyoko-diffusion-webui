"""Loads real A1111 modules with stubbed globals, so they run without Gradio or a checkpoint.

A1111 path: KYOKO_A1111_REF, else ../a1111-ref. Other references: .refs/ (scripts/fetch_refs.py).
"""

import __future__
import ast
import importlib.util
import os
import re
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
A1111 = Path(os.environ.get("KYOKO_A1111_REF", ROOT.parent / "a1111-ref"))
REFS = ROOT / ".refs"
WILDCARDS = REFS / "stable-diffusion-webui-wildcards/scripts/wildcards.py"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _stub(name, **attrs):
    module = types.ModuleType(name)
    module.__dict__.update(attrs)
    sys.modules[name] = module
    return module


class A1111Ref:
    def __init__(self):
        from kyoko.config import EngineSettings

        cpu = torch.device("cpu")
        self.opts = types.SimpleNamespace()
        self.reset = lambda **kw: self.opts.__dict__.update({**EngineSettings().__dict__, "textual_inversion_add_hashes_to_infotext": False, **kw})
        self.reset()

        package = _stub("modules")
        package.__path__ = []
        shared = _stub("modules.shared", opts=self.opts, device=cpu, sd_model=types.SimpleNamespace(is_sdxl=True))
        devices = _stub("modules.devices", device=cpu, cpu=cpu, torch_npu_set_device=lambda: None)
        db = types.SimpleNamespace(find_embedding_at_position=lambda tokens, position: (None, None))
        self.hijack = types.SimpleNamespace(embedding_db=db, fixes=None, extra_generation_params={})
        hijack_module = _stub("modules.sd_hijack", model_hijack=self.hijack)
        package.shared, package.devices, package.sd_hijack = shared, devices, hijack_module

        for name in ["prompt_parser", "sd_emphasis", "rng_philox", "rng", "sd_hijack_clip"]:
            module = _load(f"modules.{name}", A1111 / "modules" / f"{name}.py")
            setattr(package, name, module)
            setattr(self, name, module)

    def function(self, file, name, **scope):
        """One top-level function or class from a file too heavy to import."""
        tree = ast.parse((A1111 / file).read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name == name)
        flags = __future__.annotations.compiler_flag  # do not evaluate type hints
        exec(compile(ast.Module([node], []), file, "exec", flags), scope)
        return scope[name]

    def option_defaults(self, path=A1111 / "modules/shared_options.py"):
        """{name: default} read from the source."""
        tree = ast.parse(path.read_text(encoding="utf-8"))
        found = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for key, value in zip(node.keys, node.values):
                while isinstance(value, ast.Call) and getattr(value.func, "attr", "OptionInfo") != "OptionInfo":
                    value = value.func.value  # OptionInfo(...).info(...)
                if isinstance(key, ast.Constant) and isinstance(value, ast.Call) and value.args and "OptionInfo" in (getattr(value.func, "id", ""), getattr(value.func, "attr", "")):
                    try:
                        found[key.value] = ast.literal_eval(value.args[0])
                    except ValueError:
                        pass
        return found

    def wildcard_defaults(self):
        """Of the wildcards extension: shared.opts.add_option(name, shared.OptionInfo(default, ...))"""
        source = WILDCARDS.read_text(encoding="utf-8")
        return {name: value == "True" for name, value in re.findall(r'add_option\("(\w+)", shared\.OptionInfo\((True|False)', source)}


@pytest.fixture(scope="session")
def _a1111():
    if not (A1111 / "modules/prompt_parser.py").exists():
        pytest.skip(f"A1111 not found at {A1111}. Set KYOKO_A1111_REF.")
    return A1111Ref()


@pytest.fixture
def ref(_a1111):
    _a1111.reset()
    yield _a1111
    _a1111.reset()


@pytest.fixture(scope="session")
def kdiff(_a1111):
    """k-diffusion sampling and external, plus A1111's sd_schedulers."""
    path = REFS / "k-diffusion/k_diffusion"
    if not path.exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    try:
        import torchdiffeq  # noqa: F401
    except ImportError:
        _stub("torchdiffeq", odeint=None)
    package = _stub("k_diffusion")
    package.__path__ = [str(path)]
    for name in ["utils", "sampling", "external"]:
        setattr(package, name, _load(f"k_diffusion.{name}", path / f"{name}.py"))
    package.schedulers = _load("modules.sd_schedulers", A1111 / "modules/sd_schedulers.py")
    return package


@pytest.fixture(scope="session")
def sgm(_a1111):
    """sgm modules patched as A1111 does with --opt-sdp-no-mem-attention."""
    path = REFS / "generative-models/sgm"
    if not path.exists():
        pytest.skip("Run: python scripts/fetch_refs.py")

    class ListConfig(list):
        pass

    omegaconf = _stub("omegaconf", ListConfig=ListConfig, OmegaConf=None)
    omegaconf.listconfig = _stub("omegaconf.listconfig", ListConfig=ListConfig)
    for name in ["fsspec", "kornia"]:
        if importlib.util.find_spec(name) is None:
            _stub(name)
    for name in ["sgm", "sgm.modules", "sgm.modules.diffusionmodules", "sgm.modules.autoencoding",
                 "sgm.modules.distributions", "sgm.modules.encoders"]:
        _stub(name).__path__ = [str(path.joinpath(*name.split(".")[1:]))]

    from importlib import import_module

    ref = types.SimpleNamespace(
        attention=import_module("sgm.modules.attention"),
        openaimodel=import_module("sgm.modules.diffusionmodules.openaimodel"),
        model=import_module("sgm.modules.diffusionmodules.model"),
        distributions=import_module("sgm.modules.distributions.distributions"),
        encoders=import_module("sgm.modules.encoders.modules"),
    )
    # sd_models_xl.py
    ref.attention.XFORMERS_IS_AVAILABLE = False
    for module in (ref.attention, ref.openaimodel, ref.model, ref.encoders):
        module.print = lambda *args, **kwargs: None

    # sd_hijack.py apply_optimizations
    ref.model.nonlinearity = torch.nn.functional.silu
    ref.openaimodel.th = _a1111.function("modules/sd_hijack_unet.py", "TorchHijackForUnet", torch=torch)()

    from einops import rearrange

    shared = types.SimpleNamespace(opts=types.SimpleNamespace(upcast_attn=False), loaded_hypernetworks=[])
    file = "modules/sd_hijack_optimizations.py"
    common = {"torch": torch, "shared": shared, "rearrange": rearrange, "default": ref.attention.default,
              "hypernetwork": types.SimpleNamespace(apply_hypernetworks=lambda _, context: (context, context))}
    cross = _a1111.function(file, "scaled_dot_product_attention_forward", **common)
    ref.attention.CrossAttention.forward = _a1111.function(
        file, "scaled_dot_product_no_mem_attention_forward", scaled_dot_product_attention_forward=cross, **common)
    block = _a1111.function(file, "sdp_attnblock_forward", **common)
    ref.model.AttnBlock.forward = _a1111.function(
        file, "sdp_no_mem_attnblock_forward", sdp_attnblock_forward=block, **common)
    return ref


def randomize(module, seed=0):
    """Random weights everywhere. sgm starts some layers at zero, which would hide errors."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            std = parameter[0].numel() ** -0.5 if parameter.dim() > 1 else 0.5
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * std)
    return module.eval()


def shapes(module):
    return {name: tuple(tensor.shape) for name, tensor in module.state_dict().items()}
