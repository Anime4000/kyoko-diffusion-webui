"""Loads real A1111 modules with stubbed globals, so they run without Gradio or a checkpoint.

A1111 path: KYOKO_A1111_REF, else ../a1111-ref. Other references: .refs/ (scripts/fetch_refs.py).
"""

import ast
import importlib.util
import os
import sys
import types
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
A1111 = Path(os.environ.get("KYOKO_A1111_REF", ROOT.parent / "a1111-ref"))
REFS = ROOT / ".refs"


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
        """One top-level function from a file too heavy to import."""
        tree = ast.parse((A1111 / file).read_text(encoding="utf-8"))
        node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module([node], []), file, "exec"), scope)
        return scope[name]

    def option_defaults(self):
        """{name: default} read from shared_options.py."""
        tree = ast.parse((A1111 / "modules/shared_options.py").read_text(encoding="utf-8"))
        found = {}
        for node in ast.walk(tree):
            if not isinstance(node, ast.Dict):
                continue
            for key, value in zip(node.keys, node.values):
                while isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
                    value = value.func.value  # OptionInfo(...).info(...)
                if isinstance(key, ast.Constant) and isinstance(value, ast.Call) and value.args and getattr(value.func, "id", "") == "OptionInfo":
                    try:
                        found[key.value] = ast.literal_eval(value.args[0])
                    except ValueError:
                        pass
        return found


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
