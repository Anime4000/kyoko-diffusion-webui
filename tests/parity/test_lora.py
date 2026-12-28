"""Runs A1111's Lora extension: its loader, and its merge inside the patched torch forwards.

KYOKO_LORAS: folder with real files. Default: the Lora folder of an A1111 install beside this repository.
"""

import copy
import json
import os
import re
import struct
import sys
import types
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from conftest import A1111, ROOT, _load, _stub, randomize
from kyoko.engine import lora, text
from kyoko.engine.lora import LoraFile, LoraTag
from kyoko.engine.unet import UNet, UNetConfig
from test_text import SMALL_G, SMALL_L, reference_clip_g, reference_clip_l
from test_unet import SMALL, inputs, reference as reference_unet

EXTENSION = A1111 / "extensions-builtin/Lora"
SOURCE = Path(os.environ.get("KYOKO_LORAS", ROOT.parent / "stable-diffusion-webui/models/Lora"))
DEVICES = ["cpu", pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA"))]


@pytest.fixture(scope="module")
def ext(_a1111):
    """The extension's modules. The patches on torch.nn are active only inside `with ext.patched()`."""
    saved = dict(sys.modules)
    from safetensors import safe_open
    from safetensors.torch import load_file

    class QkvLinear(nn.Linear):
        pass

    def metadata(filename):
        with safe_open(filename, framework="pt") as file:
            return file.metadata() or {}

    def display(e, task):
        raise e

    package = sys.modules["modules"]
    shared = sys.modules["modules.shared"]
    shared.cmd_opts = types.SimpleNamespace(lora_dir="unused", lyco_dir_backcompat="unused", no_hashing=False)
    shared.walk_files = lambda *args, **kwargs: []
    _a1111.opts.lora_functional, _a1111.opts.lora_in_memory_limit = False, 0
    _stub("gradio")
    sd3 = _stub("modules.models.sd3")
    package.models = _stub("modules.models", sd3=sd3)
    sd3.mmdit = _stub("modules.models.sd3.mmdit", QkvLinear=QkvLinear)
    package.sd_models = _stub("modules.sd_models", read_metadata_from_safetensors=metadata, read_state_dict=load_file)
    package.cache = _stub("modules.cache", cached_data_for_file=lambda sub, title, name, func: func(), cache=lambda name: {},
                          dump_cache=lambda: None)
    package.errors = _stub("modules.errors", display=display, report=print)
    package.scripts = _stub("modules.scripts")
    package.hashes = _load("modules.hashes", A1111 / "modules/hashes.py")
    package.patches = _load("modules.patches", A1111 / "modules/patches.py")
    package.extra_networks = _load("modules.extra_networks", A1111 / "modules/extra_networks.py")
    package.textual_inversion = _stub("modules.textual_inversion")
    package.textual_inversion.textual_inversion = _stub("modules.textual_inversion.textual_inversion")
    make_dir = os.makedirs
    os.makedirs = lambda *args, **kwargs: None  # networks.py creates its folder on import
    sys.path.insert(0, str(EXTENSION))
    try:
        import extra_networks_lora
        import lora_patches
        import networks
    finally:
        sys.path.remove(str(EXTENSION))
        os.makedirs = make_dir
    networks.extra_network_lora = extra_networks_lora.ExtraNetworkLora()

    class Patched:
        def __enter__(self):
            networks.originals = lora_patches.LoraPatches()

        def __exit__(self, *args):
            networks.originals.undo()

    yield types.SimpleNamespace(networks=networks, patched=Patched, shared=shared, extra_networks=package.extra_networks,
                                network=sys.modules["network"], devices=sys.modules["modules.devices"])
    for name in set(sys.modules) - set(saved):
        if str(EXTENSION) in str(getattr(sys.modules[name], "__file__", "")):
            del sys.modules[name]


class Pair:
    """Our small models, and the original classes with the same weights."""

    def __init__(self, ext, sgm, device, dtype):
        self.ext, self.device, self.dtype = ext, device, dtype
        l, g = randomize(reference_clip_l(sgm, SMALL_L), 1), randomize(reference_clip_g(sgm, SMALL_G), 2)
        unet = randomize(reference_unet(sgm, SMALL), 3)
        self.mine = [UNet(SMALL), text.ClipL(SMALL_L), text.ClipG(SMALL_G)]
        self.theirs = [unet, l, g]
        for a, b in zip(self.mine, self.theirs):
            a.load_state_dict(b.state_dict())
            for module in (a, b):
                module.to(device, dtype).requires_grad_(False).eval()
        self.original = [copy.deepcopy(module.state_dict()) for module in self.mine]

        wrapper = nn.Module()
        wrapper.diffusion_model = unet
        ext.shared.sd_model = types.SimpleNamespace(
            is_sdxl=True, model=wrapper, conditioner=types.SimpleNamespace(embedders=[
                types.SimpleNamespace(wrapped=l), types.SimpleNamespace(wrapped=g), object()]))
        ext.networks.assign_network_names_to_compvis_modules(ext.shared.sd_model)
        self.merger = lora.LoraMerger(*self.mine)
        ext.devices.dtype, ext.devices.torch_gc = dtype, lambda: None
        self.on_disk = {}

    def forward(self):
        """Everything A1111 runs in one generation."""
        unet, l, g = self.theirs
        tokens = torch.randint(0, 49408, (1, 77), device=self.device)
        x = torch.randn(1, 77, SMALL_G.width, device=self.device, dtype=self.dtype).permute(1, 0, 2)
        autocast = torch.autocast("cuda", enabled=self.device == "cuda")
        with torch.no_grad(), autocast:
            l.transformer(input_ids=tokens)
            for block in g.model.transformer.resblocks:
                x = block(x)
            g.model.ln_final(x)
            unet(*inputs((16, 16), self.dtype, self.device))

    def apply_theirs(self, files, tags):
        networks = self.ext.networks
        networks.extra_network_lora.errors.clear()
        networks.available_networks.clear()
        networks.available_network_aliases.clear()
        for file in files:
            entry = self.ext.network.NetworkOnDisk(file.name, str(file.path))
            networks.available_networks[file.name] = networks.available_network_aliases[file.name] = entry
        networks.load_networks([t.name for t in tags], [t.te for t in tags], [t.unet for t in tags], [t.dyn_dim for t in tags])
        with self.ext.patched():
            self.forward()
        return dict(networks.extra_network_lora.errors)

    def apply_mine(self, files, tags):
        files = {file.name: file for file in files}
        loaded = {name: lora.load_lora(file, self.merger.layers) for name, file in files.items()}
        return self.merger.apply([(loaded[tag.name], tag) for tag in tags]), loaded

    def compare(self):
        """Every weight must be equal, and some must have changed."""
        changed = 0
        for a, b, start in zip(self.mine, self.theirs, self.original):
            other = b.state_dict()
            for name, value in a.state_dict().items():
                assert torch.equal(value, other[name]), name
                changed += name not in start or not torch.equal(value, start[name])
        return changed

    def assert_restored(self):
        for module, start in zip(self.mine, self.original):
            now = module.state_dict()
            assert now.keys() == start.keys()
            assert all(torch.equal(now[name], start[name]) for name in start)


@pytest.fixture(params=DEVICES)
def pair(ext, sgm, request):
    torch.manual_seed(0)
    yield Pair(ext, sgm, request.param, torch.float16 if request.param == "cuda" else torch.float32)
    ext.networks.loaded_networks.clear()
    ext.networks.networks_in_memory.clear()


# --- synthetic files ------------------------------------------------------------------------------

class Maker:
    def __init__(self, layers, dtype=torch.float32, seed=0):
        self.layers, self.dtype = layers, dtype
        self.generator = torch.Generator().manual_seed(seed)

    new_bias = False  # give a bias to layers that have none

    def rand(self, *shape):
        return (torch.randn(shape, generator=self.generator) * 0.3).to(self.dtype)

    def shape(self, module):
        return tuple(module.out_proj.weight.shape if isinstance(module, nn.MultiheadAttention) else module.weight.shape)

    def weights(self, kind, shape, rank=4):
        out, into, *kernel = shape
        conv = len(shape) == 4
        ones = [1, 1] if conv else []
        flat = into * (kernel[0] * kernel[1] if conv else 1)
        alpha = {"alpha": torch.tensor(2.0)}
        if kind in ("lora", "peft", "dora"):
            names = ("lora_B.weight", "lora_A.weight") if kind == "peft" else ("lora_up.weight", "lora_down.weight")
            w = {names[0]: self.rand(out, rank, *ones), names[1]: self.rand(rank, into, *kernel), **({} if kind == "peft" else alpha)}
            if kind == "dora":
                w["dora_scale"] = self.rand(1, into, *ones).abs() + 1
            return w
        if kind == "locon_mid" and conv:
            return {"lora_up.weight": self.rand(out, rank, 1, 1), "lora_down.weight": self.rand(rank, into, 1, 1),
                    "lora_mid.weight": self.rand(rank, rank, *kernel), **alpha}
        if kind == "locon_mid":
            return self.weights("lora", shape, rank)
        if kind == "loha_cp" and conv:
            return {"hada_w1_a": self.rand(rank, out), "hada_w1_b": self.rand(rank, into), "hada_t1": self.rand(rank, rank, *kernel),
                    "hada_w2_a": self.rand(rank, out), "hada_w2_b": self.rand(rank, into), "hada_t2": self.rand(rank, rank, *kernel), **alpha}
        if kind in ("loha", "loha_cp"):
            return {"hada_w1_a": self.rand(out, rank), "hada_w1_b": self.rand(rank, flat),
                    "hada_w2_a": self.rand(out, rank), "hada_w2_b": self.rand(rank, flat), **alpha}
        if kind.startswith("lokr"):
            f = 2 if out % 2 == 0 and into % 2 == 0 else 1
            w = {"lokr_w1": self.rand(f, f), **alpha}
            if kind == "lokr_full":
                return {**w, "lokr_w2": self.rand(out // f, into // f, *kernel)}
            if kind == "lokr_cp" and conv:
                return {**w, "lokr_t2": self.rand(rank, rank, *kernel), "lokr_w2_a": self.rand(rank, out // f),
                        "lokr_w2_b": self.rand(rank, into // f)}
            w = {"lokr_w1_a": self.rand(f, rank), "lokr_w1_b": self.rand(rank, f), **alpha}
            if conv:
                return {**w, "lokr_w2": self.rand(out // f, into // f, *kernel)}
            return {**w, "lokr_w2_a": self.rand(out // f, rank), "lokr_w2_b": self.rand(rank, into // f)}
        if kind == "full":
            return {"diff": self.rand(*shape), "diff_b": self.rand(out)}
        raise KeyError(kind)

    def file(self, folder, kind, name=None, metadata=None, only=None):
        """All layers of the model, with the key names kohya uses."""
        tensors = {}
        for key, module in self.layers.items():
            if only and only not in key:
                continue
            file_key = (key.replace("diffusion_model", "lora_unet").replace("0_transformer_text_model", "lora_te1_text_model"))
            big_g = re.match(r"1_model_transformer_resblocks_(\d+)_(.*)", key)
            if big_g:
                names = {"attn": "self_attn", "mlp_c_fc": "mlp_fc1", "mlp_c_proj": "mlp_fc2"}
                if big_g[2] not in names:
                    continue
                file_key = f"lora_te2_text_model_encoder_layers_{big_g[1]}_{names[big_g[2]]}"
            if type(module) in (nn.Linear, nn.Conv2d):
                w = self.weights(kind, self.shape(module))
                if module.bias is None and not self.new_bias:
                    w.pop("diff_b", None)
                tensors.update({f"{file_key}.{k}": v for k, v in w.items()})
            elif isinstance(module, nn.MultiheadAttention):
                for part in ("q", "k", "v", "out"):
                    w = self.weights(kind, self.shape(module))
                    tensors.update({f"{file_key}_{part}_proj.{k}": v for k, v in w.items()})
            elif kind == "full" and type(module) in lora.MERGED_TYPES:
                size = module.weight.shape
                tensors.update({f"{file_key}.w_norm": self.rand(*size), f"{file_key}.b_norm": self.rand(*size)})
        path = Path(folder) / f"{name or kind}.safetensors"
        save_file(tensors, path, metadata)
        return LoraFile(path.stem, path, metadata or {})


KINDS = ["lora", "peft", "dora", "locon_mid", "loha", "loha_cp", "lokr", "lokr_full", "lokr_cp", "full"]


@pytest.mark.parametrize("kind", KINDS)
def test_merge(pair, tmp_path, kind):
    for dtype in (torch.float32, torch.bfloat16):
        file = Maker(pair.merger.layers, dtype).file(tmp_path, kind, f"{kind}_{dtype}"[-20:].replace(".", "_"))
        tags = [LoraTag(file.name, 0.7, 0.9)]
        theirs = pair.apply_theirs([file], tags)
        mine, loaded = pair.apply_mine([file], tags)
        assert loaded[file.name].unmatched == []
        assert mine == theirs == {}
        assert pair.compare() > 300
        pair.merger.apply([])
        pair.assert_restored()


def test_stack_change_and_remove(pair, tmp_path):
    make = Maker(pair.merger.layers)
    files = [make.file(tmp_path, kind) for kind in ("lora", "loha", "dora", "full")]
    for tags in [
        [LoraTag("lora", 0.8, 0.8), LoraTag("loha", 1, 0.3)],
        [LoraTag("loha", 1, 0.3), LoraTag("lora", 0.8, 0.8)],
        [LoraTag("lora", 0.8, 0.8, dyn_dim=2), LoraTag("dora", 0, 1), LoraTag("full", -0.5, 1)],
        [LoraTag("lora", 0.5, 0.5), LoraTag("lora", 0.2, 0.9)],  # one file twice
    ]:
        pair.apply_theirs(files, tags)
        pair.apply_mine(files, tags)
        assert pair.compare() > 300
    pair.apply_theirs(files, [])
    pair.apply_mine(files, [])
    assert pair.compare() == 0
    pair.assert_restored()


@pytest.mark.parametrize("pair", ["cpu"], indirect=True)
def test_new_bias(pair, tmp_path):
    """Works in A1111 only in float32 and only for the first LoRA. After that it raises an error."""
    make = Maker(pair.merger.layers)
    make.new_bias = True
    file, tags = make.file(tmp_path, "full"), [LoraTag("full")]
    pair.apply_theirs([file], tags)
    pair.apply_mine([file], tags)
    assert pair.compare() > 300
    pair.merger.apply([])
    pair.assert_restored()


def test_wrong_shape_is_skipped(pair, tmp_path):
    make = Maker(pair.merger.layers)
    file = make.file(tmp_path, "lora")
    from safetensors.torch import load_file
    tensors = load_file(file.path)
    key = "lora_unet_input_blocks_0_0.lora_up.weight"
    tensors[key] = torch.ones(7, *tensors[key].shape[1:])
    save_file(tensors, tmp_path / "bad.safetensors")
    file = LoraFile("bad", tmp_path / "bad.safetensors", {})
    theirs = pair.apply_theirs([file], [LoraTag("bad")])
    mine, _ = pair.apply_mine([file], [LoraTag("bad")])
    assert mine == theirs == {"bad": 1}
    assert pair.compare() > 300


def test_unsupported_type(pair, tmp_path):
    save_file({"lora_unet_input_blocks_0_0.oft_blocks": torch.ones(1)}, tmp_path / "oft.safetensors")
    with pytest.raises(lora.LoraError, match="oft_blocks"):
        lora.load_lora(LoraFile("oft", tmp_path / "oft.safetensors", {}), pair.merger.layers)


def test_bundled_embedding(pair, tmp_path):
    save_file({"bundle_emb.style.clip_l": torch.ones(2, 768), "bundle_emb.style.clip_g": torch.ones(2, 1280),
               "bundle_emb.sd1.string_to_param.*": torch.ones(2, 768)}, tmp_path / "b.safetensors")
    loaded = lora.load_lora(LoraFile("b", tmp_path / "b.safetensors", {}), pair.merger.layers)
    assert list(loaded.embeddings) == ["style"] and loaded.embeddings["style"].vectors == 2


# --- names ----------------------------------------------------------------------------------------

def diffusers_names():
    """Key names of the diffusers SDXL UNet."""
    block = ["transformer_blocks_0_attn1_to_q", "transformer_blocks_1_ff_net_0_proj", "proj_in", "proj_out"]
    resnet = [*lora.RESNET_NAMES]
    names = ["lora_unet_conv_in", "lora_unet_conv_out", "lora_unet_time_embedding_linear_1", "lora_unet_time_embedding_linear_2",
             "lora_unet_add_embedding_linear_1"]
    names += [f"lora_unet_down_blocks_{b}_resnets_{i}_{n}" for b in range(3) for i in range(2) for n in resnet]
    names += [f"lora_unet_up_blocks_{b}_resnets_{i}_{n}" for b in range(3) for i in range(3) for n in resnet]
    names += [f"lora_unet_down_blocks_{b}_attentions_{i}_{n}" for b in (1, 2) for i in range(2) for n in block]
    names += [f"lora_unet_up_blocks_{b}_attentions_{i}_{n}" for b in (0, 1) for i in range(3) for n in block]
    names += [f"lora_unet_mid_block_attentions_0_{n}" for n in block]
    names += [f"lora_unet_mid_block_resnets_{i}_{n}" for i in (0, 1) for n in resnet]
    names += [f"lora_unet_down_blocks_{b}_downsamplers_0_conv" for b in (0, 1)]
    names += [f"lora_unet_up_blocks_{b}_upsamplers_0_conv" for b in (0, 1)]
    names += [f"lora_te{e}_text_model_encoder_layers_{i}_{n}" for e in (1, 2) for i in (0, 11) for n in
              ("self_attn_q_proj", "self_attn_out_proj", "mlp_fc1", "mlp_fc2", "layer_norm1")]
    return names


@pytest.fixture(scope="module")
def full_layers():
    with torch.device("meta"):
        return lora.layer_names(UNet(UNetConfig()), text.ClipL(), text.ClipG())


def test_diffusers_names(ext, full_layers):
    matched = 0
    for name in diffusers_names():
        assert lora.convert_diffusers_name(name) == ext.networks.convert_diffusers_name_to_compvis(name, False), name
        matched += lora.find_layer(name, full_layers)[1] is not None
    assert matched > 100


def test_layer_names(ext, sgm, full_layers):
    """Same names as A1111 gives, for the full SDXL config."""
    with torch.device("meta"):
        wrapper = nn.Module()
        wrapper.diffusion_model = reference_unet(sgm, UNetConfig())
        embedders = [reference_clip_l(sgm, text.CLIP_L), reference_clip_g(sgm, text.CLIP_G)]
    model = types.SimpleNamespace(is_sdxl=True, model=wrapper, conditioner=types.SimpleNamespace(
        embedders=[types.SimpleNamespace(wrapped=e) for e in embedders]))
    ext.shared.sd_model = model
    ext.networks.assign_network_names_to_compvis_modules(model)

    def with_weights(layers):
        return {k: tuple(m.weight.shape) for k, m in layers.items() if isinstance(getattr(m, "weight", None), torch.Tensor)}

    assert with_weights(full_layers) == with_weights(model.network_layer_mapping)


# --- prompt tags, names, hashes -------------------------------------------------------------------

@pytest.mark.parametrize("prompt", [
    "1girl, <lora:a:0.8>, solo", "<lora:a>", "<lora:a:0.5:0.7>", "<lora:a:0.5:0.7:16>", "<lora:a:te=0.2:unet=0.9:dyn=4>",
    "<lora:a:0.5:unet=1>", "<lora:a:0.5><lyco:b:0.2><lora:c:1>", "<lyco:b:0.2><lora:a:0.5><lyco:c:1>",
    "x <hypernet:h:1> <lora:name with space:-1>", "no tags", "<lora:>", "a < b > c",
])
def test_tags(ext, monkeypatch, prompt):
    prompts = [prompt, "second <lora:z:1>"]
    clean, data = ext.extra_networks.parse_prompts(prompts)
    seen = []
    monkeypatch.setattr(ext.networks, "load_networks", lambda *args: seen.append(args))
    monkeypatch.setitem(ext.extra_networks.extra_network_registry, "lora", ext.networks.extra_network_lora)
    monkeypatch.setitem(ext.extra_networks.extra_network_aliases, "lyco", ext.networks.extra_network_lora)
    ext.shared.opts.sd_lora, ext.shared.opts.lora_add_hashes_to_infotext = "None", False
    ext.extra_networks.activate(types.SimpleNamespace(scripts=None), data)
    mine, tags = lora.parse_prompts(prompts)
    assert mine == clean
    assert [tuple(x) for x in zip(*seen[0])] == [(t.name, t.te, t.unet, t.dyn_dim) for t in tags]


def test_bad_tag():
    with pytest.raises(lora.LoraError, match="lora:a:strong"):
        lora.parse_prompts(["<lora:a:strong>"])


def test_library(ext, tmp_path, monkeypatch):
    (tmp_path / "sub").mkdir()
    tensors = {"x": torch.arange(5.0)}
    for name, metadata in [("a", None), ("b", {"ss_output_name": "pretty"}), ("sub/c", {"ss_output_name": "twin"}),
                           ("sub/d", {"ss_output_name": "twin"}), ("e10", {"sshs_model_hash": "0123456789abcdef"}), ("e9", {"ss_output_name": "a"})]:
        save_file(tensors, tmp_path / f"{name}.safetensors", metadata)
    util = types.SimpleNamespace(opts=types.SimpleNamespace(list_hidden_files=True))
    scope = {"os": os, "shared": util, "re": re}
    scope["natural_sort_key"] = ext_function(ext, "natural_sort_key", **scope)
    monkeypatch.setattr(ext.shared, "walk_files", ext_function(ext, "walk_files", **scope))
    ext.shared.cmd_opts.lora_dir = str(tmp_path)
    ext.networks.list_available_networks()

    library = lora.LoraLibrary(tmp_path)
    networks = ext.networks
    assert list(library.files) == list(networks.available_networks)
    for name in ["a", "b", "pretty", "twin", "c", "d", "e9", "e10", "none", "missing"]:
        table = networks.available_networks if name.lower() in networks.forbidden_network_aliases else networks.available_network_aliases
        theirs, mine = table.get(name), library.find(name)
        assert (mine and str(mine.path)) == (theirs and theirs.filename), name
        if theirs:
            theirs.read_hash()
            assert mine.short_hash == theirs.shorthash


def ext_function(ext, name, **scope):
    import ast
    source = (A1111 / "modules/util.py").read_text(encoding="utf-8")
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == name)
    exec(compile(ast.Module([node], []), "util.py", "exec"), scope)
    return scope[name]


# --- real files -----------------------------------------------------------------------------------

def signature(path):
    with open(path, "rb") as file:
        header = json.loads(file.read(struct.unpack("<Q", file.read(8))[0]))
    header.pop("__metadata__", None)
    parts = sorted({key.partition(".")[2] for key in header} | {re.match(r"[a-z0-9]+_[a-z0-9]+_[a-z]+|[^.]*", key)[0] for key in header})
    return (*parts, *sorted({value["dtype"] for value in header.values()}))


def real_files():
    """The smallest file of every format in the folder."""
    found = {}
    for path in sorted(SOURCE.glob("*.safetensors"), key=lambda p: p.stat().st_size):
        found.setdefault(signature(path), path)
    return list(found.values())


@pytest.mark.parametrize("index", range(max(1, len(real_files()))))
def test_real_file(ext, sgm, full_layers, index):
    files = real_files()
    if not files:
        pytest.skip(f"No LoRA in {SOURCE}. Set KYOKO_LORAS.")
    file = LoraFile("real", files[index], {})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ext.devices.dtype = torch.float16
    ext.shared.sd_model = types.SimpleNamespace(is_sdxl=True, network_layer_mapping=full_layers)
    theirs = ext.networks.load_network("real", ext.network.NetworkOnDisk("real", str(file.path)))
    mine = lora.load_lora(file, full_layers)
    assert mine.layers.keys() == theirs.modules.keys()
    print("layers:", len(mine.layers), "unmatched:", len(mine.unmatched))

    theirs.te_multiplier, theirs.unet_multiplier = 0.6, 0.8
    generator = torch.Generator(device).manual_seed(0)
    for key in list(mine.layers)[::max(1, len(mine.layers) // 40)]:
        shape = theirs.modules[key].shape
        weight = torch.randn(shape, generator=generator, device=device, dtype=torch.float16) * 0.02
        with torch.autocast(device, enabled=device == "cuda"):
            a, _ = mine.layers[key].updown(weight, LoraTag("real", 0.6, 0.8))
            b, _ = theirs.modules[key].calc_updown(weight)
        assert a.dtype == b.dtype and torch.equal(a, b), key
