"""LoRA, LoHa, LoKr and DoRA, plus the `diff` and `norm` layers LyCORIS files can hold.

Weights are merged into the layer and restored from a CPU backup.

Ported from AUTOMATIC1111/stable-diffusion-webui extensions-builtin/Lora: networks.py, network.py,
network_lora.py, network_hada.py, network_lokr.py, network_full.py, network_norm.py, lyco_helpers.py,
extra_networks_lora.py, and modules/extra_networks.py, modules/hashes.py (AGPL-3.0).
IA3, GLoRA and OFT are not ported.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from safetensors import safe_open
from safetensors.torch import load_file

from kyoko.engine.denoiser import autocast
from kyoko.engine.text import CLIP_G, CLIP_L, TextualInversion
from kyoko.engine.unet import GroupNorm32


class LoraError(ValueError):
    pass


# --- prompt tags ----------------------------------------------------------------------------------

@dataclass(frozen=True)
class LoraTag:
    name: str
    te: float = 1.0
    unet: float = 1.0
    dyn_dim: int | None = None


TAG = re.compile(r"<(\w+):([^>]+)>")


def parse_tag(items: list[str]) -> LoraTag:
    """<lora:name:te:unet:dyn>, or te=, unet= and dyn= in any place."""
    positional, named = [], {}
    for item in items:
        parts = item.split("=", 2)
        if len(parts) == 2:
            named[parts[0]] = parts[1]
        else:
            positional.append(item)
    try:
        te = float(named.get("te", positional[1] if len(positional) > 1 else 1.0))
        unet = float(named.get("unet", positional[2] if len(positional) > 2 else te))
        dyn = named.get("dyn", positional[3] if len(positional) > 3 else None)
        return LoraTag(positional[0], te, unet, None if dyn is None else int(dyn))
    except (IndexError, ValueError):
        raise LoraError(f"Cannot read the tag <lora:{':'.join(items)}>") from None


def parse_prompts(prompts: list[str]) -> tuple[list[str], list[LoraTag]]:
    """Removes every <name:...> tag. The LoRAs of the first prompt are used for the whole batch."""
    found = defaultdict(list)
    for match in TAG.finditer(prompts[0]):
        found["lora" if match[1] == "lyco" else match[1]].append((match[1], match[2].split(":")))
    # A1111 groups by the written name: all of the first one seen, then the other
    tags = sorted(found["lora"], key=lambda x: x[0] != found["lora"][0][0])
    return [TAG.sub("", prompt) for prompt in prompts], [parse_tag(items) for _, items in tags]


# --- files ----------------------------------------------------------------------------------------

@dataclass
class LoraFile:
    name: str
    path: Path
    metadata: dict[str, str] = field(repr=False)
    _hash: str | None = None

    @property
    def alias(self) -> str:
        return self.metadata.get("ss_output_name", self.name)

    @property
    def short_hash(self) -> str:
        """12 characters, for "Lora hashes" in the PNG text."""
        if self._hash is None:
            self._hash = self.metadata.get("sshs_model_hash") or weights_hash(self.path)
        return self._hash[:12]


def weights_hash(path: Path) -> str:
    """sha256 without the safetensors header, as kohya and A1111 do."""
    result = hashlib.sha256()
    with open(path, "rb") as file:
        file.seek(int.from_bytes(file.read(8), "little") + 8)
        while chunk := file.read(1024 * 1024):
            result.update(chunk)
    return result.hexdigest()


def natural_sort_key(text: str):
    return [int(part) if part.isdigit() else part.lower() for part in re.split("([0-9]+)", text)]


class LoraLibrary:
    """The safetensors files of a folder, found by file name or by the name stored in the file."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.refresh()

    def refresh(self):
        self.files: dict[str, LoraFile] = {}
        self.aliases: dict[str, LoraFile] = {}
        self.ambiguous = {"none", "Addams"}
        self.unreadable: list[str] = []
        paths = [path for path in self.folder.rglob("*") if path.suffix.lower() == ".safetensors"]
        for path in sorted(paths, key=lambda p: (natural_sort_key(str(p.parent)), natural_sort_key(p.name))):
            try:
                with safe_open(path, framework="pt") as file:
                    entry = LoraFile(path.stem, path, file.metadata() or {})
            except Exception:  # a broken file must not hide the others
                self.unreadable.append(path.name)
                continue
            self.files[entry.name] = entry
            if entry.alias in self.aliases:
                self.ambiguous.add(entry.alias.lower())
            self.aliases[entry.name] = entry
            self.aliases[entry.alias] = entry

    def find(self, name: str) -> LoraFile | None:
        return (self.files if name.lower() in self.ambiguous else self.aliases).get(name)


# --- key names ------------------------------------------------------------------------------------

RESNET_NAMES = {"conv1": "in_layers_2", "conv2": "out_layers_3", "norm1": "in_layers_0", "norm2": "out_layers_0",
                "time_emb_proj": "emb_layers_1", "conv_shortcut": "skip_connection"}
BIG_G_NAMES = {"mlp_fc1": "mlp_c_fc", "mlp_fc2": "mlp_c_proj"}


def convert_diffusers_name(key: str) -> str:
    """lora_unet_down_blocks_1_attentions_0_... to diffusion_model_input_blocks_4_1_..."""
    def match(pattern):
        found = re.match(pattern, key)
        return found and [int(x) if x.isdigit() else x for x in found.groups()]

    if m := match(r"lora_unet_conv_in(.*)"):
        return f"diffusion_model_input_blocks_0_0{m[0]}"
    if m := match(r"lora_unet_conv_out(.*)"):
        return f"diffusion_model_out_2{m[0]}"
    if m := match(r"lora_unet_time_embedding_linear_(\d+)(.*)"):
        return f"diffusion_model_time_embed_{m[0] * 2 - 2}{m[1]}"
    if m := match(r"lora_unet_(down|up)_blocks_(\d+)_(attentions|resnets)_(\d+)_(.+)"):
        side, block, kind, layer, suffix = m
        index = f"input_blocks_{1 + block * 3 + layer}" if side == "down" else f"output_blocks_{block * 3 + layer}"
        if kind == "attentions":
            return f"diffusion_model_{index}_1_{suffix}"
        return f"diffusion_model_{index}_0_{RESNET_NAMES.get(suffix, suffix)}"
    if m := match(r"lora_unet_mid_block_(attentions|resnets)_(\d+)_(.+)"):
        if m[0] == "attentions":
            return f"diffusion_model_middle_block_1_{m[2]}"
        return f"diffusion_model_middle_block_{m[1] * 2}_{RESNET_NAMES.get(m[2], m[2])}"
    if m := match(r"lora_unet_down_blocks_(\d+)_downsamplers_0_conv"):
        return f"diffusion_model_input_blocks_{3 + m[0] * 3}_0_op"
    if m := match(r"lora_unet_up_blocks_(\d+)_upsamplers_0_conv"):
        return f"diffusion_model_output_blocks_{2 + m[0] * 3}_{2 if m[0] > 0 else 1}_conv"
    if m := match(r"lora_te2_text_model_encoder_layers_(\d+)_(.+)"):
        suffix = str(m[1])
        name = next((n for n in BIG_G_NAMES if n in suffix), None)
        suffix = suffix.replace(name, BIG_G_NAMES[name]) if name else suffix.replace("self_attn", "attn")
        return f"1_model_transformer_resblocks_{m[0]}_{suffix}"
    return key


def layer_names(unet, clip_l, clip_g) -> dict[str, nn.Module]:
    result = {}
    for prefix, part in (("0_", clip_l), ("1_", clip_g), ("diffusion_model_", unet)):
        result.update({prefix + name.replace(".", "_"): module for name, module in part.named_modules() if name})
    return result


def find_layer(name: str, layers: dict[str, nn.Module]) -> tuple[str, nn.Module | None]:
    key = convert_diffusers_name(name)
    if key in layers:
        return key, layers[key]
    # bigG has one matrix for q, k and v
    if (m := re.match(r"(.*)_([qkv]_proj)$", key)) and m[1] in layers:
        return key, layers[m[1]]
    if "lora_unet" in name:
        key = name.replace("lora_unet", "diffusion_model")
    elif "lora_te1_text_model" in name:
        key = name.replace("lora_te1_text_model", "0_transformer_text_model")
    return key, layers.get(key)


# --- layer types ----------------------------------------------------------------------------------

def rebuild_conventional(up, down, shape, dyn_dim=None):
    up = up.reshape(up.size(0), -1)
    down = down.reshape(down.size(0), -1)
    if dyn_dim is not None:
        up = up[:, :dyn_dim]
        down = down[:dyn_dim, :]
    return (up @ down).reshape(shape)


def rebuild_cp_decomposition(up, down, mid):
    up = up.reshape(up.size(0), -1)
    down = down.reshape(down.size(0), -1)
    return torch.einsum("n m k l, i n, m j -> i j k l", mid, up, down)


def make_weight_cp(t, wa, wb):
    temp = torch.einsum("i j k l, j r -> i r k l", t, wb)
    return torch.einsum("i j k l, i r -> r j k l", temp, wa)


class Layer:
    """The weights of one layer in a file. `updown` returns what is added to the model weight."""

    dim: int | None = None

    def __init__(self, w: dict[str, torch.Tensor], module: nn.Module, key: str):
        self.w = w
        self.is_text = "transformer" in key[:20]
        self.alpha = w["alpha"].item() if "alpha" in w else None
        self.scale = w["scale"].item() if "scale" in w else None

    def scaling(self):
        if self.scale is not None:
            return self.scale
        if self.dim is not None and self.alpha is not None:
            return self.alpha / self.dim
        return 1.0

    def rebuild(self, weight, get, dyn_dim):
        """Returns (delta, its shape, bias delta). `get` gives a tensor on the device of `weight`."""
        raise NotImplementedError

    def updown(self, weight, tag: LoraTag):
        def get(name):
            return self.w[name].to(weight.device) if name in self.w else None

        multiplier = tag.te if self.is_text else tag.unet
        delta, shape, ex_bias = self.rebuild(weight, get, tag.dyn_dim)
        if "bias" in self.w:
            bias = get("bias")
            delta = (delta.reshape(bias.shape) + bias.to(delta.dtype)).reshape(shape)
        if len(shape) == 4:
            delta = delta.reshape(shape)
        if weight.numel() == delta.numel():
            delta = delta.reshape(weight.shape)
        if ex_bias is not None:
            ex_bias = ex_bias * multiplier

        delta = delta * self.scaling()
        if "dora_scale" in self.w:
            delta = self.weight_decompose(delta, weight, get("dora_scale"))
        return delta * multiplier, ex_bias

    @staticmethod
    def weight_decompose(delta, weight, dora_scale):
        weight = weight.to(delta.dtype)
        merged = delta + weight
        norm = (
            merged.transpose(0, 1)
            .reshape(merged.shape[1], -1)
            .norm(dim=1, keepdim=True)
            .reshape(merged.shape[1], *[1] * (weight.dim() - 1))
            .transpose(0, 1)
        )
        return merged * (dora_scale.to(delta.dtype) / norm) - weight


class LoraLayer(Layer):
    def __init__(self, w, module, key):
        if "lora_up.weight" not in w:
            w = {**w, "lora_up.weight": w["lora_B.weight"], "lora_down.weight": w["lora_A.weight"]}
        super().__init__(w, module, key)
        if not isinstance(module, (nn.Linear, nn.Conv2d, nn.MultiheadAttention)):
            raise LoraError(f"{key}: LoRA weights for a layer of type {type(module).__name__}")
        self.dim = w["lora_down.weight"].shape[0]
        for name in ("lora_up.weight", "lora_down.weight"):
            weight = w[name].reshape(w[name].shape[0], -1) if not isinstance(module, nn.Conv2d) else w[name]
            if isinstance(module, nn.Conv2d) and weight.dim() == 2:
                weight = weight[:, :, None, None]
            w[name] = weight

    def rebuild(self, weight, get, dyn_dim):
        # A1111 converts these to the model type when it loads the file
        up, down = get("lora_up.weight").to(weight.dtype), get("lora_down.weight").to(weight.dtype)
        shape = [up.size(0), down.size(1)]
        if "lora_mid.weight" in self.w:
            mid = get("lora_mid.weight").to(weight.dtype)
            return rebuild_cp_decomposition(up, down, mid), shape + list(mid.shape[2:]), None
        shape += down.shape[2:]
        return rebuild_conventional(up, down, shape, dyn_dim), shape, None


class HadaLayer(Layer):
    def __init__(self, w, module, key):
        super().__init__(w, module, key)
        self.dim = w["hada_w1_b"].shape[0]

    def rebuild(self, weight, get, dyn_dim):
        w1a, w1b, w2a, w2b = (get(f"hada_{name}") for name in ("w1_a", "w1_b", "w2_a", "w2_b"))
        t1, t2 = get("hada_t1"), get("hada_t2")
        if t1 is not None:
            shape = [w1a.size(1), w1b.size(1), *t1.shape[2:]]
            first = make_weight_cp(t1, w1a, w1b)
        else:
            shape = [w1a.size(0), w1b.size(1), *w1b.shape[2:]]
            first = rebuild_conventional(w1a, w1b, shape)
        second = make_weight_cp(t2, w2a, w2b) if t2 is not None else rebuild_conventional(w2a, w2b, shape)
        return first * second, shape, None


class LokrLayer(Layer):
    def __init__(self, w, module, key):
        super().__init__(w, module, key)
        for name in ("lokr_w1_b", "lokr_w2_b"):
            if name in w:
                self.dim = w[name].shape[0]

    def rebuild(self, weight, get, dyn_dim):
        w1, w2, t2 = get("lokr_w1"), get("lokr_w2"), get("lokr_t2")
        if w1 is None:
            w1 = get("lokr_w1_a") @ get("lokr_w1_b")
        if w2 is None:
            a, b = get("lokr_w2_a"), get("lokr_w2_b")
            w2 = a @ b if t2 is None else make_weight_cp(t2, a, b)
        shape = weight.shape if weight.dim() == 4 else [w1.size(0) * w2.size(0), w1.size(1) * w2.size(1)]
        if w2.dim() == 4:
            w1 = w1.unsqueeze(2).unsqueeze(2)
        return torch.kron(w1, w2.contiguous()).reshape(shape), shape, None


class FullLayer(Layer):
    names = ("diff", "diff_b")

    def rebuild(self, weight, get, dyn_dim):
        delta = get(self.names[0])
        return delta, delta.shape, get(self.names[1])


class NormLayer(FullLayer):
    names = ("w_norm", "b_norm")


def create_layer(w, module, key) -> Layer:
    def has(*names):
        return all(name in w for name in names)

    if not hasattr(module, "weight") and not isinstance(module, nn.MultiheadAttention):
        raise LoraError(f"{key} is not a layer with weights")
    if has("lora_up.weight", "lora_down.weight") or has("lora_A.weight", "lora_B.weight"):
        return LoraLayer(w, module, key)
    if has("hada_w1_a", "hada_w1_b", "hada_w2_a", "hada_w2_b"):
        return HadaLayer(w, module, key)
    if (has("lokr_w1") or has("lokr_w1_a", "lokr_w1_b")) and (has("lokr_w2") or has("lokr_w2_a", "lokr_w2_b")):
        return LokrLayer(w, module, key)
    if has("diff"):
        return FullLayer(w, module, key)
    if has("w_norm", "b_norm"):
        return NormLayer(w, module, key)
    raise LoraError(f"{key}: unsupported LoRA type with the weights {', '.join(sorted(w))}")


# --- loading and merging --------------------------------------------------------------------------

@dataclass
class Lora:
    file: LoraFile
    layers: dict[str, Layer]
    embeddings: dict[str, TextualInversion]  # textual inversions stored in the file
    unmatched: list[str]  # keys that belong to no SDXL layer


def load_lora(file: LoraFile, layers: dict[str, nn.Module]) -> Lora:
    """layers: from layer_names()."""
    weights, modules, bundled, unmatched = defaultdict(dict), {}, defaultdict(dict), []
    for full_key, tensor in load_file(file.path).items():
        name, _, part = full_key.partition(".")
        if name == "bundle_emb":
            embedding, _, vector = part.partition(".")
            bundled[embedding][vector] = tensor
            continue
        key, module = find_layer(name, layers)
        if module is None:
            unmatched.append(full_key)
            continue
        weights[key][part] = tensor
        modules[key] = module

    embeddings = {}
    for name, data in bundled.items():
        if [data[k].shape[-1] if k in data else 0 for k in ("clip_l", "clip_g")] == [CLIP_L.width, CLIP_G.width]:
            embeddings[name] = TextualInversion(name, {k: data[k].float() for k in ("clip_l", "clip_g")}, file.path)
    return Lora(file, {key: create_layer(w, modules[key], key) for key, w in weights.items()}, embeddings, unmatched)


# A1111 merges when forward() of these runs. The layer norms of open_clip have their own forward and are skipped.
MERGED_TYPES = (nn.Linear, nn.Conv2d, nn.GroupNorm, GroupNorm32, nn.LayerNorm, nn.MultiheadAttention)


class LoraMerger:
    """Merges LoRAs into one model. apply([]) restores the original weights exactly."""

    def __init__(self, unet, clip_l, clip_g):
        self.layers = layer_names(unet, clip_l, clip_g)
        self.targets = {key: module for key, module in self.layers.items() if type(module) in MERGED_TYPES}
        self.backup: dict[str, list] = {}
        self.current: list = []
        self.errors: dict[str, int] = {}

    @torch.no_grad()
    def apply(self, loras: list[tuple[Lora, LoraTag]]) -> dict[str, int]:
        """Replaces the merged set. Returns {tag name: number of layers that failed}."""
        # A file named twice is one object in A1111: merged twice, both times with the last multipliers
        last = {tag.name: tag for _, tag in loras}
        wanted = [(lora, last[tag.name]) for lora, tag in loras]
        if len(wanted) == len(self.current) and all(a[0] is b[0] and a[1] == b[1] for a, b in zip(wanted, self.current)):
            return self.errors
        self.restore()

        self.current = wanted
        for lora, tag in wanted:
            for key in self._touched(lora):
                weight = next(self.targets[key].parameters())
                try:
                    # A1111 merges in the first forward, so under autocast: matmul in float16, norm in float32
                    with autocast(weight.dtype, weight.device):
                        self._merge(key, lora.layers, tag)
                except RuntimeError:  # shape mismatch: A1111 skips the layer and counts it
                    self.errors[tag.name] = self.errors.get(tag.name, 0) + 1
        return self.errors

    def _touched(self, lora):
        keys = dict.fromkeys(re.sub(r"_(q|k|v|out)_proj$", "", key) if key not in self.targets else key
                             for key in lora.layers)
        return [key for key in keys if key in self.targets]

    def _merge(self, key, layers, tag):
        module = self.targets[key]
        if isinstance(module, nn.MultiheadAttention):
            parts = [layers.get(f"{key}_{name}_proj") for name in ("q", "k", "v", "out")]
            if key in layers and not all(parts):
                raise RuntimeError("no q, k, v and out weights")
            if not all(parts):
                return  # A1111 needs all four
            out = module.out_proj
            self._store(key, (module, "in_proj_weight"), (out, "weight"), (out, "bias"))
            deltas = [part.updown(w, tag)[0] for part, w in zip(parts, module.in_proj_weight.chunk(3, 0))]
            delta = torch.vstack(deltas)
            delta_out, ex_bias = parts[3].updown(out.weight, tag)
            module.in_proj_weight += delta
            out.weight += delta_out
            if ex_bias is not None:
                out.bias += ex_bias
            return

        weight, bias = module.weight, module.bias
        self._store(key, (module, "weight"), (module, "bias"))
        delta, ex_bias = layers[key].updown(weight, tag)
        weight.copy_((weight.to(delta.dtype) + delta).to(weight.dtype))
        if ex_bias is not None:
            if bias is None:
                module.bias = nn.Parameter(ex_bias.to(weight.dtype), requires_grad=False)
            else:
                bias.copy_((bias + ex_bias).to(bias.dtype))

    def _store(self, key, *fields):
        if key not in self.backup:
            tensors = [(owner, name, getattr(owner, name)) for owner, name in fields]
            self.backup[key] = [(o, n, None if t is None else t.detach().to("cpu", copy=True)) for o, n, t in tensors]

    @torch.no_grad()
    def restore(self):
        for fields in self.backup.values():
            for owner, name, tensor in fields:
                if tensor is None:
                    setattr(owner, name, None)
                else:
                    getattr(owner, name).copy_(tensor)
        self.backup.clear()
        self.current, self.errors = [], {}
