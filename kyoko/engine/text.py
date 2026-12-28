"""SDXL text encoders and conditioning.

`ClipL` holds the checkpoint keys under `conditioner.embedders.0.`, `ClipG` those under
`conditioner.embedders.1.`.

Ported from:
- AUTOMATIC1111/stable-diffusion-webui modules/sd_hijack_clip.py, sd_hijack_open_clip.py,
  sd_hijack.py, sd_models_xl.py, textual_inversion/textual_inversion.py (AGPL-3.0)
- Stability-AI/generative-models sgm/modules/encoders/modules.py (MIT)
- huggingface/transformers models/clip/modeling_clip.py (Apache-2.0)
- mlfoundations/open_clip src/open_clip/transformer.py (MIT)
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from kyoko.config import EngineSettings
from kyoko.engine.hashes import file_sha256
from kyoko.engine.unet import timestep_embedding
from kyoko.prompt import emphasis
from kyoko.prompt.chunks import apply_padding, empty_chunk, no_embeddings, tokenize_line

VOCAB_SIZE = 49408
CONTEXT_LENGTH = 77


@dataclass(frozen=True)
class TextConfig:
    width: int
    heads: int
    layers: int


CLIP_L = TextConfig(width=768, heads=12, layers=12)
CLIP_G = TextConfig(width=1280, heads=20, layers=32)


def causal_mask(dtype, device, blocked: float) -> torch.Tensor:
    mask = torch.full((CONTEXT_LENGTH, CONTEXT_LENGTH), blocked, dtype=dtype, device=device)
    return mask.triu_(1)


# --- CLIP-L ---------------------------------------------------------------------------------------

class ClipLAttention(nn.Module):
    """Plain matmul attention, as in the transformers version A1111 pins. SDP gives other low bits."""

    def __init__(self, c: TextConfig):
        super().__init__()
        self.heads = c.heads
        self.scale = (c.width // c.heads) ** -0.5
        self.k_proj = nn.Linear(c.width, c.width)
        self.v_proj = nn.Linear(c.width, c.width)
        self.q_proj = nn.Linear(c.width, c.width)
        self.out_proj = nn.Linear(c.width, c.width)

    def forward(self, x, mask):
        b, n, width = x.shape

        def split(t):
            return t.view(b, n, self.heads, width // self.heads).transpose(1, 2).reshape(b * self.heads, n, -1)

        q = split(self.q_proj(x) * self.scale)
        k, v = split(self.k_proj(x)), split(self.v_proj(x))
        weights = torch.bmm(q, k.transpose(1, 2)) + mask
        out = torch.bmm(F.softmax(weights, dim=-1), v)
        return self.out_proj(out.view(b, self.heads, n, -1).transpose(1, 2).reshape(b, n, width))


class ClipLMLP(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.fc1 = nn.Linear(c.width, c.width * 4)
        self.fc2 = nn.Linear(c.width * 4, c.width)

    def forward(self, x):
        x = self.fc1(x)
        return self.fc2(x * torch.sigmoid(1.702 * x))  # quick gelu


class ClipLLayer(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.self_attn = ClipLAttention(c)
        self.layer_norm1 = nn.LayerNorm(c.width)
        self.mlp = ClipLMLP(c)
        self.layer_norm2 = nn.LayerNorm(c.width)

    def forward(self, x, mask):
        x = x + self.self_attn(self.layer_norm1(x), mask)
        return x + self.mlp(self.layer_norm2(x))


class ClipLEmbeddings(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.token_embedding = nn.Embedding(VOCAB_SIZE, c.width)
        self.position_embedding = nn.Embedding(CONTEXT_LENGTH, c.width)


class ClipL(nn.Module):
    def __init__(self, config: TextConfig = CLIP_L):
        super().__init__()
        self.config = config
        text_model = nn.Module()
        text_model.embeddings = ClipLEmbeddings(config)
        text_model.encoder = nn.Module()
        text_model.encoder.layers = nn.ModuleList([ClipLLayer(config) for _ in range(config.layers)])
        text_model.final_layer_norm = nn.LayerNorm(config.width)  # in the checkpoint, never used by SDXL
        self.transformer = nn.Module()
        self.transformer.text_model = text_model

    def forward(self, tokens, settings: EngineSettings, fixes=None):
        """Returns (hidden states, None). No final layer norm."""
        model = self.transformer.text_model
        x = insert_vectors(model.embeddings.token_embedding(tokens), fixes, "clip_l")
        x = x + model.embeddings.position_embedding.weight
        mask = causal_mask(x.dtype, x.device, torch.finfo(x.dtype).min)[None]

        # hidden_states[i] is the output after i layers
        count = len(model.encoder.layers)
        stop = count + 1 - settings.CLIP_stop_at_last_layers if settings.sdxl_clip_l_skip else count - 1
        for layer in model.encoder.layers[:stop]:
            x = layer(x, mask)
        return x, None


# --- OpenCLIP bigG --------------------------------------------------------------------------------

class LayerNormKeepType(nn.LayerNorm):
    """autocast runs layer norm in float32. OpenCLIP casts back."""

    def forward(self, x):
        return super().forward(x).to(x.dtype)


class ClipGLayer(nn.Module):
    def __init__(self, c: TextConfig):
        super().__init__()
        self.ln_1 = LayerNormKeepType(c.width)
        self.attn = nn.MultiheadAttention(c.width, c.heads)
        self.ln_2 = LayerNormKeepType(c.width)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(c.width, c.width * 4)),
            ("gelu", nn.GELU()),
            ("c_proj", nn.Linear(c.width * 4, c.width)),
        ]))

    def forward(self, x, mask):
        h = self.ln_1(x)
        x = x + self.attn(h, h, h, need_weights=False, attn_mask=mask.to(x.dtype))[0]
        return x + self.mlp(self.ln_2(x))


class ClipG(nn.Module):
    def __init__(self, config: TextConfig = CLIP_G):
        super().__init__()
        self.config = config
        self.model = nn.Module()
        self.model.token_embedding = nn.Embedding(VOCAB_SIZE, config.width)
        self.model.positional_embedding = nn.Parameter(torch.zeros(CONTEXT_LENGTH, config.width))
        self.model.transformer = nn.Module()
        self.model.transformer.resblocks = nn.ModuleList([ClipGLayer(config) for _ in range(config.layers)])
        self.model.ln_final = LayerNormKeepType(config.width)
        self.model.text_projection = nn.Parameter(torch.zeros(config.width, config.width))

    def forward(self, tokens, settings: EngineSettings, fixes=None):
        """Returns (penultimate hidden states without ln_final, pooled)."""
        model = self.model
        x = insert_vectors(model.token_embedding(tokens), fixes, "clip_g")
        x = (x + model.positional_embedding).permute(1, 0, 2)
        mask = causal_mask(torch.float32, x.device, float("-inf"))

        for layer in model.transformer.resblocks[:-1]:
            x = layer(x, mask)
        penultimate = x.permute(1, 0, 2)
        last = model.ln_final(model.transformer.resblocks[-1](x, mask).permute(1, 0, 2))

        # the end token has the highest id
        pooled = last[torch.arange(last.shape[0]), tokens.argmax(dim=-1)] @ model.text_projection
        return penultimate, pooled


# --- textual inversion ----------------------------------------------------------------------------

def insert_vectors(embedded, fixes, key):
    """fixes: one list of PromptChunkFix for each prompt."""
    if not fixes or not any(fixes):
        return embedded
    result = []
    for prompt_fixes, tensor in zip(fixes, embedded):
        for offset, embedding in prompt_fixes:
            vec = embedding.vec[key].to(tensor.device)
            length = min(tensor.shape[0] - offset - 1, vec.shape[0])
            tensor = torch.cat([tensor[:offset + 1], vec[:length], tensor[offset + 1 + length:]]).to(embedded.dtype)
        result.append(tensor)
    return torch.stack(result)


@dataclass
class TextualInversion:
    name: str
    vec: dict[str, torch.Tensor]  # clip_l: (n, 768), clip_g: (n, 1280)
    path: Path | None = None
    short_hash: str = ""  # for "TI hashes" in the PNG text

    @property
    def vectors(self) -> int:
        return self.vec["clip_g"].shape[0]


class EmbeddingDatabase:
    """Embeddings by the CLIP-L token ids of their name. Both encoders use these ids."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.by_name: dict[str, TextualInversion] = {}
        self.by_first_id: dict[int, list] = {}

    def add(self, embedding: TextualInversion):
        ids = self.tokenizer.tokenize([embedding.name])[0]
        entries = [x for x in self.by_first_id.get(ids[0], []) if x[1].name != embedding.name]
        entries.append((ids, embedding))
        self.by_first_id[ids[0]] = sorted(entries, key=lambda x: len(x[0]), reverse=True)
        self.by_name[embedding.name] = embedding

    def load_dir(self, folder: str | Path) -> list[str]:
        """Loads SDXL embeddings (safetensors). Returns the names of files that are not SDXL."""
        from safetensors.torch import load_file

        skipped = []
        for path in sorted(Path(folder).rglob("*.safetensors")):
            data = load_file(path)
            shapes = [data[k].shape[-1] if k in data else 0 for k in ("clip_l", "clip_g")]
            if shapes != [CLIP_L.width, CLIP_G.width]:
                skipped.append(path.name)
                continue
            vec = {k: data[k].float() for k in ("clip_l", "clip_g")}
            self.add(TextualInversion(path.stem, vec, path, file_sha256(path)[:12]))
        return skipped

    def remove(self, name: str):
        self.by_name.pop(name, None)
        for first_id, entries in self.by_first_id.items():
            self.by_first_id[first_id] = [x for x in entries if x[1].name != name]

    def find(self, tokens, position):
        for ids, embedding in self.by_first_id.get(tokens[position], []):
            if tokens[position:position + len(ids)] == ids:
                return embedding, len(ids)
        return None, None


# --- conditioning ---------------------------------------------------------------------------------

def encode_prompts(encoder, tokenizer, texts, settings: EngineSettings, find_embedding=no_embeddings):
    """All texts in one batch: emphasis normalizes over the batch. Returns (context, pooled, embeddings)."""
    device = next(encoder.parameters()).device
    lines = {text: tokenize_line(text, tokenizer, settings, find_embedding)[0] for text in texts}
    prompts = [lines[text] for text in texts]
    used = {fix.embedding.name: fix.embedding for chunks in prompts for chunk in chunks for fix in chunk.fixes}

    contexts, first_pooled = [], None
    for i in range(max(map(len, prompts))):
        batch = [chunks[i] if i < len(chunks) else empty_chunk(tokenizer) for chunks in prompts]
        tokens = torch.asarray([apply_padding(chunk.tokens, tokenizer) for chunk in batch]).to(device)
        z, pooled = encoder(tokens, settings, [chunk.fixes for chunk in batch])

        weighting = emphasis.get_current_option(settings.emphasis)()
        weighting.tokens = [chunk.tokens for chunk in batch]
        weighting.multipliers = torch.asarray([chunk.multipliers for chunk in batch]).to(device)
        weighting.z = z
        weighting.after_transformers()

        contexts.append(weighting.z)
        if i == 0:
            first_pooled = pooled
    return torch.hstack(contexts), first_pooled, used


def size_embedding(values, count, dtype, device):
    """Values go through the model dtype first: float16 rounds sizes above 2048, as in A1111."""
    values = torch.tensor(values, device=device, dtype=dtype).repeat(count, 1)
    return timestep_embedding(values.reshape(-1), 256).to(dtype).reshape(count, -1)


class Conditioner:
    """Has the method parser.get_learned_conditioning() needs from a model."""

    def __init__(self, clip_l: ClipL, clip_g: ClipG, tokenizer_l, tokenizer_g,
                 settings: EngineSettings, find_embedding=no_embeddings):
        self.encoders = [(clip_l, tokenizer_l), (clip_g, tokenizer_g)]
        self.settings = settings
        self.find_embedding = find_embedding
        self.used_embeddings: dict[str, TextualInversion] = {}
        self.has_emphasis = False

    @torch.no_grad()
    def get_learned_conditioning(self, batch) -> dict[str, torch.Tensor]:
        """batch: parser.SdConditioning. Returns crossattn (n, tokens, 2048) and vector (n, 2816)."""
        self.has_emphasis |= any("(" in text or "[" in text for text in batch)
        contexts = []
        for encoder, tokenizer in self.encoders:
            context, pooled, used = encode_prompts(encoder, tokenizer, batch, self.settings, self.find_embedding)
            contexts.append(context)
            self.used_embeddings.update(used)

        if getattr(batch, "is_negative_prompt", False) and all(text == "" for text in batch):
            contexts = [torch.zeros_like(x) for x in contexts]
            pooled = torch.zeros_like(pooled)

        size = (getattr(batch, "height", None) or 1024, getattr(batch, "width", None) or 1024)
        crop = (self.settings.sdxl_crop_top, self.settings.sdxl_crop_left)
        weight = next(self.encoders[1][0].parameters())
        sizes = [size_embedding(v, len(batch), weight.dtype, weight.device) for v in (size, crop, size)]
        return {"crossattn": torch.cat(contexts, dim=2), "vector": torch.cat([pooled, *sizes], dim=1)}
