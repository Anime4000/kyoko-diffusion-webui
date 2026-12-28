import sys
import types

import pytest
import torch
from torch import nn

from conftest import A1111, _load, randomize, shapes
from kyoko.config import EngineSettings
from kyoko.engine import text
from kyoko.prompt import parser
from kyoko.prompt.tokenizers import ClipGTokenizer, ClipLTokenizer

SMALL_L = text.TextConfig(width=48, heads=4, layers=12)  # 12 layers, so that hidden_states[11] is tested
SMALL_G = text.TextConfig(width=64, heads=4, layers=3)

LONG = ", ".join(["very long hair", "(blue eyes:1.1)"] * 30)
BATCHES = {
    "plain": ["1girl, solo, long hair"],
    "emphasis": ["(masterpiece:1.4), [lowres], ((best quality)), 1girl"],
    "long": [LONG],
    "schedule": ["a cat, (hat:1.3)", "a dog", LONG, "a dog"],
    "break": ["red dress BREAK (blue sky:0.7)"],
    "empty": [""],
    "embedding": ["1girl, (testemb:1.2), solo", LONG + ", testemb", "no embedding here"],
}


def reference_clip_l(sgm, c):
    from transformers import CLIPTextConfig, CLIPTextModel

    config = CLIPTextConfig(
        vocab_size=text.VOCAB_SIZE, hidden_size=c.width, intermediate_size=c.width * 4, projection_dim=768,
        num_hidden_layers=c.layers, num_attention_heads=c.heads, max_position_embeddings=77, hidden_act="quick_gelu")
    config._attn_implementation = "eager"  # A1111 pins transformers 4.30.2, which has no SDP
    embedder = sgm.encoders.FrozenCLIPEmbedder.__new__(sgm.encoders.FrozenCLIPEmbedder)
    sgm.encoders.AbstractEmbModel.__init__(embedder)
    embedder.transformer = CLIPTextModel(config)
    embedder.layer, embedder.layer_idx, embedder.return_pooled = "hidden", 11, False
    return embedder


def reference_clip_g(sgm, c):
    """The attributes sgm uses from the open_clip model, in the layout of open_clip 2.20 (batch second)."""
    from open_clip.transformer import LayerNorm, Transformer

    model = nn.Module()
    model.token_embedding = nn.Embedding(text.VOCAB_SIZE, c.width)
    model.positional_embedding = nn.Parameter(torch.zeros(77, c.width))
    model.transformer = Transformer(c.width, c.layers, c.heads, batch_first=False)
    model.ln_final = LayerNorm(c.width)
    model.text_projection = nn.Parameter(torch.zeros(c.width, c.width))
    model.attn_mask = torch.empty(77, 77).fill_(float("-inf")).triu_(1)
    embedder = sgm.encoders.FrozenOpenCLIPEmbedder2.__new__(sgm.encoders.FrozenOpenCLIPEmbedder2)
    sgm.encoders.AbstractEmbModel.__init__(embedder)
    embedder.model, embedder.layer, embedder.legacy, embedder.return_pooled = model, "penultimate", False, True
    return embedder


class Setup:
    """The same weights in both. `theirs` is what A1111 calls: sd_models_xl.get_learned_conditioning."""

    def __init__(self, ref, sgm):
        self.ref, self.sgm = ref, sgm
        embedders = [randomize(reference_clip_l(sgm, SMALL_L), 1), randomize(reference_clip_g(sgm, SMALL_G), 2)]
        self.mine = [text.ClipL(SMALL_L).eval(), text.ClipG(SMALL_G).eval()]
        for a, b in zip(self.mine, embedders):
            a.load_state_dict(b.state_dict())

        self.tokenizers = [ClipLTokenizer(), ClipGTokenizer()]
        embedders[0].tokenizer = self.tokenizers[0].tokenizer
        self.devices = sys.modules["modules.devices"]
        self.devices.cond_cast_unet = lambda x: x
        with_fixes = ref.function("modules/sd_hijack.py", "EmbeddingsWithFixes", torch=torch, devices=self.devices)
        open_clip = _load("modules.sd_hijack_open_clip", A1111 / "modules/sd_hijack_open_clip.py")

        l, g = embedders
        table = l.transformer.text_model.embeddings
        table.token_embedding = with_fixes(table.token_embedding, ref.hijack)
        g.model.token_embedding = with_fixes(g.model.token_embedding, ref.hijack, textual_inversion_key="clip_g")
        wrapped = [ref.sd_hijack_clip.FrozenCLIPEmbedderForSDXLWithCustomWords(l, ref.hijack),
                   open_clip.FrozenOpenCLIPEmbedder2WithCustomWords(g, ref.hijack)]
        for embedder in wrapped:
            embedder.input_key = "txt"
        self.sizes = []
        for key in ["original_size_as_tuple", "crop_coords_top_left", "target_size_as_tuple"]:
            embedder = sgm.encoders.ConcatTimestepEmbedderND(256)
            embedder.input_key, embedder.legacy_ucg_val, embedder.is_trainable = key, None, False
            self.sizes.append(embedder)
        conditioner = sgm.encoders.GeneralConditioner.__new__(sgm.encoders.GeneralConditioner)
        nn.Module.__init__(conditioner)
        conditioner.embedders = nn.ModuleList([*wrapped, *self.sizes])

        opts = ref.opts
        opts.sdxl_refiner_low_aesthetic_score, opts.sdxl_refiner_high_aesthetic_score = 2.5, 6.0
        self.function = ref.function(
            "modules/sd_models_xl.py", "get_learned_conditioning", torch=torch, devices=self.devices,
            shared=types.SimpleNamespace(opts=opts))
        self.model = types.SimpleNamespace(conditioner=conditioner)

    def run(self, prompts, options, embedding=None, **size):
        self.ref.reset(use_old_emphasis_implementation=False, **options)
        database = text.EmbeddingDatabase(self.tokenizers[0])
        if embedding:
            database.add(embedding)
        self.ref.hijack.embedding_db.find_embedding_at_position = database.find
        self.ref.hijack.fixes = None
        batch = parser.SdConditioning(prompts, **size)
        conditioner = text.Conditioner(*self.mine, *self.tokenizers, EngineSettings(**options), database.find)
        with torch.no_grad():
            return conditioner.get_learned_conditioning(batch), self.function(self.model, batch)


@pytest.fixture(scope="module")
def setup(_a1111, sgm):
    _a1111.reset()
    find = _a1111.hijack.embedding_db.find_embedding_at_position
    devices = sys.modules["modules.devices"]
    devices.dtype = torch.float32
    yield Setup(_a1111, sgm)
    _a1111.hijack.embedding_db.find_embedding_at_position = find


def embedding(device="cpu"):
    g = torch.Generator().manual_seed(3)
    return text.TextualInversion("testemb", {"clip_l": torch.randn(5, SMALL_L.width, generator=g).to(device),
                                             "clip_g": torch.randn(5, SMALL_G.width, generator=g).to(device)})


def check(mine, theirs):
    assert mine.keys() == theirs.keys() == {"crossattn", "vector"}
    for key in mine:
        assert mine[key].dtype == theirs[key].dtype, key
        assert torch.equal(mine[key], theirs[key]), key


@pytest.mark.parametrize("name", BATCHES)
@pytest.mark.parametrize("options", [
    {}, {"emphasis": "No norm"}, {"emphasis": "Ignore"}, {"emphasis": "None"},
    {"CLIP_stop_at_last_layers": 2}, {"CLIP_stop_at_last_layers": 2, "sdxl_clip_l_skip": True},
    {"CLIP_stop_at_last_layers": 1, "sdxl_clip_l_skip": True}, {"sdxl_crop_top": 64, "sdxl_crop_left": 128},
])
def test_conditioning(ref, setup, name, options):
    mine, theirs = setup.run(BATCHES[name], options, embedding(), width=832, height=1216)
    assert mine["crossattn"].shape[0] == len(BATCHES[name])
    check(mine, theirs)


def test_embedding_changes_result(ref, setup):
    with_it, _ = setup.run(BATCHES["embedding"], {}, embedding())
    without, _ = setup.run(BATCHES["embedding"], {})
    assert not torch.equal(with_it["crossattn"][0], without["crossattn"][0])


def test_empty_negative(ref, setup):
    mine, theirs = setup.run([""], {}, is_negative_prompt=True, width=832, height=1216)
    check(mine, theirs)
    assert not mine["crossattn"].any() and not mine["vector"][:, :SMALL_G.width].any()
    assert mine["vector"][:, SMALL_G.width:].any()

    mine, theirs = setup.run(["lowres"], {}, is_negative_prompt=True)
    check(mine, theirs)
    assert mine["crossattn"].any()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("name", BATCHES)
def test_conditioning_gpu(ref, setup, monkeypatch, name):
    """float16 under autocast, as A1111 runs it. 2051 is not a float16 value and gets rounded."""
    original = setup.sgm.openaimodel.timestep_embedding
    monkeypatch.setattr(setup.sgm.openaimodel, "timestep_embedding", lambda *args, **kw: original(*args, **kw).to(torch.float16))
    for target, attribute in ((setup.devices, "device"), (setup.devices, "dtype")):
        monkeypatch.setattr(target, attribute, torch.device("cuda") if attribute == "device" else torch.float16)
    conditioner = setup.model.conditioner
    modules = [*setup.mine, conditioner]
    g = conditioner.embedders[1].wrapped.model
    for module in modules:
        module.half().cuda()
    g.attn_mask = g.attn_mask.cuda()
    try:
        with torch.autocast("cuda"):
            check(*setup.run(BATCHES[name], {}, embedding("cuda"), width=2051, height=1216))
    finally:
        for module in modules:
            module.float().cpu()
        g.attn_mask = g.attn_mask.cpu()


def test_full_config(sgm):
    with torch.device("meta"):
        assert shapes(text.ClipL()) == shapes(reference_clip_l(sgm, text.CLIP_L))
        assert shapes(text.ClipG()) == shapes(reference_clip_g(sgm, text.CLIP_G))


def test_database(ref, tmp_path):
    """Lookup against A1111's EmbeddingDatabase, and loading from disk."""
    from safetensors.torch import save_file

    tokenizer = ClipLTokenizer()
    mine = text.EmbeddingDatabase(tokenizer)
    names = ["bad hands", "bad", "bad hands v2", "zz_style"]
    for name in names:
        save_file({"clip_l": torch.ones(2, 768), "clip_g": torch.ones(2, 1280)}, tmp_path / f"{name}.safetensors")
    save_file({"emb_params": torch.ones(2, 768)}, tmp_path / "sd15.safetensors")
    assert mine.load_dir(tmp_path) == ["sd15.safetensors"]
    assert sorted(mine.by_name) == sorted(names)

    database = ref.function("modules/textual_inversion/textual_inversion.py", "EmbeddingDatabase",
                            cache=types.SimpleNamespace(cache=lambda name: {}))()
    model = types.SimpleNamespace(cond_stage_model=tokenizer)
    for name in names:
        database.register_embedding(types.SimpleNamespace(name=name), model)
    for prompt in ["bad hands v2, bad hands, bad, zz_style", "very bad hands v3", "nothing"]:
        tokens = tokenizer.tokenize([prompt])[0]
        for i in range(len(tokens)):
            (a, n), (b, m) = mine.find(tokens, i), database.find_embedding_at_position(tokens, i)
            assert (getattr(a, "name", None), n) == (getattr(b, "name", None), m)
