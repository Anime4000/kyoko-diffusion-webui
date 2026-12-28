import random

import pytest
import torch

from kyoko.config import EngineSettings
from kyoko.prompt import chunks, emphasis, parser
from kyoko.prompt.tokenizers import ClipGTokenizer, ClipLTokenizer

PROMPTS = [
    "",
    "1girl, solo, long hair",
    "(masterpiece:1.2), [lowres], ((best quality)), 1girl",
    r"hatsune miku \(vocaloid\), (smile:0.8)",
    "red dress BREAK blue sky, (cloud:1.3) BREAK city",
    "a [cat:dog:0.5] in [snow|rain], [hat:5] [::3]",
    "unbalanced ((paren, [bracket",
    "cat :1.2 AND dog :0.6 AND bird",
    "tom &amp; jerry, café, 初音ミク, \U0001f3a8",
    ", ".join(f"tag number {i}" for i in range(60)),
    "word " * 80,
    ", ".join(["very long hair", "(blue eyes:1.1)"] * 30),
]


def random_prompts(count=300):
    rnd = random.Random(1111)
    pieces = ["1girl", "long hair", ",", ", ", "(", ")", "[", "]", ":", ":1.2)", ":0.5]", "|", " BREAK ", " AND ",
              "\\(", "\\)", "blue eyes", " ", "\n", "((", "))", "masterpiece"]
    return ["".join(rnd.choice(pieces) for _ in range(rnd.randint(1, 90))) for _ in range(count)]


ALL = PROMPTS + random_prompts()


def test_attention(ref):
    for prompt in ALL:
        assert parser.parse_prompt_attention(prompt) == ref.prompt_parser.parse_prompt_attention(prompt), prompt


@pytest.mark.parametrize("args", [(20, None, False), (20, 10, False), (30, None, True)])
def test_schedules(ref, args):
    mine, theirs = (m.get_learned_conditioning_prompt_schedules for m in (parser, ref.prompt_parser))
    for prompt in PROMPTS + random_prompts(60):
        assert mine([prompt], *args) == theirs([prompt], *args), prompt


def test_and(ref):
    for prompt in ALL:
        assert parser.get_multicond_prompt_list([prompt]) == ref.prompt_parser.get_multicond_prompt_list([prompt]), prompt


@pytest.fixture(scope="session", params=[ClipLTokenizer, ClipGTokenizer])
def tokenizer(request):
    return request.param()


def a1111_encoder(ref, tokenizer):
    model = ref.sd_hijack_clip.TextConditionalModel()
    model.tokenize = tokenizer.tokenize
    for name in ["comma_token", "id_start", "id_end", "id_pad"]:
        setattr(model, name, getattr(tokenizer, name))
    return model


@pytest.mark.parametrize("options", [{}, {"comma_padding_backtrack": 0}, {"emphasis": "None"}])
def test_chunks(ref, tokenizer, options):
    ref.reset(**options)
    model = a1111_encoder(ref, tokenizer)
    for prompt in ALL:
        mine, my_count = chunks.tokenize_line(prompt, tokenizer, EngineSettings(**options))
        theirs, their_count = model.tokenize_line(prompt)
        assert my_count == their_count
        assert [(c.tokens, c.multipliers) for c in mine] == [(c.tokens, c.multipliers) for c in theirs], prompt
        assert all(len(c.tokens) == 77 for c in mine)


def test_empty_chunk(ref, tokenizer):
    mine, theirs = chunks.empty_chunk(tokenizer), a1111_encoder(ref, tokenizer).empty_chunk()
    assert (mine.tokens, mine.multipliers) == (theirs.tokens, theirs.multipliers)


def test_embeddings(ref, tokenizer, monkeypatch):
    class Embedding:
        name, vectors = "emb", 9

    word = tokenizer.tokenize(["badhands"])[0]

    def find(tokens, position):
        return (Embedding, len(word)) if tokens[position:position + len(word)] == word else (None, None)

    monkeypatch.setattr(ref.hijack.embedding_db, "find_embedding_at_position", find)
    model = a1111_encoder(ref, tokenizer)
    for prompt in ["badhands", "(badhands:1.3), 1girl", "tag, " * 34 + "badhands, more", "a, " * 60 + "badhands"]:
        mine, _ = chunks.tokenize_line(prompt, tokenizer, EngineSettings(), find)
        theirs, _ = model.tokenize_line(prompt)
        assert [(c.tokens, c.multipliers, [tuple(f) for f in c.fixes]) for c in mine] == \
               [(c.tokens, c.multipliers, [tuple(f) for f in c.fixes]) for c in theirs]
        assert any(c.fixes for c in mine)


def test_padding(ref, tokenizer):
    """What process_tokens() passes to the encoder."""
    model = a1111_encoder(ref, tokenizer)
    seen = []
    model.encode_with_transformers = lambda tokens: seen.append(tokens) or torch.ones(*tokens.shape, 4)
    for prompt in PROMPTS:
        for chunk in chunks.tokenize_line(prompt, tokenizer, EngineSettings())[0]:
            model.process_tokens([chunk.tokens], [chunk.multipliers])
            assert chunks.apply_padding(chunk.tokens, tokenizer) == seen[-1][0].tolist()


def test_tokenizer_ids():
    """Known CLIP ids, and the text cleaning difference between the encoders."""
    clip_l, clip_g = ClipLTokenizer(), ClipGTokenizer()
    for tokenizer in (clip_l, clip_g):
        assert (tokenizer.id_start, tokenizer.id_end, tokenizer.comma_token) == (49406, 49407, 267)
        assert tokenizer.tokenize(["a photo of a cat"]) == [[320, 1125, 539, 320, 2368]]
    assert clip_l.tokenize(["tom &amp; jerry"]) == clip_g.tokenize(["tom &amp; jerry"])
    assert clip_l.tokenize(["<b> &amp; c"]) != clip_g.tokenize(["<b> &amp; c"])


@pytest.mark.parametrize("name", ["None", "Ignore", "Original", "No norm"])
def test_emphasis(ref, name):
    torch.manual_seed(0)
    z, weights = torch.randn(2, 77, 32), torch.rand(2, 77) + 0.5
    results = []
    for module in (emphasis, ref.sd_emphasis):
        e = module.get_current_option(name)()
        e.multipliers, e.z = weights, z.clone()
        e.after_transformers()
        results.append(e.z)
    assert torch.equal(*results)
