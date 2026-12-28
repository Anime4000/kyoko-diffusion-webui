"""Wildcards beside the original extension."""

import random
import types
from dataclasses import replace

import numpy as np
import pytest
from conftest import WILDCARDS
from test_pipeline import SMALL_CONFIG, pixels, small  # noqa: F401

from kyoko.config import EngineSettings, GenerationConfig, HiresConfig, Img2ImgConfig, UltimateConfig
from kyoko.engine.pipeline import GenerationError
from kyoko.prompt.wildcards import replace_wildcards

FILES = {"color": "red\nblue\ngreen\n", "hair/length": "long hair\n\n# comment\nshort hair", "cat": "black cat\r\nwhite cat\r\n", "one": "single",
         "nested": "__color__ dress\n__one__", "unicode": "blå\u2028øl\n猫", "style": "(best:1.2)\n[a:b:0.5]\n<lora:x:1>"}
PARTS = ["__color__", "__hair/length__", "__cat__", "cat", "__one__", "__nested__", "__unicode__", "__style__", "__missing__", "____", "__", "_", " ", ", ",
         "a girl", "__COLOR__", "__ color __", "___color___", "1girl", "\n", "(__color__:1.2)", "__color__and__one__", "", "blue_hair"]


@pytest.fixture
def folder(tmp_path):
    for name, text in FILES.items():
        path = tmp_path / "wildcards" / f"{name}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(text.encode("utf-8"))
    return tmp_path / "wildcards"


@pytest.fixture
def original(folder):
    """run(settings, all_seeds, **attributes of p) -> p"""
    if not WILDCARDS.exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    opts = types.SimpleNamespace()
    shared = types.SimpleNamespace(opts=opts, cmd_opts=types.SimpleNamespace(wildcards_dir=str(folder)))
    source = WILDCARDS.read_text(encoding="utf-8")
    line = "from modules import scripts, script_callbacks, shared"
    assert line in source
    scope = {"shared": shared, "scripts": types.SimpleNamespace(basedir=lambda: "", Script=object, AlwaysVisible=True),
             "script_callbacks": types.SimpleNamespace(on_ui_settings=lambda x: None)}
    exec(compile(source.replace(line, ""), str(WILDCARDS), "exec"), scope)

    def run(settings, all_seeds, **attributes):
        opts.__dict__.update(settings.__dict__)
        p = types.SimpleNamespace(all_seeds=all_seeds, extra_generation_params={}, **attributes)
        scope["WildcardsScript"]().process(p)
        return p

    return run


def random_prompt(r):
    return "".join(r.choice(PARTS) for _ in range(r.randrange(8)))


@pytest.mark.parametrize("same_seed", [False, True])
def test_same_lines(original, folder, same_seed):
    r, settings, changed = random.Random(1), EngineSettings(wildcards_same_seed=same_seed), 0
    for _ in range(1500):
        first = r.randrange(2 ** 32 - 10)
        seeds = [first + i for i in range(3)]
        prompts = [random_prompt(r)] * 3
        expected = original(settings, seeds, all_prompts=prompts).all_prompts
        assert replace_wildcards(prompts, seeds, folder, settings, []) == expected, prompts[0]
        changed += len(set(expected)) > 1
    assert (changed == 0) if same_seed else changed > 300


@pytest.mark.parametrize("write", [True, False])
@pytest.mark.parametrize("hires", [True, False])
def test_all_prompts_and_infotext(original, folder, small, hires, write):  # noqa: F811
    """The prompts of every image and the entries in the PNG text, also for Hires fix."""
    r, settings = random.Random(2), EngineSettings(wildcards_write_infotext=write)
    small.wildcards, seen = folder, set()
    try:
        for _ in range(400):
            prompt, negative, second, second_negative = (r.choice([random_prompt(r), "x __color__", ""]) for _ in range(4))
            c = GenerationConfig(prompt=prompt, negative_prompt=negative, hires=HiresConfig(prompt=second, negative_prompt=second_negative) if hires else None)
            seeds = [r.randrange(2 ** 32) for _ in range(3)]
            more = {"all_hr_prompts": [second or prompt] * 3, "all_hr_negative_prompts": [second_negative or negative] * 3} if hires else {}
            p = original(settings, seeds, all_prompts=[prompt] * 3, all_negative_prompts=[negative] * 3, **more)
            ours = small._replace_wildcards(c, settings, seeds, [])
            assert (ours.prompt, ours.negative_prompt) == (p.all_prompts, p.all_negative_prompts)
            if hires:
                assert (ours.hires_prompt, ours.hires_negative_prompt) == (p.all_hr_prompts, p.all_hr_negative_prompts)
            assert list(ours.infotext.items()) == list(p.extra_generation_params.items())
            seen |= set(ours.infotext)
    finally:
        small.wildcards = None
    assert len(seen) == (0 if not write else 4 if hires else 2)


def test_files(folder, tmp_path):
    settings, warnings = EngineSettings(), []
    (tmp_path / "secret.txt").write_text("password")
    for name in ("../secret", str(tmp_path / "secret"), "a?b", "x\0y", "n" * 400):
        assert replace_wildcards([f"a __{name}__"], [1], folder, settings, warnings) == [f"a {name}"]
    assert len(warnings) == 5
    warnings.clear()
    assert replace_wildcards(["a __color__, __color"], [1], None, settings, warnings) == ["a __color__, __color"]
    assert warnings == ["Wildcards are not replaced: there is no wildcards folder"]
    warnings.clear()
    replace_wildcards(["1girl", "long_hair__x", "a __color__"], [1, 2, 3], folder, settings, warnings)
    replace_wildcards(["1girl, long__"], [1], None, settings, warnings)
    assert warnings == []
    (folder / "empty.txt").write_text("")
    (folder / "ansi.txt").write_bytes("blå".encode("cp1252"))
    for name, message in (("empty", "is empty"), ("ansi", "not UTF-8")):
        with pytest.raises(ValueError, match=message):
            replace_wildcards([f"__{name}__"], [1], folder, settings, [])


def test_images(small, folder):  # noqa: F811
    """Images are those of a run with the chosen lines written in the prompt."""
    c = replace(SMALL_CONFIG, prompt="a __color__ house", negative_prompt="__one__ __hair/length__", n_iter=3)
    small.wildcards = folder
    try:
        result = small.generate(c)
        assert len(set(result.prompts)) > 1
        for i in range(3):
            single = small.generate(replace(c, prompt=result.prompts[i], negative_prompt=result.negative_prompts[i], seed=5 + i, n_iter=1))
            assert np.array_equal(pixels(result)[i], pixels(single)[0])
            assert result.infotexts[i].startswith(f"{result.prompts[i]}\nNegative prompt: {result.negative_prompts[i]}\n")
            assert "Wildcard prompt: a __color__ house, Wildcard negative prompt: __one__ __hair/length__" in result.infotexts[i]
            assert "Wildcard" not in single.infotexts[0]

        # different prompts in one batch
        batch = small.generate(replace(c, n_iter=1, batch_size=3))
        assert batch.prompts == result.prompts
        for a, b in zip(pixels(batch), pixels(result)):
            assert np.abs(a.astype(int) - b.astype(int)).max() <= 2

        hires = small.generate(replace(c, hires=HiresConfig(prompt="a __cat__ on a __color__ bed", steps=2, scale=1.5)))
        for text, prompt in zip(hires.infotexts, hires.prompts):
            assert text.startswith(prompt) and "Hires prompt: a " in text and "Wildcard hr prompt: a __cat__ on a __color__ bed" in text
            assert "__" not in text.split("Hires prompt: ")[1].split(",")[0]
        assert "Hires negative prompt" not in hires.infotexts[0]

        with pytest.raises(GenerationError, match="is empty"):
            (folder / "empty.txt").write_text("")
            small.generate(replace(c, prompt="__empty__"))
    finally:
        small.wildcards = None


def test_ultimate(small, folder):  # noqa: F811
    """Every tile gets the same lines."""
    from PIL import Image
    image = Image.fromarray(np.random.default_rng(0).integers(0, 255, (64, 64, 3), np.uint8))
    c = replace(SMALL_CONFIG, prompt="a __color__ house", negative_prompt="", img2img=Img2ImgConfig((image,), 0.5),
                ultimate=UltimateConfig(64, padding=0, upscaler="Lanczos", target_size_type=2, custom_scale=2))
    small.wildcards = folder
    try:
        result = small.generate(c)
        plain = small.generate(replace(c, prompt=result.prompts[0]))
    finally:
        small.wildcards = None
    assert "__" not in result.prompts[0] and result.infotexts[0].startswith(result.prompts[0])
    assert "Wildcard prompt: a __color__ house" in result.infotexts[0]
    assert np.array_equal(pixels(result)[0], pixels(plain)[0])


def test_different_loras_in_a_batch(small, folder):  # noqa: F811
    (folder / "pick.txt").write_text("\n".join(f"<lora:nope{i}:1>" for i in range(9)))
    small.wildcards = folder
    try:
        result = small.generate(replace(SMALL_CONFIG, prompt="a __pick__", batch_size=2, steps=1))
        assert any("different LoRAs" in x for x in result.warnings)
        result = small.generate(replace(SMALL_CONFIG, prompt="a __color__", batch_size=2, steps=1))
        assert result.warnings == []
    finally:
        small.wildcards = None
