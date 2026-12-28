"""The arguments of the two built-in extensions, compared with their sources, and the API and page that send them."""

import ast
import json
import re
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from conftest import REFS
from kyoko.config import EngineSettings, GenerationConfig, Img2ImgConfig, ThresholdConfig, UltimateConfig
from kyoko.engine import dynthres
from kyoko.engine.infotext import parse_infotext
from kyoko.server import scripts, web
from kyoko.server.scripts import ScriptError, read_threshold, read_ultimate
from test_pipeline import small  # noqa: F401
from test_server import as_text, open_image, server  # noqa: F401
from test_web import paste_service

FILES = {"dt": "sd-dynamic-thresholding/scripts/dynamic_thresholding.py", "us": "ultimate-upscale-for-automatic1111/scripts/ultimate-upscale.py"}
RENAMED = {"upscaler_index": "upscaler"}
ARGS = {"dt": scripts.THRESHOLD_ARGS, "us": scripts.ULTIMATE_ARGS}
SHOWN_DIFFERENTLY = {"tile_width"}  # the page starts with 1024, the size of SDXL


@pytest.fixture(scope="module", params=FILES)
def original(request):
    path = REFS / FILES[request.param]
    if not path.exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    return request.param, path.read_text(encoding="utf-8")


def gradio_fields(source):
    """{variable: {keyword: value}} of the gradio fields. "value" is None where it is not written as a constant."""
    found = {}
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Call) and getattr(getattr(node.value.func, "value", None), "id", "") == "gr":
            keywords = {k.arg: k.value.value if isinstance(k.value, ast.Constant) else None for k in node.value.keywords}
            if node.value.args and isinstance(node.value.args[0], ast.List):
                keywords["choices"] = ast.literal_eval(node.value.args[0])
            found[node.targets[0].id] = keywords
    return found


def test_arguments(original):
    kind, source = original
    returned = re.search(r"\n        return \[((?:info|enabled),[^\]]+)\]", source)[1]
    assert tuple(RENAMED.get(x, x) for x in re.findall(r"\w+", returned)) == ARGS[kind]
    title = re.search(r'def title\(self\):\s+return "([^"]+)"', source)[1]
    assert title == {"dt": scripts.THRESHOLD, "us": scripts.ULTIMATE}[kind]


def test_defaults_and_page(original):
    """The defaults of the config, and the fields of the page: same range, default and choices."""
    kind, source = original
    config = {"dt": ThresholdConfig(), "us": UltimateConfig()}[kind]
    page = (web.FOLDER / "index.html").read_text(encoding="utf-8")
    script = (web.FOLDER / "app.js").read_text(encoding="utf-8")
    order = re.findall(r'"\w+?_(\w+)"', re.search(r"const %s = \[([^\]]+)\]" % {"dt": "THRESHOLD", "us": "ULTIMATE"}[kind], script)[1])
    assert order == [x for x in ARGS[kind] if x != "info"]
    found = {RENAMED.get(name, name): field for name, field in gradio_fields(source).items()}
    for name in order:
        field = found[name]
        if hasattr(config, name) and field.get("value") is not None:
            assert getattr(config, name) == field["value"], name
        if "minimum" in field:
            low, high, step, value = map(float, re.search(rf'data-id="{kind}_{name}".*?data-min="(.+?)" data-max="(.+?)" data-step="(.+?)" data-value="(.+?)"', page).groups())
            assert (low, high, step) == (field["minimum"], field["maximum"], field["step"]), name
            assert value == (1024 if name in SHOWN_DIFFERENTLY else field.get("value", low)), name  # gradio: without a value, the minimum
        elif isinstance(field.get("value"), bool):
            assert bool(re.search(rf'id="{kind}_{name}" checked', page)) == field["value"], name
    options = lambda name: re.findall(r"<option[^>]*>([^<]+)<", re.search(rf'id="{kind}_{name}">(.*?)</select>', page)[1])  # noqa: E731
    if kind == "dt":
        assert options("mimic_mode") == options("cfg_mode") == list(dynthres.MODES)
        assert options("scaling_startpoint") == found["scaling_startpoint"]["choices"]
        assert options("variability_measure") == found["variability_measure"]["choices"]
    else:
        lists = {name: ast.literal_eval(re.search(rf"{name} = (\[[^\]]+\])", source)[1]) for name in ("target_size_types", "seams_fix_types", "redrow_modes")}
        assert options("seams_fix_type") == lists["seams_fix_types"] and options("redraw_mode") == lists["redrow_modes"]
        assert options("target_size_type") == [lists["target_size_types"][0].replace("img2img2", "img2img"), *lists["target_size_types"][1:]]


def test_infotext_names(original):
    kind, source = original
    if kind == "us":
        assert "infotext_fields" not in source
        return
    block = source[source.index("self.infotext_fields = ("):source.index("        return [enabled")]
    names = {a: b or c for a, b, c in re.findall(r'\((\w+), (?:"([^"]+)"|lambda d: \S+\(value=(?:d\.get\()?"([^"]+)")', block)}
    assert names.pop("enabled") == "Dynamic thresholding enabled" and names == scripts.THRESHOLD_FROM_INFOTEXT


def test_read_threshold():
    name = scripts.THRESHOLD
    assert read_threshold({}, {}) is read_threshold({name: {"args": [False, 5]}}, {}) is read_threshold({name: {}}, {}) is None
    assert read_threshold({name.upper(): {"args": [True, 5, None, "Linear Up"]}}, {}) == ThresholdConfig(5, mimic_mode="Linear Up")
    assert str(read_threshold({name: {"args": [True, 5]}}, {}).mimic_scale) == "5"
    for bad in ([True, "5"], [True, 5, 100, 3], [True, True]):
        with pytest.raises(ScriptError):
            read_threshold({name: {"args": bad}}, {})
    for config in (ThresholdConfig(5.5, 97.5, "Power Up", 2.0, "Sawtooth", 1.0, 3.0, False, "ZERO", "STD", 0.5), ThresholdConfig()):
        text = "a\nSteps: 20, Sampler: Euler, " + ", ".join(f"{k}: {v}" for k, v in dynthres.threshold_params(config).items())
        values = parse_infotext(text)
        assert read_threshold({}, values) == config
        assert read_threshold({name: {"args": [True, 3.0]}}, values) == replace(config, mimic_scale=3.0)  # the request wins
        assert read_threshold({name: {"args": [False]}}, values) is None
        fields = web.paste(text, paste_service())["fields"]
        assert fields["dt_enabled"] is True and fields["dt_mimic_scale"] == config.mimic_scale
    assert web.paste("a\nSteps: 20, Sampler: Euler, Seed: 1", paste_service())["fields"]["dt_enabled"] is False
    assert any("enlarged" in x for x in web.paste("a\nSteps: 20, Seed: 1, Ultimate SD upscale upscaler: None", paste_service())["warnings"])


ULTIMATE = [None, 64, 0, 2, 0, 64, 0.35, 16, 1, False, 0, False, 4, 2, 0, 2048, 2048, 2]


def test_read_ultimate():
    config = UltimateConfig(64, 0, 2, 0, upscaler="Lanczos", seams_fix_type=2)
    assert read_ultimate(ULTIMATE, ["None", "Lanczos"]) == (config, False, False)
    named = [*ULTIMATE[:8], "Lanczos", True, *ULTIMATE[10:]]
    assert read_ultimate(named, []) == (config, True, False)
    for bad in (None, ULTIMATE[1:], [*ULTIMATE[:8], 7, *ULTIMATE[9:]], [*ULTIMATE[:8], -1, *ULTIMATE[9:]], [None, "64", *ULTIMATE[2:]]):
        with pytest.raises(ScriptError):
            read_ultimate(bad, ["None", "Lanczos"])


def test_requests(server, small):  # noqa: F811
    request = {"prompt": "a", "seed": 5, "steps": 2, "width": 128, "height": 64, "sampler_name": "Euler a", "scheduler": "Automatic", "cfg_scale": 12,
               "denoising_strength": 0.5, "alwayson_scripts": {scripts.THRESHOLD: {"args": [True, 6.0]}}}
    config = GenerationConfig(prompt="a", seed=5, steps=2, width=128, height=64, sampler_name="Euler a", cfg_scale=12, dynamic_thresholding=ThresholdConfig(6.0))
    mine = small.generate(config)
    status, answer = server.call("txt2img", request)
    assert status == 200, answer
    assert np.array_equal(open_image(answer["images"][0]), mine.images[0]) and open_image(answer["images"][0]).info["parameters"] == mine.infotexts[0]
    assert "Mimic scale: 6.0" in mine.infotexts[0]
    assert not np.array_equal(mine.images[0], small.generate(replace(config, dynamic_thresholding=None)).images[0])

    start = Image.effect_noise((80, 100), 60).convert("RGB")
    request.update(init_images=[as_text(start)] * 2, batch_size=2, n_iter=3, script_name="ultimate SD Upscale", script_args=ULTIMATE)
    mine = small.generate(replace(config, img2img=Img2ImgConfig((start,), 0.5), ultimate=UltimateConfig(64, 0, 2, 0, upscaler="Lanczos", seams_fix_type=2)))
    folder = server.folder / "out/img2img-images"
    before = len(list(folder.rglob("*.png")))
    status, answer = server.call("img2img", {**request, "save_images": True})
    assert status == 200, answer
    assert len(answer["images"]) == len(mine.images) == 2 == len(mine.seeds)
    for text, image, infotext in zip(answer["images"], mine.images, mine.infotexts):
        assert np.array_equal(open_image(text), image) and open_image(text).info["parameters"] == infotext
    info = json.loads(answer["info"])
    assert (info["width"], info["height"], info["batch_size"], info["all_seeds"], len(info["all_prompts"])) == (128, 64, 1, [5, 5], 2)
    assert len(list(folder.rglob("*.png"))) == before  # neither image was to be saved
    for wanted in ([True, False], [False, True], [True, True]):
        args = [*ULTIMATE[:9], wanted[0], 0, wanted[1], *ULTIMATE[12:]]
        assert server.call("img2img", {**request, "script_args": args})[0] == 200
        before += sum(wanted)
        assert len(list(folder.rglob("*.png"))) == before

    for address, change, text in (("txt2img", {}, "not found"), ("img2img", {"script_args": [1]}, "expected 18"),
                                  ("img2img", {"alwayson_scripts": {scripts.ULTIMATE: {}}}, "selectable script"),
                                  ("img2img", {"alwayson_scripts": {scripts.THRESHOLD: {"args": [True, "x"]}}}, "mimic_scale")):
        status, answer = server.call(address, {**request, **change})
        assert status == 422 and text in json.dumps(answer)
    assert server.call("scripts")[1]["img2img"] == [scripts.ULTIMATE.lower(), scripts.THRESHOLD.lower()]
