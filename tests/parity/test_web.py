"""The web page: LoRA cards, token counter, and the JavaScript ports beside A1111's scripts in a browser without a window."""

import ast
import enum
import functools
import html
import json
import math
import os
import re
import shutil
import subprocess
import types
import urllib.error
import urllib.request
from functools import reduce
from pathlib import Path

import pytest
import torch
from PIL import Image

from conftest import A1111
from kyoko.config import EngineSettings
from kyoko.engine import schedule
from kyoko.engine.lora import LoraFile, LoraLibrary, parse_prompts
from kyoko.prompt import chunks
from kyoko.prompt.tokenizers import ClipLTokenizer
from kyoko.server import web
from kyoko.server.options import Options
from test_pipeline import reader, small  # noqa: F401
from test_server import TEXTS, server  # noqa: F401

STATIC = web.FOLDER

# --- JavaScript -----------------------------------------------------------------------------------


def find_browser():
    folders = [os.environ.get(name) for name in ("ProgramFiles(x86)", "ProgramFiles", "LOCALAPPDATA")]
    places = [Path(f) / p for f in folders if f for p in ("Microsoft/Edge/Application/msedge.exe", "Google/Chrome/Application/chrome.exe")]
    found = [str(p) for p in places if p.exists()] + [shutil.which(n) for n in ("chromium", "google-chrome", "chrome") if shutil.which(n)]
    return found[0] if found else None


EDITS = [  # | marks the cursor or both ends of the selection
    "a cat|, dog", "a big c|at", "|cat", "cat|", "", "a, | b", "|a cat|, dog", "|a cat |, dog", "(cat|:1.2), dog", "(c|at:1.1)", "(c|at:0.9)",
    "(c|at)", "((c|at))", "(((|cat|)))", "[c|at]", "[[c|at]]", "x <lora:na|me:0.5> y", "<lora:name:0|.95>", "<lora:a:0.5:0.7|>", "(a, (b|:1.3), c:1.1)",
    "(a|, (b:1.3), c)", "(cat|:x)", "cat\nd|og\nbird", "a (b:1.1) c|at", "(cat|:-0.1)", "(cat:1.0|)", "a|\\(b\\)", "灯|台, sea", "[a:b|:0.5]", "(|a|:1.25)",
]
CARDS = [
    ("a cat", "<lora:x:1>"), ("", "<lora:x:1>"), ("a <lora:x:1>", "<lora:x:1>"), ("a <lora:x:0.55>, b", "<lora:x:1>"),
    ("a <lora:x:1> trigger, words b", "<lora:x:1> trigger, words"), ("a <lora:x:0.3> trigger", "<lora:x:1> trigger, words"),
    ("<lora:y:1> <lora:x:1> b", "<lora:x:1>"), ("<lora:x:1> b <lora:x:0.5>", "<lora:x:1>"), ("a <lora:x y.z:1>", "<lora:x y.z:0.8>"),
    ("a <lora:x:0.5:0.7>", "<lora:x:1>"), ("a <lora:xx:1>", "<lora:x:1>"),
]
NEGATIVE_CARDS = [("bad", "(ugly:1)"), ("bad (ugly:1)", "(ugly:1)"), ("bad (ugly:1), x", "(ugly:1)"), ("(a:1.2)", "(ugly:1)")]


def run_page(folder, body):
    """Opens a page that calls finish(result) and returns the result."""
    browser = find_browser()
    if browser is None:
        pytest.skip("Edge or Chrome not found")
    (folder / "page.html").write_text(f"""<!DOCTYPE html><meta charset="utf-8"><pre></pre><script>
const say = text => {{ document.querySelector("pre").textContent += text; }};
const finish = result => say("RESULT" + JSON.stringify(result) + "END");
addEventListener("error", event => say(event.message + " " + event.filename + ":" + event.lineno));
addEventListener("unhandledrejection", event => say(event.reason.stack));
</script>{body}""", encoding="utf-8")
    command = [browser, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={folder / 'profile'}", "--dump-dom",
               (folder / "page.html").as_uri()]
    page = subprocess.run(command, capture_output=True, timeout=90).stdout.decode("utf-8")
    found = re.search(r"<pre>RESULT(.*)END</pre>", page, re.S)
    assert found, "The scripts did not finish: " + page[page.find("<pre>"):][:2000]
    return json.loads(html.unescape(found[1]))


@pytest.fixture(scope="module")
def script_results(_a1111, tmp_path_factory):
    edit, cards = ((A1111 / "javascript" / name).read_text(encoding="utf-8") for name in ("edit-attention.js", "extraNetworks.js"))
    edit = edit[:edit.index("addEventListener(")]
    cards = cards[cards.index("var re_extranet ="):cards.index("function cardClicked(")]
    mine = (STATIC / "prompt.js").read_text(encoding="utf-8").replace("export function", "function")
    data = json.dumps({"edits": EDITS, "cards": CARDS, "negative": NEGATIVE_CARDS})
    return run_page(tmp_path_factory.mktemp("browser"), f"""<div class="prompt"><textarea></textarea></div><script>
const theirs = (() => {{
    const opts = {{extra_networks_add_text_separator: " ", keyedit_precision_attention: 0.1, keyedit_precision_extra: 0.05,
        keyedit_delimiters: ".,\\\\/!?%^*;:{{}}=`~() ", keyedit_delimiters_whitespace: ["Tab", "Carriage Return", "Line Feed"]}};
    const updateInput = () => {{}};
    {edit}
    {cards}
    return {{keyupEditAttention, updatePromptArea}};
}})();
const mine = (() => {{ {mine}
    return {{editAttention, toggleNetwork, hasNetwork}}; }})();
const area = document.querySelector("textarea"), data = {data}, out = [];
for (const marked of data.edits) for (const isPlus of [true, false]) for (const times of [1, 3]) {{
    const text = marked.replaceAll("|", ""), start = Math.max(marked.indexOf("|"), 0);
    const end = marked.split("|").length > 2 ? marked.lastIndexOf("|") - 1 : start;
    area.value = text;
    area.setSelectionRange(start, end);
    let result = {{text, start, end}};
    for (let i = 0; i < times; i++) {{
        theirs.keyupEditAttention({{composedPath: () => [area], ctrlKey: true, key: isPlus ? "ArrowUp" : "ArrowDown", preventDefault() {{}}}});
        result = mine.editAttention(result.text, result.start, result.end, isPlus);
    }}
    out.push([marked, [area.value, area.selectionStart, area.selectionEnd], [result.text, result.start, result.end]]);
}}
for (const [list, negative] of [[data.cards, false], [data.negative, true]]) for (const [prompt, card] of list) {{
    area.value = prompt;
    theirs.updatePromptArea(card, area, negative);
    out.push([prompt + " + " + card, area.value, mine.toggleNetwork(prompt, card, negative)]);
}}
finish(out);
</script>""")


def test_scripts(script_results):
    assert len(script_results) == len(EDITS) * 4 + len(CARDS) + len(NEGATIVE_CARDS)
    for name, theirs, mine in script_results:
        assert mine == theirs, name
    assert ["a big c|at", ["a big (cat:1.1)", 7, 10]] == [script_results[4][0], script_results[4][2]]


def test_page_uses_only_its_own_files():
    """Nothing is loaded from the internet, and every id the scripts ask for exists."""
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    scripts = "".join(p.read_text(encoding="utf-8") for p in STATIC.glob("*.js"))
    for text in (page, (STATIC / "style.css").read_text(encoding="utf-8"), re.sub(r"/\*.*?\*/", "", scripts, flags=re.S)):
        assert not re.search(r"https?://|@import|url\(", text)
    ids = set(re.findall(r'(?:data-)?id="(\w+)"', page))
    assert set(re.findall(r'\$\("(\w+)"\)', scripts)) <= ids
    assert set(re.findall(r'(?:for|aria-controls|aria-labelledby)="(\w+)"', page)) <= ids


# --- cards ----------------------------------------------------------------------------------------

@pytest.mark.parametrize("metadata", [
    {}, {"a": "b"}, {"ss_base_model_version": "sdxl_base_v1-0"}, {"ss_base_model_version": "sd_v1"}, {"ss_v2": "True"}, {"ss_v2": "False"},
    {"ss_base_model_version": "anima"}, {"ss_base_model_version": "sdxl_", "ss_v2": "True"},
], ids=str)
def test_lora_version(ref, metadata):
    file = "extensions-builtin/Lora/network.py"
    version = ref.function(file, "SdVersion", enum=enum)
    theirs = ref.function(file, "NetworkOnDisk", SdVersion=version).detect_version(types.SimpleNamespace(metadata=metadata))
    assert web.lora_version(LoraFile("a", Path("a"), metadata)) == theirs.name


def make_loras(folder):
    from safetensors.torch import save_file
    (folder / "sub").mkdir(parents=True)
    sdxl = {"ss_base_model_version": "sdxl_base_v1-0"}
    for name, metadata in {"plain": sdxl, "sub/full": {**sdxl, "ss_output_name": "Other name"}, "old": {"ss_base_model_version": "sd_v1"}, "bare": {}}.items():
        save_file({"x": torch.zeros(1)}, folder / f"{name}.safetensors", metadata)
    Image.new("RGB", (4, 4), "red").save(folder / "sub/full.preview.png")
    (folder / "sub/full.json").write_text(json.dumps({"activation text": "word", "preferred weight": 0.6, "negative text": "ugly",
                                                      "description": "<b>text</b>"}), encoding="utf-8")
    (folder / "plain.txt").write_text("from txt", encoding="utf-8")
    (folder / "bare.json").write_text("{broken", encoding="utf-8")
    return LoraLibrary(folder)


def test_cards(tmp_path):
    library = make_loras(tmp_path / "loras")
    cards = {name: web.lora_card(library, file) for name, file in library.files.items()}
    full = cards["full"]
    assert (full["prompt"], full["negative_prompt"], full["folder"]) == ("<lora:Other name:0.6> word", "(ugly:1)", "sub")
    assert full["description"] == "<b>text</b>" and full["preview"]
    assert (cards["plain"]["prompt"], cards["plain"]["description"], cards["plain"]["preview"]) == ("<lora:plain:1>", "from txt", None)
    assert [cards[x]["version"] for x in ("plain", "old", "bare")] == ["SDXL", "SD1", "Unknown"]
    assert library.find("Other name") is library.files["full"]


# --- token counter --------------------------------------------------------------------------------

@pytest.mark.parametrize("positive", [True, False])
@pytest.mark.parametrize("text", [
    "", "a cat", "a [cat:big brown dog:0.5] AND (house:1.2)", "a <lora:x:0.5> cat", ", ".join(["word"] * 60), "a BREAK b", "[a", "(a:1.2", "a AND",
    "<lora", "[x|yellow submarine]", "\\(a\\)",
])
def test_token_count(ref, text, positive):
    tokenizer, settings = ClipLTokenizer(), EngineSettings()
    clip = ref.function("modules/sd_hijack_clip.py", "TextConditionalModel", torch=torch, math=math)
    hijack = types.SimpleNamespace(get_prompt_lengths=lambda t: (
        lambda n: (n, clip.get_target_prompt_token_count(types.SimpleNamespace(chunk_length=75), n)))(chunks.tokenize_line(t, tokenizer, settings)[1]))
    callbacks = types.SimpleNamespace(BeforeTokenCounterParams=lambda p, s, y, is_positive: types.SimpleNamespace(
        prompt=p, steps=s, styles=y, is_positive=is_positive), before_token_counter_callback=lambda p: None)
    networks = types.SimpleNamespace(parse_prompt=lambda t: (parse_prompts([t])[0][0], None))
    ref.reset(include_styles_into_token_counters=False)
    count = ref.function("modules/ui.py", "update_token_counter", script_callbacks=callbacks, shared=types.SimpleNamespace(opts=ref.opts),
                         extra_networks=networks, prompt_parser=ref.prompt_parser, reduce=reduce, model_hijack=hijack)
    theirs = re.search(r">(\d+)/(\d+)<", count(text, 20, [], is_positive=positive))
    assert web.count_tokens(text, 20, tokenizer, settings, chunks.no_embeddings, positive) == (int(theirs[1]), int(theirs[2]))


# --- through HTTP ---------------------------------------------------------------------------------

def test_addresses(server, tmp_path):  # noqa: F811
    root = server.address
    with urllib.request.urlopen(root + "/") as page:
        assert b"<title>Kyoko Diffusion</title>" in page.read() and page.headers["Cache-Control"] == "no-cache"
    for name, kind in {"app.js": "javascript", "prompt.js": "javascript", "settings.js": "javascript", "suggest.js": "javascript", "picker.js": "javascript", "tags/danbooru.csv": "", "style.css": "text/css"}.items():
        with urllib.request.urlopen(f"{root}/{name}") as file:
            assert kind in file.headers["Content-Type"], name

    before, server.service.loras = server.service.loras, make_loras(tmp_path / "loras")
    try:
        answer = server.call("/kyoko/loras")[1]
        assert {x["name"] for x in answer["cards"]} == {"plain", "full", "bare"} | {"old"}
        assert {x["name"]: (x["kind"], x["usable"]) for x in answer["cards"]} == {"plain": ("SDXL", True), "full": ("SDXL", True), "bare": ("Unknown", True), "old": ("SD1.5", False)}
        with urllib.request.urlopen(f"{root}/kyoko/loras/preview?name=full") as picture:
            assert picture.headers["Content-Type"] == "image/png"
        for name in ("plain", "nope", "../sub/full", "C:/x"):
            assert server.call(f"/kyoko/loras/preview?name={name}")[0] == 404
    finally:
        server.service.loras = before
    assert server.call("/kyoko/token-count", {"prompt": "a cat", "negative_prompt": ""}) == (200, {"prompt": [2, 75], "negative_prompt": [0, 75]})
    for path in ("/../app.py", "/%2e%2e/app.py", "/..%5capp.py", "/nope"):
        assert server.call(path)[0] == 404


def test_settings_page_options():
    """Every option on the page exists, and its default is accepted."""
    from kyoko.server.options import DEFAULTS
    source = (STATIC / "settings.js").read_text(encoding="utf-8")
    names = re.findall(r'^        \["([\w.]+)", "', source, re.M)
    assert len(names) > 20 and set(names) <= set(DEFAULTS)


# --- settings from an image -----------------------------------------------------------------------

INPAINT = {"mask_blur": "Mask blur", "inpainting_mask_invert": "Mask mode", "inpainting_fill": "Masked content", "inpaint_full_res": "Inpaint area",
           "inpaint_full_res_padding": "Masked area padding"}


def paste_service(**changes):
    chosen = Options()
    chosen.update(changes)
    return types.SimpleNamespace(options=chosen, checkpoints=types.SimpleNamespace(find=lambda name: types.SimpleNamespace(hash="0123456789")))


@pytest.mark.parametrize("text", [t for t in TEXTS if "Seed" in t] + [
    "a\nSteps: 20, Sampler: Euler, Schedule type: Karras, Seed: 1, Size: 64x64, Denoising strength: 0.4, Hires sampler: DPM++ 2M, "
    "Hires schedule type: Exponential, Hires prompt: b, Hires upscale: 1.5, Hires steps: 3, Hires upscaler: Lanczos",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Size: 64x64, Denoising strength: 0.4, Mask mode: Inpaint not masked, Mask blur: 7, Inpaint area: Only masked, "
    "Masked area padding: 48, Masked content: latent noise",
    "a\nSteps: 20, Sampler: Euler, Seed: 1, Denoising strength: 0.4, Hires resize: 100x0, Hires sampler: DPM++ 2M Karras",
    "a\nSteps: 20, Sampler: Euler a, Seed: 1, Variation seed: 5, Variation seed strength: 0.3, Seed resize from: 512x768",
], ids=str)
def test_paste(ref, reader, text):  # noqa: F811
    """The same field gets the same value as in A1111's txt2img page."""
    values, labels = reader.parse(text), {}
    for file in ("modules/ui.py", "modules/processing_scripts/seed.py", "modules/processing_scripts/sampler.py"):
        source = (A1111 / file).read_text(encoding="utf-8")
        for name, label in re.findall(r'PasteField\((?:toprow\.|self\.)?(\w+), "([^"]+)"', source[:source.find("img2img_paste_fields")]):
            labels.setdefault(name, label)
    found = web.paste(text, paste_service())
    shown = {name for name in web.PAGE_FIELDS if name not in ("sampler_name", "scheduler", "enable_hr", "hr_sampler_name", "hr_scheduler",
                                                               *INPAINT)}
    assert shown <= set(labels)
    for name in shown:
        value = values.get(labels[name])
        assert (found["fields"].get(name) is None) == (value is None), name
        if value is not None:
            assert found["fields"][name] == (value if isinstance(found["fields"][name], str) else float(value)), name
    assert (found["fields"]["sampler_name"], found["fields"]["scheduler"]) == schedule.resolve_sampler(values.get("Sampler"), values.get("Schedule type"))
    mine = [types.SimpleNamespace(name=s.label, options=s.options) for s in schedule.SAMPLERS]
    find = ref.function("modules/sd_samplers.py", "get_sampler_and_scheduler", functools=functools, samplers=mine, sd_schedulers=types.SimpleNamespace(
        schedulers=schedule.SCHEDULERS, schedulers_map=schedule.SCHEDULERS_MAP), all_samplers_map={s.name: s for s in mine})
    second = ref.function("modules/sd_samplers.py", "get_hr_sampler_and_scheduler", get_sampler_and_scheduler=find)
    if values["Sampler"] in schedule.SAMPLERS_MAP:
        assert (found["fields"]["hr_sampler_name"], found["fields"]["hr_scheduler"]) == second(values)
    assert found["fields"]["enable_hr"] == ("Denoising strength" in values and any(x in values for x in ("Hires upscale", "Hires upscaler", "Hires resize-1")))
    source = (A1111 / "modules/ui.py").read_text(encoding="utf-8")
    source = source[source.index("def create_ui"):]
    for name, label in INPAINT.items():
        assert re.search(rf"""\({name}, ['"]{label}['"]\)""", source)
        value = values.get(label)
        if value is not None and (choices := re.search(rf"""^\s+{name} = gr\.Radio\(.*choices=(\[[^\]]+\]), """, source, re.M)):
            value = ast.literal_eval(choices[1]).index(value)
        assert found["fields"].get(name) == (None if value is None else int(value)), name
    assert found["extra"] == ("Variation seed" in values or "Seed resize from-1" in values)


def test_paste_options_and_warnings():
    text = "(a:1.1)\nSteps: 20, Sampler: Euler, Seed: 1, Clip skip: 2, Model hash: {}, Model: other, Refiner: x [1], Tiling: True"
    found = web.paste(text.format("ffffffffff"), paste_service())
    # no RNG entry means GPU in A1111
    assert found["overrides"] == [{"label": "Clip skip", "name": "CLIP_stop_at_last_layers", "value": 2}, {"label": "RNG", "name": "randn_source", "value": "GPU"}]
    assert found["warnings"][0] == "The image was made with another checkpoint: other [ffffffffff]"
    assert {w.split(" is not")[0] for w in found["warnings"][1:]} == {"Refiner", "Tiling"}
    found = web.paste(text.format("0123456789"), paste_service(CLIP_stop_at_last_layers=2, randn_source="GPU"))
    assert found["overrides"] == [] and len(found["warnings"]) == 2


def test_infotext_parts(server):  # noqa: F811
    text = ("a cat, <lora:x:1> Steps\nsecond line\nNegative prompt: bad,\nworse\nSteps: 30, Sampler: DPM++ 2M, Size: 1024x1536, "
            'Lora hashes: "a: 1, b: 2", Wildcard prompt: "__x__, y", Tiling, Version: v1.10.1')
    parts = server.call("/kyoko/infotext", {"text": text})[1]
    assert (parts["prompt"], parts["negative_prompt"]) == ("a cat, <lora:x:1> Steps\nsecond line", "bad,\nworse")
    assert parts["parameters"] == [["Steps", "30"], ["Sampler", "DPM++ 2M"], ["Size", "1024x1536"], ["Lora hashes", "a: 1, b: 2"],
                                   ["Wildcard prompt", "__x__, y"], ["Version", "v1.10.1"], ["Other", "Tiling"]]
    assert server.call("/kyoko/infotext", {"text": "only text"})[1] == {"prompt": "only text", "negative_prompt": "", "parameters": []}


def test_paste_over_http(server):  # noqa: F811
    assert server.call("/kyoko/paste", {"text": "only a prompt"})[0] == 422
    assert server.call("/kyoko/paste", {"text": ""})[0] == 404
    request = {"prompt": "a cat", "steps": 2, "width": 64, "height": 64, "seed": 9, "save_images": True}
    answer = server.call("txt2img", request)[1]
    fields = server.call("/kyoko/paste", {"text": " "})[1]["fields"]  # the last generation
    assert {k: fields[k] for k in ("prompt", "steps", "width", "seed")} == {"prompt": "a cat", "steps": 2, "width": 64, "seed": 9}
    info = server.call("png-info", {"image": answer["images"][0]})[1]["info"]
    assert server.call("/kyoko/paste", {"text": info})[1]["fields"] == fields
