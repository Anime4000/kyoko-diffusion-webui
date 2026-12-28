"""The web page: LoRA cards, token counter, and the JavaScript ports beside A1111's scripts in a browser without a window."""

import enum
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
from kyoko.engine.lora import LoraFile, LoraLibrary, parse_prompts
from kyoko.prompt import chunks
from kyoko.prompt.tokenizers import ClipLTokenizer
from kyoko.server import web
from test_pipeline import small  # noqa: F401
from test_server import server  # noqa: F401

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
    for name, kind in {"app.js": "javascript", "prompt.js": "javascript", "settings.js": "javascript", "suggest.js": "javascript", "tags/danbooru.csv": "", "style.css": "text/css"}.items():
        with urllib.request.urlopen(f"{root}/{name}") as file:
            assert kind in file.headers["Content-Type"], name

    before, server.service.loras = server.service.loras, make_loras(tmp_path / "loras")
    try:
        answer = server.call("/kyoko/loras")[1]
        assert {x["name"] for x in answer["cards"]} == {"plain", "full", "bare"} and answer["hidden"] == ["old"]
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
