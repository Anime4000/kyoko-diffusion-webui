"""Tag completion beside a1111-sd-webui-tagcomplete, both in a browser without a window."""

import json
import urllib.request

import pytest
from conftest import REFS
from kyoko.engine.lora import LoraLibrary
from kyoko.server import web
from kyoko.server.options import DEFAULTS, TAGS
from test_pipeline import small  # noqa: F401
from test_server import server  # noqa: F401
from test_web import make_loras, run_page

SOURCE = REFS / "a1111-sd-webui-tagcomplete"
SCRIPTS = ["__globals", "_baseParser", "_result", "_utils", "ext_embeddings", "ext_loras", "ext_wildcards", "tagAutocomplete"]

EDITS = [  # (text before, text after with | at the cursor)
    ("", "blu|"), ("", "1g|"), ("1girl, long ha", "1girl, long_ha|"), ("a cat, ", "a cat, dog|"), ("", "hatsune_miku|"), ("", "Smile|"),
    ("a, b", "a, blu|, b"), ("(re:1.2), sky", "(red:1.2)|, sky"), ("(re:1.2), sky", "(red|:1.2), sky"), ("(re), sky", "(red|), sky"),
    ("sky", "sky, saber_(|"), ("", "saber_(fate)|"), ("x", "x, oppai|"), ("", "hires|"), ("", "0_|"), ("", ">_|"), ("", ":d|"), ("", "+_|"),
    ("", "master|"), ("", "qual|"), ("", "zzzqqqxxx|"), ("cat, dog", "cat|"), ("cat", "cat|"), ("", "$|"), ("", "a|"),
    ("red eyes, blue", "red eyes, blue e|"), ("[re:blue:0.5]", "[red|:blue:0.5]"), ("cat\ndo", "cat\ndog|"), ("green", "greenx|, green"),
    ("", "<|"), ("", "<l|"), ("", "<lora:|"), ("", "<lora:ot|"), ("a ", "a <lora:other na|"), ("", "<e:|"), ("", "<e:ea|"), ("", "<vxleasy|"), ("", "<o*r|"),
    ("a", "a <lora:other name:1|>"), ("<lora:x:1> re", "<lora:x:1> red|"), ("", "<nothing|"), ("", "<h:|"),
    ("", "__|"), ("", "__ha|"), ("a, ", "a, __hair/|"), ("", "__hair/co|"), ("", "__animal__|"), ("", "__animal__ca|"), ("", "x __hair/colors__|, y"),
    ("", "__none__|"), ("", "__zzz|"),
]
VARIANTS = [
    {}, {"tac_frequencySort": False, "tac_maxResults": 30}, {"tac_appendComma": False}, {"tac_appendComma": False, "tac_appendSpace": False},
    {"tac_replaceUnderscores": False, "tac_escapeParentheses": False}, {"tac_alias.searchByAlias": False, "tac_sortWildcardResults": False},
    {"tac_useLoras": False, "tac_useWildcards": False}, {"tac_useEmbeddings": False, "tac_showAllResults": True},
]
LORAS = [["Other name.safetensors", "other name", 0], ["sub/red style.safetensors", "red style", 0.6], ["other_two.v1.safetensors", "other_two.v1", 0]]
EMBEDDINGS = [["easynegative.safetensors", "easynegative"], ["Other.safetensors", "other"]]
WILDCARDS = {"animal": "dog\n# comment\n\ncat\nCaracal\n", "hair/colors": "red hair\nblue hair", "hair/length/all": "long hair", "Upper": "x"}
USES = {"blue_eyes": 9, "blue_sky": 5, "blue_hair": 2, "dolphin": 400, "red_shirt": 30, "other_two.v1": 4, "hair/length/all": 3, "masterpiece": 7}


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory):
    if not SOURCE.exists():
        pytest.skip("Run: python scripts/fetch_refs.py")
    rows = (web.FOLDER / "tags/danbooru.csv").read_text(encoding="utf-8").splitlines()
    tags = "\n".join(rows[:5000] + rows[5000::8])
    other = {"tac_tagFile": "danbooru.csv", "tac_extra.extraFile": "extra-quality-tags.csv", "tac_extra.addMode": "Insert before",
             "tac_translation.translationFile": "None", "tac_translation.searchByTranslation": True, "tac_modelSortOrder": "Name",
             "tac_wildcardCompletionMode": "To next folder level", "tac_modelKeywordCompletion": "Never", "tac_keymap": "{}", "tac_colormap": "{}",
             "tac_frequencyFunction": "Logarithmic (weak)", "extra_networks_default_multiplier": 1, "extra_networks_add_text_separator": " "}
    data = {"options": {**{k: DEFAULTS[k] for k in TAGS}, **other}, "variants": VARIANTS, "edits": EDITS, "loras": LORAS, "embeddings": EMBEDDINGS,
            "wildcards": WILDCARDS, "uses": USES, "files": {
                "danbooru.csv": tags, "extra-quality-tags.csv": (web.FOLDER / "tags/extra-quality-tags.csv").read_text(encoding="utf-8")}}
    mine = (web.FOLDER / "complete.js").read_text(encoding="utf-8").replace("export ", "")
    names = "TYPE, parseCSV, splitPrompt, changedWord, findResults, findAlias, insertResult"
    scripts = "".join(f'<script src="{(SOURCE / "javascript" / name).as_uri()}.js"></script>' for name in SCRIPTS)
    return run_page(tmp_path_factory.mktemp("complete"), f"""<textarea></textarea>
<script>
const onUiUpdate = () => {{}}, updateInput = () => {{}}, gradioApp = () => document, opts = {{}};
</script>{scripts}<script>
const data = {json.dumps(data).replace("</", "<" + chr(92) + "/")}, area = document.querySelector("textarea"), out = [];
const mine = (() => {{ {mine}
    return {{{names}}}; }})();
let shown = null;
hideResults = () => {{ shown = null; }};
showResults = () => {{}};
isVisible = () => false;
addResultsToList = (area, found) => {{ shown = found; }};
getTextAreaIdentifier = () => ".p";
increaseUseCount = () => {{}};
readFile = async path => data.files[path.split("/").at(-1)];
fetchTacAPI = async url => {{
    const lora = url.match(/lora-info\\/(.*)/), wildcard = url.match(/filename=(.*)\\.txt/);
    if (lora) return {{"preferred weight": data.loras.find(x => x[0].endsWith(lora[1] + ".safetensors"))[2]}};
    return data.wildcards[wildcard[1]];
}};
getUseCounts = async names => names.map(name => ({{name, count: data.uses[name] ?? 0}})).sort((a, b) => b.count - a.count).slice(0, opts.tac_frequencyRecommendCap)
    .flatMap(x => Object.values(ResultType).map(type => ({{...x, type}})));
const names = Object.keys(data.wildcards);
const view = found => found?.map(x => [x.text, x.type, x.category ?? null, String(x.count ?? Number.MAX_SAFE_INTEGER), x.meta ?? null, Boolean(x.usageBias ?? x.frequent)]) ?? null;
(async () => {{
    loras = data.loras.map(x => [x[0], x[1], ""]);
    embeddings = data.embeddings.map(x => [...x, "vXL"]);
    wildcardFiles = names.map(x => ["wildcards", x, x.toLowerCase() + ".txt"]);
    const lists = {{tags: mine.parseCSV(data.files["danbooru.csv"]), extras: mine.parseCSV(data.files["extra-quality-tags.csv"]), loras: data.loras,
        embeddings: data.embeddings, wildcards: names.map(x => [x, x.toLowerCase() + ".txt"])}};
    for (const variant of data.variants) {{
        Object.assign(opts, data.options, variant);
        await syncOptions();
        for (const [before, marked] of data.edits) {{
            const cursor = marked.indexOf("|"), prompt = marked.replace("|", "");
            previousTags = [];
            hideBlocked = false; // a timer of the case before
            await autocomplete(area, before);
            await autocomplete(area, prompt);
            const theirs = {{word: shown && tagword, results: view(shown), inserted: []}}, found = shown;
            const word = mine.changedWord(mine.splitPrompt(prompt), before ? mine.splitPrompt(before) : []);
            let results = word && await mine.findResults(lists, opts, word, async name => data.wildcards[name], x => data.uses[x.text] ?? 0);
            if (!results?.length) results = null;
            const ours = {{word: results && word, results: view(results), inserted: []}};
            for (const index of [0, 1, 3]) for (const isStep of [false, true]) {{
                if (!found?.[index] || !results?.[index]) continue;
                area.value = prompt;
                area.setSelectionRange(cursor, cursor);
                try {{
                    await insertTextAtCursor(area, found[index], word, isStep);
                }} catch (error) {{ // the word is not at the cursor. Ours changes nothing.
                    if (!error.message.includes("'index'")) throw error;
                }}
                theirs.inserted.push([area.value, area.selectionStart]);
                const {{text, cursor: place}} = mine.insertResult(prompt, cursor, word, results[index], opts, isStep);
                ours.inserted.push([text, place]);
            }}
            out.push([[variant, before, marked], theirs, ours]);
        }}
    }}
    finish(out);
}})();
</script>""")


def test_same_as_the_extension(outcomes):
    assert len(outcomes) == len(EDITS) * len(VARIANTS)
    for name, theirs, mine in outcomes:
        assert mine == theirs, name


def test_examples(outcomes):
    """The comparison saw every kind of result."""
    found = {marked: mine for (variant, _, marked), _, mine in outcomes if not variant}
    kinds = {row[1] for mine in found.values() for row in mine["results"] or []}
    assert kinds == {1, 2, 3, 4, 5, 9}
    assert found["blu|"]["results"][0][0] == "blue_eyes"
    assert ["a, blue eyes, b", 12] in found["a, blu|, b"]["inserted"]
    assert ["<lora:Other name:1> ", 20] in found["<lora:ot|"]["inserted"]
    assert ["__hair/", 7] in found["__ha|"]["inserted"]


def test_lists(server, tmp_path):  # noqa: F811
    service = server.service
    before = service.loras, service.wildcards
    folder = tmp_path / "wildcards"
    (folder / "hair").mkdir(parents=True)
    (folder / "hair/colors.txt").write_text("red\nblå", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("no", encoding="utf-8")
    service.loras, service.wildcards = make_loras(tmp_path / "loras"), folder
    try:
        lists = server.call("/kyoko/completions")[1]
        loras = {x[0]: x for x in lists["loras"]}
        assert set(loras) == {"plain.safetensors", "bare.safetensors", "sub/full.safetensors"}  # not the SD1 file
        assert loras["sub/full.safetensors"][1:3] == ["full", 0.6] and loras["sub/full.safetensors"][3].startswith("kyoko/loras/preview?name=full")
        assert lists["wildcards"] == [["hair/colors", "hair/colors.txt"]] and lists["embeddings"] == []
        with urllib.request.urlopen(f"{server.address}/kyoko/wildcards?name=hair/colors") as answer:
            assert answer.read().decode("utf-8") == "red\nblå"
        for name in ("../secret", "hair/colors.txt", "nope", str(tmp_path / "secret")):
            assert server.call(f"/kyoko/wildcards?name={name}")[0] == 404
    finally:
        service.loras, service.wildcards = before
    assert isinstance(service.loras, LoraLibrary)
