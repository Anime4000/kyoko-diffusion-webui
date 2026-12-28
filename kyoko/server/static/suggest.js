/* The list of suggestions below the cursor of a prompt field. */
import {changedWord, findAlias, findResults, insertResult, parseCSV, splitPrompt, TYPE} from "./complete.js";

const USED = "kyoko.usedTags";
const DAY = 24 * 60 * 60 * 1000;
const STEP = 100; // rows added at a time
const data = {tags: [], extras: [], loras: [], embeddings: [], wildcards: []};
let options = {tac_active: false};

export function setSuggestOptions(values) {
    options = values;
}

export async function loadSuggestLists() {
    Object.assign(data, await fetch("kyoko/completions").then(x => x.json()));
}

export async function loadTags() {
    const read = async name => parseCSV(await fetch(`tags/${name}.csv`).then(x => x.text())).filter(x => x[0]?.trim());
    [data.tags, data.extras] = await Promise.all([read("danbooru"), read("extra-quality-tags")]);
}

const readWildcard = name => fetch(`kyoko/wildcards?name=${encodeURIComponent(name)}`).then(x => x.ok ? x.text() : "");

// --- how often a tag was chosen, kept in this browser ----------------------------------------------

let used = {};
try {
    used = JSON.parse(localStorage.getItem(USED)) ?? {};
} catch { /* not readable: start at zero */ }
const useKey = (result, isNegative) => `${isNegative ? "n" : "p"}${result.type} ${result.text}`;

function countUses(result, isNegative) {
    const [count, last] = used[useKey(result, isNegative)] ?? [0, 0];
    const oldest = options.tac_frequencyMaxAge > 0 ? Date.now() - options.tac_frequencyMaxAge * DAY : 0;
    return last > oldest ? count : 0;
}

function changeUses(result, isNegative, isReset = false) {
    const key = useKey(result, isNegative);
    if (isReset) delete used[key];
    else used[key] = [(used[key]?.[0] ?? 0) + 1, Date.now()];
    try {
        localStorage.setItem(USED, JSON.stringify(used));
    } catch { /* storage is full or off */ }
}

// --- the list --------------------------------------------------------------------------------------

const COPIED = ["direction", "boxSizing", "width", "borderTopWidth", "borderRightWidth", "borderBottomWidth", "borderLeftWidth", "borderStyle",
    "paddingTop", "paddingRight", "paddingBottom", "paddingLeft", "fontStyle", "fontVariant", "fontWeight", "fontStretch", "fontSize",
    "lineHeight", "fontFamily", "textAlign", "textTransform", "textIndent", "letterSpacing", "wordSpacing", "tabSize"];

/** Where the cursor is, from the corner of the field. A copy of the field is laid out to find out. */
function cursorPlace(area) {
    const copy = document.createElement("div"), end = document.createElement("span"), style = getComputedStyle(area);
    for (const name of COPIED) copy.style[name] = style[name];
    Object.assign(copy.style, {position: "absolute", visibility: "hidden", whiteSpace: "pre-wrap", overflowWrap: "break-word", top: 0, left: 0});
    copy.textContent = area.value.slice(0, area.selectionEnd);
    end.textContent = area.value.slice(area.selectionEnd) || ".";
    copy.append(end);
    document.body.append(copy);
    const place = {top: end.offsetTop - area.scrollTop + parseFloat(style.lineHeight), left: end.offsetLeft};
    copy.remove();
    return place;
}

function formatCount(count) {
    const digits = count >= 1000000 || count >= 1000 && count < 10000 ? 1 : 0; // as Danbooru
    return Intl.NumberFormat("en", {notation: "compact", ...digits && {minimumFractionDigits: 1, maximumFractionDigits: 1}}).format(count);
}

function boldWord(text, word) {
    const at = word ? text.toLowerCase().indexOf(word) : -1;
    if (at == -1) return [text];
    const bold = document.createElement("b");
    bold.textContent = text.slice(at, at + word.length);
    return [text.slice(0, at), bold, text.slice(at + word.length)];
}

export function attachSuggestions(area, isNegative = false) {
    const popup = document.createElement("div"), list = document.createElement("ul"), picture = document.createElement("img");
    popup.className = "suggestions";
    popup.hidden = picture.hidden = true;
    picture.alt = "";
    list.id = `${area.id}_suggestions`;
    list.setAttribute("role", "listbox");
    list.setAttribute("aria-label", "Suggestions");
    popup.append(list, picture);
    area.after(popup);
    area.setAttribute("aria-autocomplete", "list");
    area.setAttribute("aria-controls", list.id);

    let words = [], word = "", results = [], selected = null, number = 0;

    function hide() {
        number++; // a search that is still running must not open the list
        popup.hidden = true;
        selected = null;
        area.removeAttribute("aria-activedescendant");
    }

    function addRows() {
        const inPrompt = new Set(area.value.replaceAll("\n", ",").split(",").map(x => x.trim()).filter(Boolean)
            .map(x => (x.match(/^[([]([^()[\]:|]+)(?::[\d.]+)?[)\]]$/)?.[1] ?? x).replaceAll(" ", "_").replace(/\\([()])/g, "$1")));
        const first = list.children.length;
        list.append(...results.slice(first, first + STEP).map((result, i) => {
            const row = document.createElement("li"), name = document.createElement("span"), about = document.createElement("small");
            row.id = `${list.id}_${first + i}`;
            row.setAttribute("role", "option");
            if (result.category) row.className = `category-${result.category}`;
            const alias = findAlias(result, word);
            name.append(...boldWord(alias ?? result.text, word), alias && alias != result.text ? ` ➝ ${result.text}` : "");
            const marks = [];
            if (result.type == TYPE.tag && inPrompt.has(result.text) && result.text != word) {
                marks.push("🔁");
                row.title = "The prompt already contains this tag";
            }
            if (result.frequent) {
                marks.push("✨");
                row.title = "Frequent tag. Ctrl + click to reset its count.";
            }
            about.textContent = [...marks, result.count > 0 ? formatCount(Number(result.count)) : result.meta ?? ""].join(" ");
            row.append(name, about);
            row.addEventListener("click", event => {
                if (event.ctrlKey || event.metaKey) {
                    changeUses(result, isNegative, true);
                    hide();
                } else {
                    choose(result);
                }
            });
            return row;
        }));
    }

    function show() {
        list.replaceChildren();
        selected = null;
        picture.hidden = true;
        area.removeAttribute("aria-activedescendant");
        addRows();
        popup.hidden = false;
        list.scrollTop = 0;
        const {top, left} = cursorPlace(area);
        popup.style.top = `${area.offsetTop + Math.min(top, area.offsetHeight)}px`;
        popup.style.left = `${Math.max(0, area.offsetLeft + Math.min(left, area.offsetWidth - popup.offsetWidth))}px`;
    }

    async function update() {
        const mine = ++number;
        const before = words;
        words = splitPrompt(area.value);
        const changed = changedWord(words, before);
        if (!changed) return hide();
        const found = await findResults(data, options, changed, readWildcard, result => countUses(result, isNegative));
        if (mine != number) return; // there is a newer text
        if (!found.length) return hide();
        [word, results] = [changed, found];
        show();
    }

    function choose(result, isStep = false) {
        const {text, cursor} = insertResult(area.value, area.selectionStart, word, result, options, isStep);
        if (result.type != TYPE.wildcardFile || text.slice(0, cursor).endsWith("__")) changeUses(result, isNegative);
        area.value = text;
        area.setSelectionRange(cursor, cursor);
        area.dispatchEvent(new Event("input", {bubbles: true}));
        if (result.type == TYPE.wildcardFile) return update(); // the content of the file is next
        words = splitPrompt(text);
        hide();
    }

    function move(index) {
        const rows = list.children;
        rows[selected]?.removeAttribute("aria-selected");
        selected = index;
        if (selected == rows.length - 1) addRows();
        const row = rows[selected];
        row.setAttribute("aria-selected", "true");
        row.scrollIntoView({block: "nearest"});
        area.setAttribute("aria-activedescendant", row.id);
        const {preview} = results[selected];
        picture.hidden = !preview;
        if (preview) picture.src = preview;
    }

    // Only typing opens the list. Events of the page itself have no inputType.
    area.addEventListener("input", event => event.inputType && (options.tac_active && (!isNegative || options["tac_activeIn.negativePrompts"]) ? update() : hide()));
    area.addEventListener("blur", hide);
    popup.addEventListener("mousedown", event => event.preventDefault()); // keeps the focus in the prompt
    area.addEventListener("keydown", event => {
        if (popup.hidden || event.ctrlKey || event.altKey || event.shiftKey || event.metaKey || event.isComposing) return;
        const count = list.children.length, last = count - 1;
        switch (event.key) {
            case "ArrowUp": move(selected === null ? last : (selected - 1 + count) % count); break;
            case "ArrowDown": move(selected === null ? 0 : (selected + 1) % count); break;
            case "PageUp": move(!selected ? last : Math.max(selected - 5, 0)); break;
            case "PageDown": move(selected === null || selected == last ? 0 : Math.min(selected + 5, last)); break;
            case "Home": move(0); break;
            case "End": move(last); break;
            case "Enter":
                if (selected === null) return hide(); // a new line
                choose(results[selected]);
                break;
            case "Tab": choose(results[selected ?? 0], true); break;
            case "Escape": hide(); break;
            default: return;
        }
        event.preventDefault();
        event.stopImmediatePropagation(); // Escape must not stop the generation
    });
}
