/* Tag completion: what to suggest and what to insert. No access to the page, so that the tests can compare it
with the original.

Ported from DominikDoom/a1111-sd-webui-tagcomplete javascript/tagAutocomplete.js, _utils.js, ext_loras.js,
ext_embeddings.js, ext_wildcards.js (MIT). */

export const TYPE = {tag: 1, extra: 2, embedding: 3, wildcardTag: 4, wildcardFile: 5, lora: 9};
const WRAP = "__";

const WEIGHTED = /[([]([^()[\]:|]+)(?::(?:\d+(?:\.\d+)?|\.\d+))?[)\]]/g;
const WORDS = new RegExp([
    /<[^\s,<](?:[^\t\n\r,<>]*>|[^\t\n\r,> ]*)/, // <lora:name:1>
    /__[^\s,_][^\t\n\r,_]*[^\s,_]__[^\s,_]*/, // __wildcard__
    /\$\(?[^$|\[\],\s]*\)?/,
    /[^\s,|<>\[\]:]+_\([^\s,|<>\[\]:]*\)?|[^\s,|<>():\[\]]+|</,
].map(x => x.source).join("|"), "g");

const escapeRegExp = text => text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&");
/** * and ? stay placeholders. */
const escapeWildcard = text => text.replace(/[-[\]{}()+.,\\^$|#\s]/g, "\\$&").replace(/\*/g, ".*").replace(/\?/g, ".");

export function parseCSV(text) {
    const rows = [];
    let quote = false;
    for (let row = 0, column = 0, i = 0; i < text.length; i++) {
        const now = text[i], next = text[i + 1];
        rows[row] = rows[row] || [];
        rows[row][column] = rows[row][column] || "";
        if (now == '"' && quote && next == '"') {
            rows[row][column] += now;
            i++;
        } else if (now == '"') {
            quote = !quote;
        } else if (now == "," && !quote) {
            column++;
        } else if (now == "\n" || now == "\r") {
            if (now == "\r" && next == "\n") i++;
            row++;
            column = 0;
            quote = false;
        } else {
            rows[row][column] += now;
        }
    }
    return rows;
}

/** The words of a prompt, short ones first. The content of (a word:1.2) counts as one. */
export function splitPrompt(prompt) {
    const byLength = (a, b) => a.length - b.length;
    const weighted = [...prompt.matchAll(WEIGHTED)].map(x => x[1]).sort(byLength);
    const words = [...prompt.match(WORDS) ?? []].sort(byLength);
    for (const word of weighted) {
        const i = words.findIndex(x => x === word && !x.startsWith("<[") && !x.startsWith("$("));
        if (i != -1) words.splice(i, 1);
    }
    return words.concat(weighted);
}

function difference(a, b) {
    if (!a.length) return b;
    if (!b.length) return a;
    const counts = new Map();
    for (const x of a) counts.set(x, (counts.get(x) || 0) + 1);
    for (const x of b) counts.set(x, (counts.get(x) || 0) - 1);
    return [...counts].flatMap(([x, count]) => Array(Math.abs(count)).fill(x));
}

/** The word that was changed since the last call, or null. */
export function changedWord(words, before) {
    const changed = difference(words, before);
    if (!changed.length || changed.length == 1 && words.length < before.length) return null;
    return changed[0].toLowerCase().replace(/[\n\r]/g, "") || null;
}

const byKey = (a, b) => (a.sortKey || a.text).localeCompare(b.sortKey || b.text);
const baseName = path => path.trim().replace(/^.*\//, "").replace(/\.[^.]*$/, "");

/** files: [path with extension, sort key, ...] */
function matchFiles(files, word, prefixes) {
    if (word == "<" || prefixes.includes(word)) return files;
    let wanted = word;
    for (const prefix of [...prefixes, "<"]) wanted = wanted.replace(prefix, "");
    const regex = new RegExp(escapeWildcard(wanted), "i");
    return files.filter(([path]) => regex.test(path.toLowerCase()) || regex.test(path.toLowerCase().replaceAll(" ", "_")));
}

function findLoras(data, options, word) {
    if (!options.tac_useLoras || !word.match(/<(?!e:|h:|c:)[^,> ]*>?/)) return [];
    return matchFiles(data.loras, word, ["<lora:", "<l:"]).map(([path, sortKey, weight, preview]) => (
        {text: baseName(path), type: TYPE.lora, meta: "Lora", sortKey, weight, preview}));
}

function findEmbeddings(data, options, word) {
    if (!options.tac_useEmbeddings || !word.match(/<(?!l:|h:|c:)[^,> ]*>?/)) return [];
    return matchFiles(data.embeddings, word.replace(/^(<(?:e:)?)vxl/, "$1"), ["<e:"]).map(([path, sortKey]) => (
        {text: baseName(path), type: TYPE.embedding, meta: "vXL Embedding", sortKey}));
}

async function findWildcards(data, options, word, readWildcard) {
    if (!options.tac_useWildcards) return [];
    const inside = word.match(/__([^,]+)__([^, ]*)/);
    const found = [];
    if (inside) {
        const [, name, start] = inside;
        for (const [file] of data.wildcards.filter(x => x[0].toLowerCase() === name)) {
            const lines = (await readWildcard(file)).split("\n").filter(x => x.trim() && !x.startsWith("#"));
            if (options.tac_sortWildcardResults) lines.sort((a, b) => a.localeCompare(b));
            found.push(...lines.filter(x => x.toLowerCase().includes(start)).map(x => ({text: x.trim(), type: TYPE.wildcardTag, meta: name})));
        }
    }
    if (word == WRAP || word.startsWith(WRAP) && !word.endsWith(WRAP)) {
        const wanted = word.replace(WRAP, "");
        found.push(...data.wildcards.filter(x => x[0].toLowerCase().includes(wanted)).map(([text, sortKey]) => (
            {text, type: TYPE.wildcardFile, meta: "Wildcard file", sortKey})));
    }
    return found;
}

function findTags(data, options, word) {
    const regex = word.startsWith("*") ? new RegExp(escapeRegExp(word.slice(1)), "i") : new RegExp(`(^|[^a-zA-Z])${escapeRegExp(word)}`, "i");
    const fits = row => regex.test(row[0]) || options["tac_alias.searchByAlias"] && row[3] && regex.test(row[3]);
    return [
        ...data.extras.filter(fits).map(x => ({text: x[0].trim(), type: TYPE.extra, category: x[1] || "0", meta: x[2] || "Custom tag", aliases: x[3] || ""})),
        ...data.tags.filter(fits).map(x => ({text: x[0].trim(), type: TYPE.tag, category: x[1], count: x[2], aliases: x[3]})),
    ];
}

/** Often used first. uses(result): how many times the user chose it. */
function sortByUse(results, word, options, uses) {
    let used = results.slice(0, 2000)
        .filter(x => (x.type != TYPE.tag && x.type != TYPE.extra) || x.text.includes(word))
        .map(result => [result, uses(result)]).filter(x => x[1] >= options.tac_frequencyMinCount && x[1] > 0);
    used.sort((a, b) => b[1] - a[1]);
    if (options.tac_frequencyRecommendCap > 0) used = used.slice(0, options.tac_frequencyRecommendCap);
    used = new Map(used);
    const weights = new Map(results.map(result => {
        const count = used.get(result) ?? 0;
        if (count) result.frequent = true;
        // 1 + "250" is "1250": in the original too, the counts are texts. Changing it changes the order.
        return [result, Math.log(1 + (result.count ?? Number.MAX_SAFE_INTEGER)) + Math.log(1 + count)];
    }));
    return results.sort((a, b) => weights.get(b) - weights.get(a));
}

/** data: {tags, extras, loras, embeddings, wildcards}. Returns [{text, type, ...}]. */
export async function findResults(data, options, word, readWildcard, uses = () => 0) {
    let results = [...findLoras(data, options, word), ...findEmbeddings(data, options, word),
        ...await findWildcards(data, options, word, readWildcard)].sort(byKey);
    const isTag = !results.length;
    if (isTag) results = findTags(data, options, word);
    if (word.startsWith("*") && isTag) word = word.slice(1);
    if (options.tac_frequencySort) results = sortByUse(results, word, options, uses);
    return isTag && !options.tac_showAllResults ? results.slice(0, options.tac_maxResults) : results;
}

/** The alias that was found, if the tag itself does not contain the word. */
export function findAlias(result, word) {
    if (!result.aliases || result.text.includes(word)) return null;
    return result.aliases.split(",").find(x => x.toLowerCase().includes(word)) ?? null;
}

function textFor(result, word, options, isStep) {
    const {text, type} = result;
    if (type == TYPE.lora) return `<lora:${text}:${result.weight || 1}>`;
    if (type == TYPE.embedding || type == TYPE.wildcardTag) return text;
    if (type == TYPE.wildcardFile) {
        const full = WRAP + text + WRAP;
        if (!isStep || !text.includes("/")) return full;
        // Tab goes to the next folder
        const find = start => full.match(new RegExp(`${escapeRegExp(start)}([^/]*\\/?)`, "i"))?.[0];
        const step = find(word);
        return (step === `${word}/` ? find(step) : step) ?? full;
    }
    const keep = options.tac_undersocreReplacementExclusionList.split(",").map(x => x.trim());
    let inserted = options.tac_replaceUnderscores && !keep.includes(text) ? text.replaceAll("_", " ") : text;
    if (options.tac_escapeParentheses && type == TYPE.tag) inserted = inserted.replace(/[()[\]]/g, "\\$&");
    return inserted;
}

/** Puts the result in the place of the word at the cursor. isStep: complete a wildcard path up to the next folder. */
export function insertResult(prompt, cursor, word, result, options, isStep = false) {
    const from = Math.max(cursor - word.length, 0);
    const around = prompt.substring(from, Math.min(cursor + word.length, prompt.length));
    const match = around.match(new RegExp(escapeRegExp(word), "i"));
    if (!match) return {text: prompt, cursor};
    const start = from + match.index, end = start + match[0].length;

    const text = textFor(result, word, options, isStep);
    let separator = "";
    if (result.type == TYPE.lora) {
        separator = " ";
    } else if (result.type != TYPE.wildcardFile) {
        const hasComma = new RegExp(`${escapeRegExp(word)}[,:]`, "i").test(around);
        if (options.tac_appendComma && !hasComma) separator = ",";
        if (options.tac_appendSpace && !hasComma) separator += " ";
        if (!options.tac_appendSpace && options.tac_alwaysSpaceAtEnd && new RegExp(`${escapeRegExp(word)}$`, "im").test(around)) separator += " ";
    }
    return {text: prompt.slice(0, start) + text + separator + prompt.slice(end), cursor: start + text.length + separator.length};
}
