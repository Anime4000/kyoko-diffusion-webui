/* Changes to the prompt text. No access to the page, so that the tests can compare it with the original.

Ported from AUTOMATIC1111/stable-diffusion-webui javascript/edit-attention.js, extraNetworks.js (AGPL-3.0). */

const SEPARATOR = " ";
const PRECISION = 0.1;
const PRECISION_LORA = 0.05;
const DELIMITERS = ".,\\/!?%^*;:{}=`~() \t\r\n";

/** Ctrl+Up and Ctrl+Down. Returns {text, start, end}. */
export function editAttention(text, start, end, isPlus) {
    function selectBlock(open, close) {
        if (start !== end) return false;
        const before = text.substring(0, start);
        const opening = before.lastIndexOf(open);
        if (opening == -1) return false;
        const closed = before.lastIndexOf(close);
        if (closed != -1 && closed > opening) return false;

        const after = text.substring(start);
        const closing = after.indexOf(close);
        if (closing == -1) return false;
        const next = after.indexOf(open);
        if (next != -1 && next < closing) return false;

        const content = text.substring(opening + 1, start + closing);
        start = opening + 1;
        end = start + (/.*:-?[\d.]+/s.test(content) ? content.lastIndexOf(":") : content.length);
        return true;
    }

    function selectWord() {
        if (start !== end) return;
        while (!DELIMITERS.includes(text[start - 1]) && start > 0) start--;
        while (!DELIMITERS.includes(text[end]) && end < text.length) end++;
        while (text[start] == " " && start < end) start++;
        while (text[end - 1] == " " && end > start) end--;
    }

    if (!selectBlock("<", ">") && !selectBlock("(", ")") && !selectBlock("[", "]")) selectWord();

    let close = ")", delta = PRECISION;
    const left = start > 0 ? text[start - 1] : "", right = text[end];
    if (left == "<") {
        close = ">";
        delta = PRECISION_LORA;
    } else if (left == "(" && right == ")" || left == "[" && right == "]") { // (((old style)))
        let count = 0;
        while (text[start - count - 1] == left && text[end + count] == right) count++;
        let weight = left == "[" ? (1 / 1.1) ** count : 1.1 ** count;
        weight = Math.round(weight / PRECISION) * PRECISION;
        text = text.slice(0, start - count) + "(" + text.slice(start, end) + ":" + weight + ")" + text.slice(end + count);
        start -= count - 1;
        end -= count - 1;
    } else if (left != "(") {
        while (end > start && text[end - 1] == " ") end--;
        if (start == end) return {text, start, end};
        text = text.slice(0, start) + "(" + text.slice(start, end) + ":1.0)" + text.slice(end);
        start++;
        end++;
    }

    if (text[end] != ":") return {text, start, end};
    const length = text.slice(end + 1).indexOf(close) + 1;
    let weight = parseFloat(text.slice(end + 1, end + length));
    if (isNaN(weight)) return {text, start, end};
    weight = parseFloat((weight + (isPlus ? delta : -delta)).toPrecision(12));
    if (Number.isInteger(weight)) weight += ".0";

    if (close == ")" && weight == 1) {
        const last = text.substring(end).indexOf(")");
        text = text.slice(0, start - 1) + text.slice(start, end) + text.slice(end + last + 1);
        start--;
        end--;
    } else {
        text = text.slice(0, end + 1) + weight + text.slice(end + length);
    }
    return {text, start, end};
}

const TAG = /<([^:^>]+:[^:]+):[\d.]+>(.*)/s;
const TAGS = /<([^:^>]+:[^:]+):[\d.]+>/g;
const NEGATIVE = /\(([^:^>]+:[\d.]+)\)/;
const NEGATIVES = /\(([^:^>]+:[\d.]+)\)/g;

/** Click on a LoRA card: adds the text, or removes it if the LoRA is in the prompt with any weight. */
export function toggleNetwork(prompt, text, isNegative = false) {
    const one = isNegative ? NEGATIVE : TAG;
    const wanted = text.match(one);
    let result = prompt, replaced = false;
    if (wanted) {
        let position = -1;
        result = prompt.replaceAll(isNegative ? NEGATIVES : TAGS, (found, name, at) => {
            if (found.match(one)[1] != wanted[1]) return found;
            replaced = true;
            position = at;
            return "";
        });
        if (position >= 0) {
            const after = wanted[2];
            if (after && result.substr(position, after.length) == after) {
                result = result.substr(0, position) + result.substr(position + after.length);
            }
            if (result.substr(position - SEPARATOR.length, SEPARATOR.length) == SEPARATOR) {
                result = result.substr(0, position - SEPARATOR.length) + result.substr(position);
            }
        }
    }
    return replaced ? result : prompt + SEPARATOR + text;
}

/** Is this LoRA in the prompt, with any weight? */
export function hasNetwork(prompt, text) {
    const wanted = text.match(TAG);
    return Boolean(wanted) && [...prompt.matchAll(TAGS)].some(found => found[1] == wanted[1]);
}
