import {imageFile, readFile, readImage, setupImageField} from "./images.js";
import {setupMask} from "./mask.js";
import {makeBadge, setupPicker} from "./picker.js";
import {editAttention, hasNetwork, toggleNetwork} from "./prompt.js";
import {buildSettings, readSettings, setChoices, showSettings} from "./settings.js";
import {attachSuggestions, loadSuggestLists, loadTags, setSuggestOptions} from "./suggest.js";

const $ = id => document.getElementById(id);
const NUMBERS = ["steps", "width", "height", "n_iter", "batch_size", "cfg_scale", "seed", "subseed", "subseed_strength",
    "seed_resize_from_w", "seed_resize_from_h", "denoising_strength", "hr_scale", "hr_second_pass_steps", "hr_resize_x", "hr_resize_y",
    "resize_mode", "scale_by", "brush", "mask_blur", "inpainting_mask_invert", "inpainting_fill", "inpaint_full_res", "inpaint_full_res_padding",
    "dt_mimic_scale", "dt_threshold_percentile", "dt_mimic_scale_min", "dt_cfg_scale_min", "dt_sched_val", "dt_interpolate_phi",
    "us_tile_width", "us_tile_height", "us_mask_blur", "us_padding", "us_seams_fix_width", "us_seams_fix_denoise", "us_seams_fix_padding",
    "us_redraw_mode", "us_seams_fix_mask_blur", "us_seams_fix_type", "us_target_size_type", "us_custom_width", "us_custom_height", "us_custom_scale"];
const HIRES = ["hr_upscaler", "hr_scale", "hr_second_pass_steps", "hr_resize_x", "hr_resize_y", "hr_sampler_name",
    "hr_scheduler", "hr_prompt", "hr_negative_prompt"];
const INPAINT = ["mask_blur", "inpainting_mask_invert", "inpainting_fill", "inpaint_full_res", "inpaint_full_res_padding"];
const PAGE_ONLY = ["size_mode", "scale_by", "brush"]; // not part of a request
// the arguments of the two scripts, in the order of A1111
const THRESHOLD = ["dt_enabled", "dt_mimic_scale", "dt_threshold_percentile", "dt_mimic_mode", "dt_mimic_scale_min", "dt_cfg_mode",
    "dt_cfg_scale_min", "dt_sched_val", "dt_separate_feature_channels", "dt_scaling_startpoint", "dt_variability_measure", "dt_interpolate_phi"];
const ULTIMATE = ["us_tile_width", "us_tile_height", "us_mask_blur", "us_padding", "us_seams_fix_width", "us_seams_fix_denoise",
    "us_seams_fix_padding", "us_upscaler", "us_save_upscaled_image", "us_redraw_mode", "us_save_seams_fix_image", "us_seams_fix_mask_blur",
    "us_seams_fix_type", "us_target_size_type", "us_custom_width", "us_custom_height", "us_custom_scale"];
const FIELDS = [...new Set(["prompt", "negative_prompt", "sampler_name", "scheduler", "enable_hr", "size_mode", "us_enabled", ...HIRES, ...THRESHOLD, ...ULTIMATE, ...NUMBERS])];
// fields of one tab only
const ONLY = {txt2img: ["enable_hr", ...HIRES], img2img: [...PAGE_ONLY, "resize_mode", ...INPAINT, "us_enabled", ...ULTIMATE]};
const SAME = {hr_sampler_name: "Use same sampler", hr_scheduler: "Use same scheduler"};
const sleep = ms => new Promise(done => setTimeout(done, ms));

async function api(address, body, method = body === undefined ? "GET" : "POST") {
    let answer;
    try {
        answer = await fetch(address, {method, headers: {"Content-Type": "application/json"}, body: body === undefined ? undefined : JSON.stringify(body)});
    } catch {
        throw new Error("The server does not answer. Is it still running?");
    }
    const data = await answer.json().catch(() => null);
    if (!answer.ok) {
        const detail = Array.isArray(data?.detail) ? data.detail.map(x => `${x.loc.at(-1)}: ${x.msg}`).join("\n") : data?.detail || data?.errors;
        throw new Error(detail || `Error ${answer.status}`);
    }
    return data;
}

function showMessage(text, warning = false) {
    $("message").textContent = text;
    $("message").classList.toggle("warning", warning);
    $("message").hidden = !text;
}

const attempt = action => async event => {
    try {
        await action(event);
    } catch (error) {
        showMessage(error.message);
    }
};

// --- tabs ------------------------------------------------------------------------------------------

function setupTabs(list) {
    const tabs = [...list.querySelectorAll("[role=tab]")];
    const select = tab => {
        for (const other of tabs) {
            other.setAttribute("aria-selected", other == tab);
            other.tabIndex = other == tab ? 0 : -1;
            $(other.getAttribute("aria-controls")).hidden = true;
        }
        $(tab.getAttribute("aria-controls")).hidden = false; // two tabs can share a panel
    };
    list.addEventListener("click", event => event.target.closest("[role=tab]") && select(event.target.closest("[role=tab]")));
    list.addEventListener("keydown", event => {
        const move = {ArrowRight: 1, ArrowLeft: -1}[event.key];
        if (!move) return;
        const next = tabs[(tabs.indexOf(event.target) + move + tabs.length) % tabs.length];
        next.click(); // Settings loads its values on a click
        next.focus();
    });
    select(tabs[0]);
}

// --- generation settings ---------------------------------------------------------------------------

/** A slider and a number field with one value. The number field may go over the maximum of the slider. */
function setupSlider(box) {
    const {id, label, min, max, step, value} = box.dataset;
    const head = document.createElement("div"), title = document.createElement("label");
    const number = document.createElement("input"), range = document.createElement("input");
    head.className = "slider-head";
    Object.assign(title, {className: "field", htmlFor: id, textContent: label});
    Object.assign(number, {type: "number", id, min, step: id == "cfg_scale" || id.startsWith("dt_") ? "any" : step, required: true, value});
    Object.assign(range, {type: "range", min, max, step, value});
    range.setAttribute("aria-label", label);
    range.addEventListener("input", () => {
        number.value = range.value;
        number.dispatchEvent(new Event("input", {bubbles: true}));
    });
    const follow = () => {
        range.value = number.value;
        range.style.setProperty("--done", `${(range.value - min) / (max - min) * 100}%`);
    };
    number.addEventListener("input", follow);
    follow();
    head.append(title, number);
    box.append(head, range);
}

function setValue(id, value) {
    if ($(id).type == "checkbox") $(id).checked = value;
    else $(id).value = value;
    $(id).dispatchEvent(new Event("input", {bubbles: true}));
}

const readForm = () => Object.fromEntries(FIELDS.map(id => [id,
    $(id).type == "checkbox" ? $(id).checked : NUMBERS.includes(id) ? Number($(id).value) : $(id).value]));

// txt2img and img2img share the page. Each has its own values.
let mode = "txt2img", defaults = {};

function setMode(value) {
    if (mode == value) return;
    store();
    showMode(value);
    restore();
}

function showMode(value) {
    mode = value;
    document.querySelectorAll(".txt2img, .img2img").forEach(x => { x.hidden = !x.classList.contains(mode); });
    $(`denoising_${mode}`).append($("denoising_strength").closest(".slider"));
    $("page_generate").setAttribute("aria-labelledby", `tab_${mode}`);
}

function store() {
    try {
        localStorage.setItem(`kyoko.${mode}`, JSON.stringify({...readForm(), seed_extra: $("seed_extra").checked, overrides}));
    } catch { /* storage is full or off */ }
}

function restore() {
    let values = {};
    try {
        values = JSON.parse(localStorage.getItem(`kyoko.${mode}`)) ?? {};
    } catch { /* not readable: start with the defaults */ }
    const restored = {};
    for (const id of FIELDS) {
        let value = values[id] ?? (mode == "img2img" && id == "denoising_strength" ? 0.75 : defaults[id]);
        if ($(id).tagName == "SELECT" && ![...$(id).options].some(x => x.value == value)) value = defaults[id];
        restored[id] = value;
    }
    // each one is stored again when it changes, so not before all are known
    for (const id of FIELDS) setValue(id, restored[id]);
    setExtra(Boolean(values.seed_extra));
    overrides = values.overrides ?? [];
    showOverrides();
    openPanels();
    showSizes();
    store();
}

function setExtra(value) {
    $("seed_extra").checked = value;
    $("seed_extras").hidden = !value;
}

/** The panels that are on are open. */
function openPanels() {
    for (const [panel, box] of [["hires", "enable_hr"], ["threshold", "dt_enabled"], ["ultimate", "us_enabled"]]) $(panel).open = $(box).checked;
}

const usesUltimate = () => mode == "img2img" && $("us_enabled").checked;

/** The fields that do nothing at the moment. */
function unusedFields() {
    const scripts = [...$("dt_enabled").checked ? [] : THRESHOLD, ...usesUltimate() ? [] : ULTIMATE];
    if (mode == "txt2img") return [...ONLY.img2img, ...scripts, ...$("enable_hr").checked ? [] : [...HIRES, "denoising_strength"]];
    return [...ONLY.txt2img, ...scripts, ...imageKind() == "img2img" ? INPAINT : [], ...$("size_mode").value == "by" ? ["width", "height"] : []];
}

function makeRequest() {
    const unused = unusedFields();
    const wrong = NUMBERS.filter(id => !unused.includes(id)).map($).find(input => !input.checkValidity() && !input.closest("[hidden]"));
    if (wrong) {
        $("tab_generation").click();
        const panel = wrong.closest("details");
        if (panel) panel.open = true;
        wrong.reportValidity();
        return null;
    }
    const request = {...readForm(), save_images: true, override_settings: Object.fromEntries(overrides.map(x => [x.name, x.value]))};
    if (request.dt_enabled) request.alwayson_scripts = {"Dynamic Thresholding (CFG Scale Fix)": {args: THRESHOLD.map(id => request[id])}};
    if (usesUltimate()) Object.assign(request, {script_name: "Ultimate SD upscale", script_args: [null, ...ULTIMATE.map(id => request[id])]});
    for (const id of [...unused, ...PAGE_ONLY, "us_enabled", ...THRESHOLD, ...ULTIMATE]) delete request[id];
    if (mode == "img2img" && !addImages(request)) return null;
    if (!$("seed_extra").checked) {
        for (const id of ["subseed", "subseed_strength", "seed_resize_from_w", "seed_resize_from_h"]) delete request[id];
    }
    return request;
}

// --- the image and the mask for img2img --------------------------------------------------------------

let initImage, maskImage, mask;
const imageKind = () => document.querySelector("[name=kind]:checked").value;

function addImages(request) {
    const kind = usesUltimate() ? "img2img" : imageKind(); // the upscale makes its own masks
    const problem = !initImage.value ? "Choose an image first." : kind == "upload" && !maskImage.value ? "Choose a mask first."
        : kind == "inpaint" && mask.empty ? "Draw over the part of the image to change first." : "";
    if (problem) {
        showMessage(problem);
        return false;
    }
    request.init_images = [initImage.value];
    if (kind != "img2img") request.mask = kind == "upload" ? maskImage.value : mask.read();
    if ($("size_mode").value == "by") [request.width, request.height] = scaledSize();
    return true;
}

function scaledSize() {
    const scale = Number($("scale_by").value), {naturalWidth, naturalHeight} = initImage.image;
    return [Math.trunc(naturalWidth * scale), Math.trunc(naturalHeight * scale)];
}

function showKind() {
    const kind = imageKind();
    $("mask_draw").hidden = kind != "inpaint";
    $("mask_image").hidden = kind != "upload";
    $("inpaint").hidden = kind == "img2img";
    mask.setActive(kind == "inpaint");
}

function setKind(kind) {
    document.querySelector(`[name=kind][value=${kind}]`).checked = true;
    showKind();
}

/** The nearest size the fields accept. */
function detectSize() {
    if (!initImage.value) return;
    const {naturalWidth, naturalHeight} = initImage.image;
    setValue("width", Math.max(Math.round(naturalWidth / 8) * 8, 64));
    setValue("height", Math.max(Math.round(naturalHeight / 8) * 8, 64));
}

/** Opens img2img with an image. fields: values to take over. */
async function sendImage(data, kind, fields = {}) {
    $("tab_img2img").click();
    $("tab_generation").click();
    setKind(kind);
    for (const [id, value] of Object.entries(fields)) setValue(id, value);
    await initImage.set(data);
    detectSize();
}

async function sendSelected(kind) {
    const data = await readFile(await (await fetch(images[selected].url)).blob());
    const {prompt, negative_prompt, steps} = readForm();
    const seed = info.all_seeds[Math.max(selected - info.index_of_first_image, 0)];
    await sendImage(data, kind, mode == "txt2img" ? {prompt, negative_prompt, steps, seed} : {});
}

/** What the size fields lead to. */
function showSizes() {
    showHiresSize();
    showUltimate();
    const by = mode == "img2img" && $("size_mode").value == "by";
    $("size_fields").hidden = $("switch_size").hidden = by;
    $("detect_size").hidden = by || mode != "img2img";
    $("scale_by").closest(".slider").hidden = !by;
    $("scaled_size").textContent = by && initImage.value ? `from ${initImage.image.naturalWidth}x${initImage.image.naturalHeight} to ${scaledSize().join("x")}` : "";
}

/** Shows the fields the choices need, and the size after the upscale. */
function showUltimate() {
    const {us_target_size_type: target, us_seams_fix_type: fix, ...form} = readForm();
    const shown = {us_custom_width: target == 1, us_custom_height: target == 1, us_custom_scale: target == 2, us_seams_fix_denoise: fix > 0,
        us_seams_fix_padding: fix > 0, us_seams_fix_width: fix == 1, us_seams_fix_mask_blur: fix > 1};
    for (const [id, value] of Object.entries(shown)) $(id).closest(".slider").hidden = !value;
    let size = "";
    if (usesUltimate() && initImage.value) {
        const {naturalWidth, naturalHeight} = initImage.image;
        const wanted = target == 1 ? [form.us_custom_width, form.us_custom_height]
            : target == 2 ? [naturalWidth, naturalHeight].map(x => Math.ceil(x * form.us_custom_scale / 64) * 64)
            : form.size_mode == "by" ? scaledSize() : [form.width, form.height];
        size = `from ${naturalWidth}x${naturalHeight} to ${wanted.join("x")}`;
    }
    $("ultimate_size").textContent = size;
}

/** As calculate_target_resolution() of A1111. */
function showHiresSize() {
    const {enable_hr, width, height, hr_scale, hr_resize_x: x, hr_resize_y: y} = readForm();
    const scaled = x || y ? [x || Math.floor(y * width / height), y || Math.floor(x * height / width)] : [Math.trunc(width * hr_scale), Math.trunc(height * hr_scale)];
    $("hires_size").textContent = enable_hr ? `from ${width}x${height} to ${scaled.join("x")}` : "";
}

// --- settings from an image ------------------------------------------------------------------------

let overrides = []; // [{label, name, value}]: options for this page only, as in A1111

function showOverrides() {
    $("override_box").hidden = !overrides.length;
    $("overrides").replaceChildren(...overrides.map(item => {
        const button = document.createElement("button");
        button.type = "button";
        button.textContent = `${item.label}: ${item.value} ✕`;
        button.title = "Remove";
        button.addEventListener("click", () => {
            overrides = overrides.filter(x => x != item);
            showOverrides();
            store();
        });
        return button;
    }));
}

/** Fills the page from the text of an image. An empty text means the last generation. */
async function pasteText(text) {
    const {fields, extra, overrides: found, warnings} = await api("kyoko/paste", {text});
    for (const [id, value] of Object.entries(fields)) {
        if (ONLY[mode == "txt2img" ? "img2img" : "txt2img"].includes(id)) continue;
        const isChoice = $(id).tagName == "SELECT";
        if (isChoice && ![...$(id).options].some(x => x.value == value)) warnings.push(`${document.querySelector(`label[for=${id}]`).textContent} ${value} is not available`);
        else setValue(id, value);
    }
    openPanels();
    if (mode == "img2img") setValue("size_mode", "to");
    setExtra(extra);
    overrides = found;
    showOverrides();
    store();
    showMessage(warnings.join("\n"), true);
}

/** Dropping an image on a prompt field puts its text there. The "Read parameters" button then reads it. */
function setupPromptDrop(area) {
    area.addEventListener("dragover", event => event.dataTransfer.types.includes("Files") && event.preventDefault());
    area.addEventListener("drop", attempt(async event => {
        const file = imageFile(event.dataTransfer);
        if (!file) return;
        event.preventDefault();
        const {info} = await api("sdapi/v1/png-info", {image: await readImage(file)});
        if (info) setValue("prompt", info);
        else showMessage("Nothing found in the image.", true);
    }));
}

let pngText = "";

function makeCard(name, content) {
    const card = document.createElement("section"), title = document.createElement("h2");
    card.className = "panel";
    title.textContent = name;
    if (typeof content == "string") {
        const text = document.createElement("p");
        text.textContent = content;
        content = text;
    }
    card.append(title, content);
    return card;
}

/** [[name, value], ...] as a table. Long values get a row of their own. */
function makeTable(parameters) {
    const table = document.createElement("dl");
    table.append(...parameters.map(([name, value]) => {
        const row = document.createElement("div"), key = document.createElement("dt"), content = document.createElement("dd");
        row.classList.toggle("wide", value.length > 24);
        key.textContent = name;
        content.textContent = value;
        row.append(key, content);
        return row;
    }));
    return table;
}

/** Cards for the prompt, the negative prompt and the parameters. A text without parameters stays in one card. */
async function makeInfoCards(info) {
    const parts = await api("kyoko/infotext", {text: info});
    if (!parts.parameters.length) return [makeCard("Text", info)];
    return [parts.prompt && makeCard("Prompt", parts.prompt), parts.negative_prompt && makeCard("Negative prompt", parts.negative_prompt),
        makeCard("Parameters", makeTable(parts.parameters))].filter(Boolean);
}

let pngNumber = 0;

async function showPngInfo(data) {
    const number = ++pngNumber;
    pngText = "";
    $("send_txt2img").disabled = true;
    $("pnginfo_img2img").disabled = $("pnginfo_inpaint").disabled = !data;
    $("pnginfo_entries").replaceChildren();
    $("pnginfo_message").textContent = "";
    if (!data) return;
    try {
        const {info, items} = await api("sdapi/v1/png-info", {image: data});
        const cards = info ? await makeInfoCards(info) : [];
        // other texts in the file, for example of ComfyUI
        cards.push(...Object.entries(items).filter(([, value]) => value !== info).map(([name, value]) => makeCard(name, typeof value == "string" ? value : JSON.stringify(value))));
        if (number != pngNumber) return; // another image was chosen meanwhile
        pngText = info;
        $("pnginfo_message").textContent = cards.length ? "" : "Nothing found in the image.";
        $("pnginfo_entries").replaceChildren(...cards);
        $("send_txt2img").disabled = !info;
    } catch (error) {
        if (number == pngNumber) $("pnginfo_message").textContent = error.message;
    }
}

// --- token counter ---------------------------------------------------------------------------------

let countTimer, countNumber = 0;
function countTokens() {
    clearTimeout(countTimer);
    countTimer = setTimeout(async () => {
        const number = ++countNumber;
        const {prompt, negative_prompt, steps} = readForm();
        const counts = await api("kyoko/token-count", {prompt, negative_prompt, steps: Math.trunc(steps) || 1}).catch(() => ({}));
        if (number != countNumber) return; // a newer one is on its way
        for (const id of ["prompt", "negative_prompt"]) $(`${id}_count`).textContent = counts[id]?.join("/") ?? "";
    }, 300);
}

// --- gallery ---------------------------------------------------------------------------------------

let images = [], selected = 0, info = null;

function select(index) {
    selected = (index + images.length) % images.length;
    const {url, name} = images[selected];
    $("image").src = $("viewer_image").src = url;
    $("image").alt = $("viewer_image").alt = `Image ${selected + 1} of ${images.length}`;
    Object.assign($("download"), {href: url, download: name, hidden: false});
    $("send").hidden = false;
    $("infotext").textContent = info.infotexts[selected] ?? "";
    $("infotext").hidden = !info.infotexts[selected];
    [...$("thumbnails").children].forEach((x, i) => {
        x.setAttribute("aria-pressed", i == selected);
        // scrollIntoView() would move the page too
        if (i == selected) $("thumbnails").scrollLeft = x.offsetLeft - ($("thumbnails").clientWidth - x.offsetWidth) / 2;
    });
}

function showImages(answer) {
    images.forEach(image => URL.revokeObjectURL(image.url));
    info = JSON.parse(answer.info);
    images = answer.images.map((text, i) => {
        const bytes = Uint8Array.from(atob(text), x => x.charCodeAt(0));
        const type = bytes[0] == 0x89 ? "png" : bytes[0] == 0xff ? "jpeg" : "webp";
        const seed = info.all_seeds[i - info.index_of_first_image];
        return {url: URL.createObjectURL(new Blob([bytes], {type: `image/${type}`})), name: `${seed ?? "grid"}.${type}`};
    });
    $("thumbnails").replaceChildren(...(images.length > 1 ? images : []).map(({url}, i) => {
        const button = document.createElement("button"), image = document.createElement("img");
        button.type = "button";
        button.setAttribute("aria-label", `Image ${i + 1}`);
        button.addEventListener("click", () => select(i));
        Object.assign(image, {src: url, alt: ""});
        button.append(image);
        return button;
    }));
    showStage(images.length > 0);
    if (images.length) select(0);
}

function showStage(hasImage) {
    $("image").hidden = !hasImage;
    $("empty").hidden = hasImage;
    $("stage").disabled = !hasImage;
}

/** The seed of the selected image. The grid has the seed of its first image. */
function reuse(id, seeds) {
    if (!info) return;
    setValue(id, info[seeds][Math.max(selected - info.index_of_first_image, 0)] ?? info[seeds][0]);
}

// --- generate --------------------------------------------------------------------------------------

let busy = false;

function setBusy(value) {
    busy = value;
    $("generate").hidden = value;
    $("interrupt").hidden = !value;
    $("interrupt").disabled = false;
    $("interrupt").textContent = "Interrupt";
    checkpoint.disabled = $("refresh_checkpoints").disabled = value;
    $("progress").hidden = !value;
    $("progress_bar").style.width = "0";
    $("progress_text").textContent = value ? "Waiting..." : "";
    if (!value) document.title = "Kyoko Diffusion";
}

const formatTime = seconds => seconds >= 60 ? `${Math.floor(seconds / 60)}m ${Math.round(seconds % 60)}s` : `${Math.round(seconds)}s`;

/** Shows the progress until isDone() or, without it, until the server has nothing to do. */
async function follow(isDone) {
    for (;;) {
        if (isDone?.()) return;
        const found = await api("sdapi/v1/progress").catch(() => null);
        if (isDone?.()) return;
        if (!isDone && !found?.state.job_count) return;
        if (found?.state.job_count) {
            const percent = Math.floor(found.progress * 100);
            const started = found.state.job_no > 0 || found.state.sampling_step > 0;
            $("progress_bar").style.width = `${percent}%`;
            $("progress_text").textContent = started ? `${percent}% ETA: ${formatTime(found.eta_relative)}` : "Starting...";
            document.title = started ? `[${percent}%] Kyoko Diffusion` : "Kyoko Diffusion";
            if (found.current_image) {
                $("image").src = `data:image/png;base64,${found.current_image}`;
                $("image").alt = "Preview";
                $("image").hidden = false;
                $("empty").hidden = $("stage").disabled = true;
            }
        }
        await sleep(500);
    }
}

async function generate() {
    if (busy) return;
    const request = makeRequest();
    if (!request) return;
    store();
    showMessage("");
    setBusy(true);
    for (const id of ["thumbnails", "time"]) $(id).replaceChildren();
    $("infotext").hidden = $("download").hidden = $("send").hidden = true;
    $("stage").disabled = true;
    const start = performance.now();
    let done = false;
    const progress = follow(() => done);
    try {
        const answer = await api(`sdapi/v1/${mode}`, request);
        done = true;
        showImages(answer);
        showMessage((info.warnings ?? []).join("\n"), true);
        $("time").textContent = `Time taken: ${((performance.now() - start) / 1000).toFixed(1)} sec.`;
    } catch (error) {
        done = true;
        showStage(false);
        images = [];
        info = null;
        showMessage(error.message);
    }
    setBusy(false);
    await progress;
}

async function interrupt() {
    if (!busy) return;
    $("interrupt").textContent = "Interrupting...";
    $("interrupt").disabled = true;
    await api("sdapi/v1/interrupt", {});
}

// --- checkpoints -----------------------------------------------------------------------------------

const checkpoint = setupPicker($("checkpoint_picker"), attempt(changeCheckpoint));

async function loadCheckpoints() {
    const [models, options] = await Promise.all([api("kyoko/checkpoints"), api("sdapi/v1/options")]);
    checkpoint.items = models.map(x => ({value: x.title, text: x.title, kind: x.kind, note: x.problem}));
    // the title gets a hash when the file is loaded for the first time
    const name = text => (text ?? "").replace(/\s*\[[^\]]+\]\s*$/, "");
    const current = models.find(x => x.title == options.sd_model_checkpoint) ?? models.find(x => name(x.title) == name(options.sd_model_checkpoint));
    checkpoint.value = current?.title ?? "";
    checkpoint.disabled = busy;
}

async function changeCheckpoint() {
    const title = checkpoint.value;
    showMessage("");
    checkpoint.disabled = $("generate").disabled = true;
    $("generate").textContent = "Loading model...";
    try {
        await api("sdapi/v1/options", {sd_model_checkpoint: title});
    } finally {
        $("generate").disabled = false;
        $("generate").textContent = "Generate";
        await loadCheckpoints();
    }
    countTokens();
}

// --- LoRA cards ------------------------------------------------------------------------------------

let cards = [], ascending = true;

async function loadCards() {
    const found = await api("kyoko/loras");
    cards = found.cards;
    const folders = [...new Set(cards.map(x => x.folder))].sort();
    const before = $("lora_folder").value;
    $("lora_folder").replaceChildren(new Option("All folders", ""), ...folders.filter(Boolean).map(x => new Option(x)));
    $("lora_folder").value = folders.includes(before) ? before : "";
    $("lora_folder").hidden = !folders.some(Boolean);
    $("lora_cards").classList.toggle("pictures", cards.some(x => x.preview));
    showCards();
}

function showCards() {
    const words = $("lora_search").value.toLowerCase().split(/\s+/).filter(Boolean);
    const folder = $("lora_folder").value, key = $("lora_sort").value;
    const shown = cards.filter(card => {
        const text = `${card.folder}/${card.name} ${card.prompt} ${card.description} ${card.kind}`.toLowerCase();
        return words.every(word => text.includes(word)) && (!folder || card.folder == folder || card.folder.startsWith(`${folder}/`));
    });
    if (key == "name") shown.sort((a, b) => a.name.localeCompare(b.name, undefined, {numeric: true, sensitivity: "base"}));
    else if (key != "path") shown.sort((a, b) => a[key] - b[key]); // the server sorts by path
    if (!ascending) shown.reverse();

    $("lora_cards").replaceChildren(...shown.map(card => {
        const button = document.createElement("button"), text = document.createElement("span"), name = document.createElement("span");
        button.type = "button";
        button.className = "card";
        button.title = card.prompt;
        button.dataset.prompt = card.prompt;
        if (card.preview) {
            const image = document.createElement("img");
            Object.assign(image, {loading: "lazy", alt: "", src: `kyoko/loras/preview?name=${encodeURIComponent(card.name)}&t=${card.preview}`});
            button.append(image);
        }
        text.className = "card-text";
        Object.assign(name, {className: "card-name", textContent: card.name});
        text.append(name);
        if (card.description) {
            const description = document.createElement("span");
            Object.assign(description, {className: "card-description", textContent: card.description});
            text.append(description);
        }
        button.append(text, makeBadge(card.kind));
        if (!card.usable) {
            button.classList.add("unusable");
            button.setAttribute("aria-disabled", "true");
            const reason = document.createElement("span");
            Object.assign(reason, {className: "card-description", textContent: `Made for ${card.kind}. Kyoko only runs SDXL.`});
            text.append(reason);
        }
        button.addEventListener("click", () => {
            if (!card.usable) return;
            setValue("prompt", toggleNetwork($("prompt").value, card.prompt));
            if (card.negative_prompt) setValue("negative_prompt", toggleNetwork($("negative_prompt").value, card.negative_prompt, true));
        });
        return button;
    }));
    const unusable = shown.filter(x => !x.usable).length;
    $("lora_count").textContent = (cards.length ? `${shown.length} of ${cards.length}` : "No LoRA found. Start the server with --lora-dir.")
        + (unusable ? `, ${unusable} not for SDXL` : "");
    markCards();
}

function markCards() {
    for (const card of $("lora_cards").children) {
        const used = hasNetwork($("prompt").value, card.dataset.prompt);
        card.classList.toggle("used", used);
        card.setAttribute("aria-pressed", used);
    }
}

// --- start -----------------------------------------------------------------------------------------

function connect() {
    document.querySelectorAll(".tabs").forEach(setupTabs);
    document.querySelectorAll(".slider").forEach(setupSlider);
    buildSettings($("options"));

    $("generate").addEventListener("click", generate);
    $("interrupt").addEventListener("click", attempt(interrupt));
    $("settings").addEventListener("submit", event => event.preventDefault());
    document.addEventListener("keydown", event => {
        if (event.key == "Enter" && (event.ctrlKey || event.metaKey) && !$("page_generate").hidden) {
            event.preventDefault();
            generate();
        } else if (event.key == "Escape" && !$("viewer").open) {
            attempt(interrupt)();
        }
    });
    initImage = setupImageField($("init_image"), () => {
        mask.reset();
        showSizes();
    });
    maskImage = setupImageField($("mask_image"), () => {});
    mask = setupMask(initImage, $("mask_tools"), $("brush"));
    document.querySelectorAll("[name=kind]").forEach(x => x.addEventListener("change", showKind));
    $("detect_size").addEventListener("click", detectSize);
    for (const name of ["txt2img", "img2img"]) $(`tab_${name}`).addEventListener("click", () => setMode(name));
    for (const kind of ["img2img", "inpaint"]) {
        $(`send_${kind}`).addEventListener("click", attempt(() => sendSelected(kind)));
        $(`pnginfo_${kind}`).addEventListener("click", attempt(async () => {
            await sendImage(pngImage.value, kind);
            if (pngText) await pasteText(pngText);
            detectSize();
        }));
    }
    const pngImage = setupImageField($("pnginfo_image"), showPngInfo);
    $("send_txt2img").addEventListener("click", attempt(async () => {
        $("tab_txt2img").click();
        $("tab_generation").click();
        await pasteText(pngText);
    }));
    $("paste").addEventListener("click", attempt(() => pasteText($("prompt").value)));
    for (const id of ["hr_prompt", "hr_negative_prompt"]) attachSuggestions($(id), id != "hr_prompt");
    for (const id of ["prompt", "negative_prompt"]) {
        setupPromptDrop($(id));
        attachSuggestions($(id), id != "prompt");
        $(id).addEventListener("keydown", event => {
            if (!(event.ctrlKey || event.metaKey) || !["ArrowUp", "ArrowDown"].includes(event.key)) return;
            event.preventDefault();
            const {text, start, end} = editAttention($(id).value, $(id).selectionStart, $(id).selectionEnd, event.key == "ArrowUp");
            if (text != $(id).value) setValue(id, text);
            $(id).setSelectionRange(start, end);
        });
        $(id).addEventListener("input", countTokens);
    }
    $("prompt").addEventListener("input", markCards);
    $("steps").addEventListener("input", countTokens);
    $("page_generate").addEventListener("input", () => {
        showSizes();
        store();
    });
    for (const id of ["enable_hr", "dt_enabled", "us_enabled"]) $(id).addEventListener("change", openPanels);
    $("clear_prompt").addEventListener("click", () => {
        if (!confirm("Delete prompt?")) return;
        setValue("prompt", "");
        setValue("negative_prompt", "");
    });

    $("switch_size").addEventListener("click", () => {
        const width = $("width").value;
        setValue("width", $("height").value);
        setValue("height", width);
    });
    $("random_seed").addEventListener("click", () => setValue("seed", -1));
    $("random_subseed").addEventListener("click", () => setValue("subseed", -1));
    $("reuse_seed").addEventListener("click", () => reuse("seed", "all_seeds"));
    $("reuse_subseed").addEventListener("click", () => reuse("subseed", "all_subseeds"));
    $("seed_extra").addEventListener("change", () => {
        setExtra($("seed_extra").checked);
        store();
    });

    const step = move => images.length && select(selected + move);
    const keys = event => {
        const move = {ArrowRight: 1, ArrowLeft: -1}[event.key];
        if (move) step(move);
    };
    $("gallery").addEventListener("keydown", keys);
    $("viewer").addEventListener("keydown", keys);
    $("stage").addEventListener("click", () => $("viewer").showModal());
    $("viewer_image").addEventListener("click", () => $("viewer").close());
    $("viewer_close").addEventListener("click", () => $("viewer").close());
    $("viewer_previous").addEventListener("click", () => step(-1));
    $("viewer_next").addEventListener("click", () => step(1));

    $("refresh_checkpoints").addEventListener("click", attempt(async () => {
        await api("sdapi/v1/refresh-checkpoints", {});
        await loadCheckpoints();
    }));
    $("refresh_loras").addEventListener("click", attempt(async () => {
        await api("sdapi/v1/refresh-loras", {});
        await Promise.all([loadCards(), loadSuggestLists()]);
    }));
    for (const id of ["lora_search", "lora_folder", "lora_sort"]) $(id).addEventListener("input", showCards);
    $("lora_direction").addEventListener("click", () => {
        ascending = !ascending;
        $("lora_direction").textContent = ascending ? "↑" : "↓";
        showCards();
    });
    $("tab_settings").addEventListener("click", attempt(async () => {
        $("settings_message").textContent = "";
        showSettings(await api("sdapi/v1/options"));
    }));
    $("apply_settings").addEventListener("click", async () => {
        const values = readSettings();
        if (!values) return;
        try {
            await api("sdapi/v1/options", values);
            setSuggestOptions(await api("sdapi/v1/options"));
            $("settings_message").textContent = "Settings saved.";
            $("settings_message").className = "";
        } catch (error) {
            $("settings_message").textContent = error.message;
            $("settings_message").className = "error";
        }
        countTokens();
    });
}

async function start() {
    connect();
    const [samplers, schedulers, latentModes, upscalers] = await Promise.all(
        ["samplers", "schedulers", "latent-upscale-modes", "upscalers"].map(name => api(`sdapi/v1/${name}`)));
    const fill = (id, names) => $(id).replaceChildren(...names.map(x => new Option(x)));
    const samplerNames = samplers.map(x => x.name), schedulerNames = schedulers.map(x => x.label);
    fill("sampler_name", samplerNames);
    fill("scheduler", schedulerNames);
    fill("hr_sampler_name", [SAME.hr_sampler_name, ...samplerNames]);
    fill("hr_scheduler", [SAME.hr_scheduler, ...schedulerNames]);
    fill("hr_upscaler", [...latentModes, ...upscalers].map(x => x.name));
    fill("us_upscaler", upscalers.map(x => x.name));
    setChoices("upscaler_for_img2img", upscalers.map(x => x.name));
    defaults = readForm();
    showMode("txt2img");
    showKind();
    restore();
    countTokens();
    await Promise.all([loadCheckpoints(), loadCards(), loadSuggestLists(), loadTags(), api("sdapi/v1/options").then(setSuggestOptions)]);

    // the page was reloaded during a run
    if ((await api("sdapi/v1/progress?skip_current_image=true")).state.job_count && !busy) {
        setBusy(true);
        await follow();
        setBusy(false);
        showStage(false);
        showMessage("The images of the run that was active are in the output folder.", true);
    }
}

attempt(start)();
