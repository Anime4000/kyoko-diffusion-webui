/* The Settings page. Names and texts are those of A1111. */

const SECTIONS = [
    ["Stable Diffusion", [
        ["CLIP_stop_at_last_layers", "Clip skip", "whole", {min: 1, max: 12}, "SDXL ignores this unless \"Clip skip SDXL\" is on."],
        ["sdxl_clip_l_skip", "Clip skip SDXL", "check", null, "Enable Clip skip for the secondary clip model in sdxl."],
        ["randn_source", "Random number generator source", ["GPU", "CPU", "NV"], null, "Changes seeds drastically. Use CPU to produce the same picture across different videocard vendors. NV gives the pictures of NVidia videocards. A1111 starts with GPU."],
        ["emphasis", "Emphasis mode", ["None", "Ignore", "Original", "No norm"], null, "How (more:1.1) and (less:0.9) in the prompt work."],
        ["comma_padding_backtrack", "Prompt word wrap length limit", "whole", {min: 0, max: 74}, "In tokens."],
    ]],
    ["Sampler parameters", [
        ["eta_ancestral", "Eta for k-diffusion samplers", "number", {min: 0, max: 1}, "Noise multiplier for ancestral and SDE samplers."],
        ["eta_noise_seed_delta", "Eta noise seed delta", "whole", {}, "ENSD. Does not improve anything, just produces different results for ancestral samplers."],
        ["s_noise", "sigma noise", "number", {min: 0}, "Amount of additional noise to counteract loss of detail during sampling."],
        ["sigma_min", "sigma min", "number", {min: 0}, "0 = the value of the model."],
        ["sigma_max", "sigma max", "number", {min: 0}, "0 = the value of the model."],
        ["rho", "rho", "number", {min: 0}, "0 = default (7 for karras, 1 for polyexponential)."],
        ["always_discard_next_to_last_sigma", "Always discard next-to-last sigma", "check"],
        ["sgm_noise_multiplier", "SGM noise multiplier", "check", null, "Match initial noise to official SDXL implementation. Only useful for reproducing images."],
        ["sd_noise_schedule", "Noise schedule for sampling", ["Default", "Zero Terminal SNR"], null, "For use with zero terminal SNR trained models."],
    ]],
    ["Hires fix and upscaling", [
        ["img2img_extra_noise", "Extra noise multiplier for img2img and hires fix", "number", {min: 0, max: 1}, "0 = disabled. Should be lower than denoising strength."],
        ["ESRGAN_tile", "Tile size for ESRGAN upscalers", "whole", {min: 0, max: 512}, "0 = no tiling."],
        ["ESRGAN_tile_overlap", "Tile overlap for ESRGAN upscalers", "whole", {min: 0, max: 48}, "Low values = visible seam."],
    ]],
    ["Optimizations", [
        ["s_min_uncond", "Negative Guidance minimum sigma", "number", {min: 0, max: 15}, "Skips the negative prompt for some steps when the image is almost ready. 0 = off."],
        ["pad_cond_uncond", "Pad prompt/negative prompt", "check", null, "Faster when prompt and negative prompt have different lengths. Changes seeds."],
    ]],
    ["Tag Autocomplete", [
        ["tac_active", "Enable Tag Autocompletion", "check", null, "Type < for LoRAs and embeddings, __ for wildcards, * to search inside words."],
        ["tac_activeIn.negativePrompts", "Active in negative prompts", "check"],
        ["tac_maxResults", "Maximum results", "whole", {min: 1}],
        ["tac_showAllResults", "Show all results", "check"],
        ["tac_alias.searchByAlias", "Search by alias", "check"],
        ["tac_useLoras", "Search for Loras", "check"],
        ["tac_useEmbeddings", "Search for embeddings", "check"],
        ["tac_useWildcards", "Search for wildcards", "check"],
        ["tac_sortWildcardResults", "Sort wildcard file contents alphabetically", "check"],
        ["tac_replaceUnderscores", "Replace underscores with spaces on insertion", "check"],
        ["tac_escapeParentheses", "Escape parentheses on insertion", "check"],
        ["tac_appendComma", "Append comma on tag autocompletion", "check"],
        ["tac_appendSpace", "Append space on tag autocompletion", "check"],
        ["tac_frequencySort", "Locally record tag usage and sort frequent tags higher", "check", null, "Recorded in this browser. Starts after 3 uses."],
    ]],
    ["Saving images", [
        ["samples_format", "File format for images", ["png", "jpg", "webp"]],
        ["jpeg_quality", "Quality for saved jpeg images", "whole", {min: 1, max: 100}],
        ["webp_lossless", "Use lossless compression for webp images", "check"],
        ["samples_save", "Always save all generated images", "check"],
        ["grid_save", "Always save all generated image grids", "check"],
        ["return_grid", "Show grid in gallery", "check"],
        ["live_previews_enable", "Show live previews of the created image", "check"],
    ]],
];

function makeOption([name, label, kind, limits, help]) {
    const box = document.createElement("div");
    box.className = "option";
    const title = document.createElement("label");
    title.htmlFor = `option_${name}`;
    let input;
    if (Array.isArray(kind)) {
        input = document.createElement("select");
        input.append(...kind.map(x => new Option(x)));
    } else {
        input = document.createElement("input");
        input.type = kind == "check" ? "checkbox" : "number";
        if (kind != "check") Object.assign(input, {step: kind == "whole" ? 1 : "any", required: true}, limits);
    }
    input.id = title.htmlFor;
    if (kind == "check") {
        title.className = "check";
        title.append(input, label);
        box.append(title);
    } else {
        title.className = "field";
        title.append(label);
        box.append(title, input);
    }
    if (help) {
        const text = document.createElement("small");
        text.textContent = help;
        text.id = `help_${name}`;
        input.setAttribute("aria-describedby", text.id);
        box.append(text);
    }
    return box;
}

const all = SECTIONS.flatMap(([, options]) => options);
const input = name => document.getElementById(`option_${name}`);

export function buildSettings(parent) {
    for (const [title, options] of SECTIONS) {
        const section = document.createElement("section");
        section.className = "panel";
        const heading = document.createElement("h2");
        heading.textContent = title;
        section.append(heading, ...options.map(makeOption));
        parent.append(section);
    }
}

export function showSettings(values) {
    for (const [name, , kind] of all) {
        if (kind == "check") {
            input(name).checked = values[name];
            continue;
        }
        // a value that is not in the list, such as "jpeg", must not be lost
        if (Array.isArray(kind) && ![...input(name).options].some(x => x.value == values[name])) input(name).add(new Option(values[name]));
        input(name).value = values[name];
    }
}

/** Returns null and shows the browser's message if a number is not allowed. */
export function readSettings() {
    const values = {};
    for (const [name, , kind] of all) {
        if (!input(name).reportValidity()) return null;
        values[name] = kind == "check" ? input(name).checked : Array.isArray(kind) ? input(name).value : Number(input(name).value);
    }
    return values;
}
