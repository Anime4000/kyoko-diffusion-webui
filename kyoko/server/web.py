"""The web page, and what it needs besides the A1111 API: LoRA cards and the token counter.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/ui_extra_networks.py, extra_networks.py, ui.py,
sd_hijack.py, extensions-builtin/Lora/ui_extra_networks_lora.py, network.py (AGPL-3.0),
and DominikDoom/a1111-sd-webui-tagcomplete scripts/tag_autocomplete_helper.py (MIT).
"""

from __future__ import annotations

import json
import logging
import math
import urllib.parse
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from kyoko.config import EngineSettings
from kyoko.engine.infotext import list_parameters, parse_infotext, split_infotext
from kyoko.engine.lora import LoraFile, LoraLibrary, parse_prompts
from kyoko.prompt import parser
from kyoko.prompt.chunks import tokenize_line
from kyoko.server.kinds import USABLE, lora_file_kind
from kyoko.server.scripts import threshold_from_infotext
from kyoko.server.service import RequestError, Service, fields_from_infotext, options_from_infotext

log = logging.getLogger("kyoko")
FOLDER = Path(__file__).parent / "static"
PREVIEW_TYPES = ("png", "jpg", "jpeg", "webp", "gif")
CHUNK = 75


# --- LoRA cards -----------------------------------------------------------------------------------

def lora_version(file: LoraFile) -> str:
    """What the file says about itself. A file without metadata is "Unknown"."""
    if str(file.metadata.get("ss_base_model_version", "")).startswith("sdxl_"):
        return "SDXL"
    if str(file.metadata.get("ss_v2", "")) == "True":
        return "SD2"
    return "SD1" if file.metadata else "Unknown"


def find_preview(file: LoraFile) -> Path | None:
    """name.png or name.preview.png next to the LoRA."""
    base = str(file.path.with_suffix(""))
    for kind in PREVIEW_TYPES:
        for path in (Path(f"{base}.{kind}"), Path(f"{base}.preview.{kind}")):
            if path.is_file():
                return path
    return None


def user_metadata(file: LoraFile) -> dict:
    """name.json, as written by A1111's card editor."""
    path = file.path.with_suffix(".json")
    try:
        found = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}
    except (OSError, ValueError) as error:
        log.warning("%s: %s", path, error)
        return {}
    return found if isinstance(found, dict) else {}


def find_description(file: LoraFile) -> str | None:
    base = str(file.path.with_suffix(""))
    for path in (Path(f"{base}.txt"), Path(f"{base}.description.txt")):
        if path.is_file():
            return path.read_text(encoding="utf-8", errors="replace")
    return None


def lora_card(library: LoraLibrary, file: LoraFile) -> dict:
    user, stat, preview = user_metadata(file), file.path.stat(), find_preview(file)
    name = file.name if file.alias.lower() in library.ambiguous else file.alias
    prompt = f"<lora:{name}:{user.get('preferred weight') or 1}>"
    if text := user.get("activation text"):
        prompt += f" {text}"
    negative = f"({user['negative text']}:1)" if user.get("negative text") else ""
    folder = file.path.parent.relative_to(library.folder).as_posix()
    description = user.get("description")
    version = user.get("sd version") if user.get("sd version") in ("SD1", "SD2", "SDXL") else None  # set by hand in A1111
    return {
        "name": file.name, "folder": "" if folder == "." else folder, "prompt": prompt, "negative_prompt": negative,
        "description": (find_description(file) if description is None else description) or "",
        "version": user.get("sd version") if user.get("sd version") in ("SD1", "SD2", "SDXL", "Unknown") else lora_version(file),
        "kind": version.replace("SD1", "SD1.5") if version else lora_file_kind(file.path, file.metadata),
        "preview": preview.stat().st_mtime if preview else None,  # changes when the picture does
        "modified": stat.st_mtime, "created": stat.st_ctime,
    }


# --- lists for the tag completion -------------------------------------------------------------------

def find_wildcards(folder: Path | None) -> dict[str, Path]:
    """{"hair/colors": path} for every text file."""
    files = sorted(Path(folder).rglob("*.txt")) if folder else []
    return {path.relative_to(folder).with_suffix("").as_posix(): path for path in files if path.name != "put wildcards here.txt"}


def completions(service: Service) -> dict:
    loras = []
    for file in list(service.loras.files.values()) if service.loras else []:
        card = lora_card(service.loras, file)
        if card["kind"] in USABLE:
            query = urllib.parse.urlencode({"name": file.name, "t": card["preview"]})
            loras.append([file.path.relative_to(service.loras.folder).as_posix(), file.path.stem.lower(),
                          user_metadata(file).get("preferred weight") or 0, f"kyoko/loras/preview?{query}" if card["preview"] else None])
    embeddings = [e for e in list(service.pipeline.embeddings.by_name.values())  # not those inside a LoRA file
                  if e.path and e.path.is_relative_to(service.embeddings)] if service.pipeline and service.embeddings else []
    return {"loras": loras, "embeddings": [[e.path.name, e.path.stem.lower()] for e in embeddings],
            "wildcards": [[name, f"{name}.txt".lower()] for name in find_wildcards(service.wildcards)]}


# --- settings from the text of an image -----------------------------------------------------------

# request field -> type of the page's field
PAGE_FIELDS = {
    "prompt": str, "negative_prompt": str, "steps": int, "sampler_name": str, "scheduler": str, "cfg_scale": float, "width": int, "height": int,
    "batch_size": int, "seed": int, "subseed": int, "subseed_strength": float, "seed_resize_from_w": int, "seed_resize_from_h": int,
    "enable_hr": bool, "denoising_strength": float, "hr_scale": float, "hr_upscaler": str, "hr_second_pass_steps": int, "hr_resize_x": int,
    "hr_resize_y": int, "hr_sampler_name": str, "hr_scheduler": str, "hr_prompt": str, "hr_negative_prompt": str,
    "mask_blur": int, "inpainting_mask_invert": int, "inpainting_fill": int, "inpaint_full_res": int, "inpaint_full_res_padding": int,
}
NOT_SUPPORTED = {  # entries that change an image, and the value that does not
    "VAE": None, "VAE Encoder": "Full", "VAE Decoder": "Full", "Token merging ratio": None, "Tiling": None, "Face restoration": None,
    "Hypernet": None, "Refiner": None, "FP8 weight": "Disable", "Script": None, "ControlNet 0": None, "ADetailer model": None,
    "Hires checkpoint": "Use same checkpoint",
}


def paste(text: str, service: Service) -> dict:
    """What the page fills in for the text of an image. It takes the fields of the open tab."""
    values = parse_infotext(text)
    values = {**values, "Seed resize from-1": values.get("Seed resize from-2"), "Seed resize from-2": values.get("Seed resize from-1")}
    if "Steps" not in values:
        raise RequestError(422, "No generation parameters found in the text")
    fields = {}
    for name, value in fields_from_infotext(values).items():
        if name in PAGE_FIELDS:
            try:
                fields[name] = PAGE_FIELDS[name](float(value)) if PAGE_FIELDS[name] is int else PAGE_FIELDS[name](value)
            except (TypeError, ValueError):
                pass  # as A1111: the field keeps its value
    threshold = threshold_from_infotext(values)
    fields.update({"dt_enabled": bool(threshold), **{f"dt_{name}": value for name, value in threshold.items()}})
    # A1111 does not change the checkpoint either ("Disregard checkpoint information from pasted infotext")
    overrides = [{"label": label, "name": name, "value": value} for label, name, value in options_from_infotext(values, service.options)
                 if name != "sd_model_checkpoint"]

    warnings = [f"{name} is not supported: {values[name]}" for name, harmless in NOT_SUPPORTED.items() if values.get(name) not in (None, harmless)]
    if "Ultimate SD upscale upscaler" in values:
        warnings.append("The image was enlarged with Ultimate SD upscale. Its size is filled in, the settings of the upscale are not.")
    current = service.checkpoints.find(service.options["sd_model_checkpoint"])
    if values.get("Model hash") and current and current.hash and values["Model hash"] != current.hash:
        warnings.insert(0, f"The image was made with another checkpoint: {values.get('Model', '')} [{values['Model hash']}]")
    return {"fields": fields, "extra": values.get("Variation seed") is not None or values.get("Seed resize from-1") is not None,
            "overrides": overrides, "warnings": warnings}


class PasteRequest(BaseModel):
    text: str = ""


# --- token counter --------------------------------------------------------------------------------

def count_tokens(text: str, steps: int, tokenizer, settings: EngineSettings, find_embedding, positive=True) -> tuple[int, int]:
    """(tokens, places). With prompt editing, of the longest version."""
    texts = [text]
    try:
        texts, _ = parse_prompts(texts)
        flat = parser.get_multicond_prompt_list(texts)[1] if positive else texts
        schedules = parser.get_learned_conditioning_prompt_schedules(flat, steps)
    except Exception:  # half-written prompts can fail
        schedules = [[[steps, texts[0]]]]
    count = max(tokenize_line(part, tokenizer, settings, find_embedding)[1] for schedule in schedules for _, part in schedule)
    return count, math.ceil(max(count, 1) / CHUNK) * CHUNK


class CountRequest(BaseModel):
    prompt: str = ""
    negative_prompt: str = ""
    steps: int = 20


# --- addresses ------------------------------------------------------------------------------------

class Files(StaticFiles):
    """The browser asks each time whether a file changed. Otherwise an update shows old code."""

    async def get_response(self, path, scope):
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


def add_web(app: FastAPI, service: Service):
    @app.get("/kyoko/loras")
    def loras():
        cards = [lora_card(service.loras, file) for file in list(service.loras.files.values())] if service.loras else []
        return {"cards": [{**card, "usable": card["kind"] in USABLE} for card in cards]}

    @app.get("/kyoko/checkpoints")
    def checkpoints():
        """Also the files that cannot be used, with the reason."""
        return [{"title": x.title, "kind": x.kind, "problem": x.problem} for x in [*service.checkpoints.items, *service.checkpoints.others]]

    @app.get("/kyoko/loras/preview")
    def preview(name: str):
        file = service.loras.files.get(name) if service.loras else None
        path = find_preview(file) if file else None
        if path is None:
            raise RequestError(404, "No preview")
        return FileResponse(path)

    @app.get("/kyoko/completions")
    def completion_lists():
        return completions(service)

    @app.get("/kyoko/wildcards")
    def wildcard(name: str):
        path = find_wildcards(service.wildcards).get(name)
        if path is None:
            raise RequestError(404, "No such wildcard")
        return PlainTextResponse(path.read_text(encoding="utf-8", errors="replace"))

    @app.post("/kyoko/infotext")
    def infotext(request: PasteRequest):
        """The parts of an image text, for PNG Info."""
        prompt, negative, settings = split_infotext(request.text)
        return {"prompt": prompt, "negative_prompt": negative, "parameters": list_parameters(settings)}

    @app.post("/kyoko/paste")
    def paste_text(request: PasteRequest):
        text = request.text.strip()
        if not text:
            try:
                text = (service.out / "params.txt").read_text(encoding="utf-8")
            except FileNotFoundError:
                raise RequestError(404, "There is no last generation yet") from None
        return paste(text, service)

    @app.post("/kyoko/token-count")
    def token_count(request: CountRequest):
        pipeline = service.pipeline
        if pipeline is None:  # a checkpoint is being loaded
            return {"prompt": None, "negative_prompt": None}
        settings, steps = service.options.engine_settings(), min(max(request.steps, 1), 150)
        common = steps, pipeline.tokenizers[0], settings, pipeline.embeddings.find
        return {"prompt": count_tokens(request.prompt, *common), "negative_prompt": count_tokens(request.negative_prompt, *common, positive=False)}

    app.mount("/", Files(directory=FOLDER, html=True))  # last: it takes every other address
