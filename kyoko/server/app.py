"""The addresses under /sdapi/v1.

Ported from AUTOMATIC1111/stable-diffusion-webui modules/api/api.py,
extensions-builtin/Lora/scripts/lora_script.py, network.py (AGPL-3.0).
"""

from __future__ import annotations

import json
import logging
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from kyoko.engine.infotext import parse_infotext, read_infotext
from kyoko.engine.lora import LoraFile
from kyoko.engine.schedule import SAMPLERS, SCHEDULERS
from kyoko.engine.upscale import LATENT_MODES
from kyoko.server import models
from kyoko.server.images import decode_image, encode_image, image_grid, preview_images
from kyoko.server.scripts import THRESHOLD, ULTIMATE
from kyoko.server.service import RequestError, Service
from kyoko.server.web import add_web

log = logging.getLogger("kyoko")
LOCAL = ("127.0.0.1", "localhost")
METADATA_ORDER = {"ss_sd_model_name": 1, "ss_resolution": 2, "ss_clip_skip": 3, "ss_num_train_images": 10, "ss_tag_frequency": 20}


def lora_metadata(file: LoraFile) -> dict:
    """Entries that hold JSON are decoded."""
    result = {}
    for key, value in sorted(file.metadata.items(), key=lambda x: METADATA_ORDER.get(x[0], 999)):
        if value[:1] == "{":
            try:
                value = json.loads(value)
            except ValueError:
                pass
        result[key] = value
    return result


def create_app(service: Service, local_only: bool = True) -> FastAPI:
    """local_only: refuse requests for another host name, so that a web page cannot reach the server by DNS rebinding."""
    app = FastAPI(title="kyoko-diffusion-webui")
    if local_only:
        app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(LOCAL))

    @app.exception_handler(RequestError)
    async def known_error(request: Request, error: RequestError):
        return JSONResponse({"error": "HTTPException", "detail": error.detail, "body": "", "errors": error.detail}, error.status)

    @app.middleware("http")
    async def other_errors(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as error:
            log.exception("%s %s", request.method, request.url.path)
            return JSONResponse({"error": type(error).__name__, "detail": "", "body": "", "errors": str(error)}, 500)

    @app.post("/sdapi/v1/txt2img", response_model=models.Txt2ImgResponse)
    def txt2img(request: models.Txt2ImgRequest):
        images, info, options = service.txt2img(request)
        images = [encode_image(image, options) for image in images] if request.send_images in (True, None) else []
        return {"images": images, "parameters": request.model_dump(), "info": info}

    @app.post("/sdapi/v1/img2img", response_model=models.Img2ImgResponse)
    def img2img(request: models.Img2ImgRequest):
        images, info, options = service.img2img(request)
        images = [encode_image(image, options) for image in images] if request.send_images in (True, None) else []
        if not request.include_init_images:
            request.init_images = request.mask = None
        return {"images": images, "parameters": request.model_dump(), "info": info}

    @app.get("/sdapi/v1/progress", response_model=models.ProgressResponse)
    def progress(skip_current_image: bool = False):
        state, options = service.state, service.options
        done, left = state.progress()
        image, preview = None, state.preview
        if preview is not None and not skip_current_image and options["live_previews_enable"] and options["show_progress_every_n_steps"] != -1:
            image = encode_image(image_grid(preview_images(preview), len(preview), options), {**options.data, "samples_format": "png"})
        return {"progress": done, "eta_relative": left, "state": state.as_dict(), "current_image": image, "textinfo": None}

    @app.post("/sdapi/v1/interrupt")
    def interrupt():
        service.state.stop = True
        return {}

    @app.get("/sdapi/v1/options")
    def get_options():
        return service.options.data

    @app.post("/sdapi/v1/options")
    def set_options(values: dict[str, Any]):
        service.set_options(values)

    @app.get("/sdapi/v1/samplers", response_model=list[models.SamplerItem])
    def samplers():
        return [{"name": s.label, "aliases": s.aliases, "options": {k: str(v) for k, v in s.options.items()}} for s in SAMPLERS]

    @app.get("/sdapi/v1/schedulers", response_model=list[models.SchedulerItem])
    def schedulers():
        return [{"name": s.name, "label": s.label, "aliases": s.aliases or None, "default_rho": s.default_rho,
                 "need_inner_model": s.needs_model} for s in SCHEDULERS]

    @app.get("/sdapi/v1/upscalers", response_model=list[models.UpscalerItem])
    def upscalers():
        return [{"name": x.name, "model_name": None, "model_path": str(x.path) if x.path else None, "model_url": None, "scale": x.scale}
                for x in list(service.upscalers.items.values())]

    @app.get("/sdapi/v1/scripts")
    def scripts():
        return {"txt2img": [THRESHOLD.lower()], "img2img": [ULTIMATE.lower(), THRESHOLD.lower()]}

    @app.get("/sdapi/v1/latent-upscale-modes", response_model=list[models.LatentUpscalerModeItem])
    def latent_upscale_modes():
        return [{"name": name} for name in LATENT_MODES]

    @app.get("/sdapi/v1/sd-models", response_model=list[models.SDModelItem])
    def sd_models():
        return [{"title": x.title, "model_name": x.model_name, "hash": x.hash, "sha256": x.sha256, "filename": str(x.path),
                 "config": x.config} for x in service.checkpoints.items]

    @app.post("/sdapi/v1/refresh-checkpoints")
    def refresh_checkpoints():
        service.checkpoints.refresh()

    @app.get("/sdapi/v1/loras")
    def loras():
        files = service.loras.files.values() if service.loras else ()
        return [{"name": x.name, "alias": x.alias, "path": str(x.path), "metadata": lora_metadata(x)} for x in files]

    @app.post("/sdapi/v1/refresh-loras")
    def refresh_loras():
        if service.loras:
            with service.lock:
                service.loras.refresh()

    @app.post("/sdapi/v1/png-info", response_model=models.PNGInfoResponse)
    def png_info(request: models.PNGInfoRequest):
        text, items = read_infotext(decode_image(request.image))
        items = {k: v.decode("utf8", errors="replace") if isinstance(v, bytes) else v for k, v in items.items()}
        return {"info": text or "", "items": items, "parameters": parse_infotext(text or "")}

    add_web(app, service)
    return app
