# kyoko-diffusion-webui

SDXL image generator with an A1111-style web UI and its own engine.
Target: the same image as A1111 for the same prompt, seed and settings.

Status: early development. txt2img works from the command line and over an A1111-style HTTP API.

| Part | State |
|---|---|
| Prompt parser, chunks, emphasis, tokenizers | Done, matches A1111 |
| Noise and sigma schedules | Done, matches A1111 |
| UNet, VAE, text encoders, samplers, LoRA | Done, each part matches A1111 |
| Whole images compared with a running A1111 | Planned |
| HTTP API: txt2img, progress, interrupt, options, lists, PNG info | Done |
| Web UI, tag complete | Planned |

## Use

```
.venv\Scripts\python -m kyoko.cli --ckpt model.safetensors --prompt "a lighthouse at sunset" --lora-dir path\to\Lora
```

Images are written to `outputs/`. `--help` lists all options. A1111 settings are set with `--set`, for example `--set randn_source=CPU`.

### API

```
.venv\Scripts\python -m kyoko.server --ckpt-dir path\to\Stable-diffusion --lora-dir path\to\Lora
```

Address: `http://127.0.0.1:7860`, documentation at `/docs`. Requests have the format of A1111's `/sdapi/v1`.
Only this computer can connect. `--host 0.0.0.0` opens the server to the network, without a password.
Options, hashes and saved images are in `outputs/`.

Differences from A1111:

- Hires fix, refiner, tiling, face restoration, scripts and samplers that are not in `/sdapi/v1/samplers` give an error, not a different image.
- Styles and options that are not supported are ignored. `info` then has a `warnings` entry.
- `sd-models` lists SDXL safetensors files only.
- The preview is 1/8 of the image size.

## Test

Requires Python 3.11, Git, and A1111 `dev` cloned to `../a1111-ref`.

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python scripts\fetch_refs.py
.venv\Scripts\python -m pytest
```

## License

AGPL-3.0. Third-party code: `THIRD_PARTY.md`.
