# kyoko-diffusion-webui

SDXL image generator with an A1111-style web UI and its own engine.
Target: the same image as A1111 for the same prompt, seed and settings.

Status: early development. txt2img works from the command line.

| Part | State |
|---|---|
| Prompt parser, chunks, emphasis, tokenizers | Done, matches A1111 |
| Noise and sigma schedules | Done, matches A1111 |
| UNet, VAE, text encoders, samplers, LoRA | Done, each part matches A1111 |
| Whole images compared with a running A1111 | Planned |
| API, web UI, tag complete | Planned |

## Use

```
.venv\Scripts\python -m kyoko.cli --ckpt model.safetensors --prompt "a lighthouse at sunset" --lora-dir path\to\Lora
```

Images are written to `outputs/`. `--help` lists all options. A1111 settings are set with `--set`, for example `--set randn_source=CPU`.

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
