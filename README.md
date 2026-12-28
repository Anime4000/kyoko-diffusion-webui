# kyoko-diffusion-webui

SDXL image generator with an A1111-style web UI and its own engine.
Target: the same image as A1111 for the same prompt, seed and settings.

Status: early development. txt2img and img2img work in the web UI, over an A1111-style HTTP API and from the command line.

| Part | State |
|---|---|
| Prompt parser, chunks, emphasis, tokenizers | Done, matches A1111 |
| Noise and sigma schedules | Done, matches A1111 |
| UNet, VAE, text encoders, samplers, LoRA | Done, each part matches A1111 |
| Whole images compared with a running A1111 | 80 of 80 equal with an eps checkpoint. v-prediction: only its parts are tested. See `tools/a1111_dump/` |
| HTTP API: txt2img, img2img, progress, interrupt, options, lists, PNG info | Done |
| Hires fix with latent and ESRGAN upscalers | Done, matches A1111 |
| img2img and inpaint | Done, matches A1111 |
| Web UI: txt2img, img2img, LoRA cards, tag complete, PNG Info, settings | Done |
| Ultimate SD upscale, dynamic thresholding | Done, matches the extensions |

## Use

On Windows, start `webui-run.cmd`. It needs Python 3.11 and an NVIDIA card. The first start makes `.venv` and downloads the packages, about 3 GB.
Later starts only check them, load the checkpoint and open the page in the browser. Arguments are passed on, for example `webui-run.cmd --port 7870`.

Checkpoints are read from `models\Stable-diffusion`, or from `..\stable-diffusion-webui\models` if that folder does not exist here. `Lora`, `ESRGAN` and
`RealESRGAN` are next to `Stable-diffusion`, as in A1111. For other folders, make a file `webui-user.cmd`:

```
set "MODELS=D:\path\to\models"
set "PYTHON=D:\path\to\python.exe"
set "SERVER_ARGS=--port 7870"
```

### Command line

```
.venv\Scripts\python -m kyoko.cli --ckpt model.safetensors --prompt "a lighthouse at sunset" --lora-dir path\to\Lora
```

Images are written to `outputs/`. `--help` lists all options. A1111 settings are set with `--set`, for example `--set eta_noise_seed_delta=31337`.

### Web UI and API

```
.venv\Scripts\python -m kyoko.server --ckpt-dir path\to\Stable-diffusion --lora-dir path\to\Lora
```

Open `http://127.0.0.1:7860`. The API is documented at `/docs`. Requests have the format of A1111's `/sdapi/v1`.
Only this computer can connect. `--host 0.0.0.0` opens the server to the network, without a password.
Options, hashes and saved images are in `outputs/`.

LoRA cards show `name.png` or `name.preview.png` next to the file, and read `name.json` from A1111's card editor.
LoRAs that say they are for another model are hidden.

### Hires fix

`--upscaler-dir path\to\ESRGAN` adds upscaler models. Give it again for a second folder, for example `RealESRGAN`.
Only models with the ESRGAN network work (`.pth`): ESRGAN, Remacri, UltraSharp, R-ESRGAN 4x+ and the like. Not DAT, SwinIR, SCUNet or R-ESRGAN General.
The command line has `--hires 1.5`, `--hires-upscaler`, `--hires-steps` and `--denoising-strength`.

### img2img and inpaint

The buttons under an image send it to img2img or inpaint. Draw over the part to change, or upload a mask: white changes, black stays.
The command line has `--init-image`, `--mask`, `--mask-blur`, `--mask-content`, `--only-masked` and `--resize-mode`.

Not included: sketch, inpaint sketch, batch from a folder, color correction and models made for inpainting.

### Ultimate SD upscale

A panel of the img2img tab. It enlarges the image, then redraws it tile by tile. Use tiles of 1024 with SDXL, and a denoising strength of about 0.2 to 0.4.
If a seam shows, use the seams fix "Half tile offset pass", or "Band pass" with width 128 and padding 128. The default band is too narrow for SDXL and can damage the seam.
The command line has `--ultimate 2`, `--ultimate-upscaler`, `--ultimate-tile`, `--ultimate-padding` and `--ultimate-seams`.

### Dynamic thresholding

Allows a high CFG scale without burnt colors. "Mimic CFG Scale" is the scale whose contrast the image gets. The command line has `--mimic-scale`.
If the image looks washed out, set "Top percentile of latents to clamp" to about 97. The default of 100 is that of the extension.

The API takes both as A1111 does: `script_name` "Ultimate SD upscale" with 18 `script_args`, and `alwayson_scripts` "Dynamic Thresholding (CFG Scale Fix)".
The upscaler is a position in `/sdapi/v1/upscalers`, or a name.

### Settings from an image

PNG Info shows the text stored in an image. "Send to txt2img", "Send to img2img" and "Send to inpaint" fill in its settings. The ↙️ button does the same with a text in the prompt field,
or with the last generation if the field is empty. Options that differ from the current ones appear under "Override settings".
The checkpoint is not changed; a message says if the image was made with another one.

### Tag complete

Type in a prompt field to get Danbooru tags and aliases. `<` lists LoRAs and embeddings, `__` lists the text files of `--wildcards-dir`,
`*` searches inside words. Tab takes the first suggestion, the arrow keys and Enter another one, Escape closes the list.

A wildcard is completed, not replaced: `__name__` left in the prompt is sent to the model as text. YAML wildcards are not read.

Differences from A1111:

- The random number source is `CPU`, so that a seed gives the same noise on every computer. A1111 starts with `GPU`. A PNG without an `RNG` entry was made with `GPU`, and is read that way.
- Hires fix with another checkpoint, refiner, tiling, face restoration, other scripts and samplers that are not in `/sdapi/v1/samplers` give an error, not a different image.
- img2img gives the same image each time. In A1111 the first run after a different image can differ slightly, because the noise of its VAE encoder is not seeded.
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
