![shiratori ryuuko](docs/example2.png)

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
| Ultimate SD upscale, dynamic thresholding, wildcards | Done, matches the extensions |

## Use

On Windows, start `webui-run.cmd`. It needs Python 3.11 and an NVIDIA card. The first start makes `.venv` and downloads the packages, about 3 GB.
Later starts only check them, load the checkpoint and open the page in the browser. Arguments are passed on, for example `webui-run.cmd --port 7870`.

On Linux, start `./webui-run.sh`. It does the same, for example `./webui-run.sh --port 7870`. It needs a 64-bit x86 distribution with glibc 2.28 or newer,
such as Ubuntu 20.04, Linux Mint 20, Debian 10, Fedora or Arch, and the NVIDIA driver, on Ubuntu `sudo ubuntu-drivers install`.
Root is not needed. If there is no Python 3.11 with `venv`, which is normal on Ubuntu, a portable one is downloaded to `.python`.
Without an NVIDIA card, Torch for the CPU is installed. This works, but is very slow and needs about 14 GB of free memory. `--device cpu` selects it on any computer.

Checkpoints are read from `models\Stable-diffusion`, or from `..\stable-diffusion-webui\models` if that folder does not exist here. `Lora`, `ESRGAN` and
`RealESRGAN` are next to `Stable-diffusion`, as in A1111. For other folders, make a file `webui-user.cmd`:

```
set "MODELS=D:\path\to\models"
set "PYTHON=D:\path\to\python.exe"
set "SERVER_ARGS=--port 7870"
```

On Linux, `webui-user.sh`:

```
MODELS="/path/to/models"
PYTHON="/path/to/python3.11"
SERVER_ARGS="--port 7870"
```

### Command line

On Linux, write `.venv/bin/python` instead of `.venv\Scripts\python` here and below.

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

PNG Info shows the text stored in an image, with a card each for the prompt, the negative prompt and the parameters. "Send to txt2img", "Send to img2img" and "Send to inpaint" fill in its settings. The ↙️ button does the same with a text in the prompt field,
or with the last generation if the field is empty. Options that differ from the current ones appear under "Override settings".
The checkpoint is not changed; a message says if the image was made with another one.

### Look

The page follows the light or dark setting of the system and works on a phone. The style is based on [luci-theme-footstrap](https://github.com/VizzleTF/luci-theme-footstrap).

### Type badges

LoRAs and checkpoints have a coloured badge with their type: SDXL, SD1.5, SD2, SD3, Flux, Anima or Unknown. It is read from the weights in the file, not
from the file name. Files for other models than SDXL are shown but cannot be used. "Unknown" LoRAs can be tried.

### Tag complete

Type in a prompt field to get Danbooru tags and aliases. `<` lists LoRAs and embeddings, `__` lists the text files of `--wildcards-dir`,
`*` searches inside words. Tab takes the first suggestion, the arrow keys and Enter another one, Escape closes the list.

### Wildcards

`__name__` in a prompt becomes a random line of `name.txt` in `--wildcards-dir`. `webui-run.cmd` and `webui-run.sh` use the folder `wildcards`. `__hair/colors__` reads
`hair\colors.txt`. Files are UTF-8, one entry per line. Changes in them count at once.

The lines depend on the seed and are the same as with A1111's extension stable-diffusion-webui-wildcards. The image text holds the prompt that was used
and the original one as `Wildcard prompt`. Some behaviour of the extension can surprise:

- Empty lines and lines that start with `#` are entries like all others.
- A wildcard inside a wildcard file is not replaced. YAML files are not read.
- A prompt part without spaces is looked up also without `__`: the prompt `cat` uses `cat.txt` if there is one.
- Without a file, `__name__` becomes `name`. Kyoko shows a warning.
- With a batch size above 1, the LoRAs of the first image are used for the whole batch. For LoRAs in wildcards use batch count.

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

On Linux:

```
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python scripts/fetch_refs.py
.venv/bin/python -m pytest
```

The `.venv` that `webui-run.sh` makes can be used too. Tests that need CUDA are skipped on a computer without a card.

## License

AGPL-3.0. Third-party code: `THIRD_PARTY.md`.
