# Tasks

Work top to bottom. A task is done when its check passes.

## Done

- [x] Settings and request config
- [x] Prompt parser, chunks, emphasis, tokenizers
- [x] Starting noise: GPU, CPU, NV
- [x] Alphas, zero terminal SNR, all 12 schedule types, sampler table

## Step 1: engine

- [x] **1.0 Setup.** Create the venv, fetch references, run all tests on the CUDA machine.
  Check: 0 failed, 0 skipped.
- [x] **1.1 UNet.** `kyoko/engine/unet.py` from sgm `openaimodel.py` and `attention.py`.
  Keep the module names, so checkpoint keys load directly. Drop checkpointing, video and unused attention classes. Use SDP.
  Check: small random config, same weights in both, `torch.equal` on CPU. Full config on the `meta` device has the same key names and shapes.
- [x] **1.2 VAE.** `kyoko/engine/vae.py` from sgm `model.py`, encoder and decoder.
  Check: as 1.1.
- [x] **1.3 Text encoders.** `kyoko/engine/text.py`: both encoders, vector conditioning, textual inversion.
  Config must be built locally, with no download.
  Check: against `sd_hijack_clip.py` and `sd_models_xl.py` with random weights. Cover long prompts, emphasis and empty negative.
- [x] **1.4 Checkpoint loader.** `kyoko/engine/checkpoint.py`: safetensors only, detects `v_pred`, `ztsnr` and non-SDXL files.
  Check: a real checkpoint loads with no missing or unexpected UNet, VAE or text encoder keys. Any ignored key is listed.
- [x] **1.5 Denoiser and CFG.** `kyoko/engine/denoiser.py`: eps and v wrappers, AND, prompt schedules, unequal lengths, `s_min_uncond`, `skip_early_cond`.
  Check: against `sd_samplers_cfg_denoiser.py` with a fake UNet.
- [x] **1.6 Samplers.** `kyoko/engine/samplers.py`: Euler, Euler a, DPM++ 2M first, then the rest of `SAMPLERS`.
  Check: against k-diffusion with a fake denoiser and the same noise, every sampler, 20 steps.
- [x] **1.7 LoRA.** `kyoko/engine/lora.py`: LoRA, LoHa, LoKr, DoRA, both kohya and diffusers key names.
  Check: against `extensions-builtin/Lora`. After removal, weights equal the original exactly.
- [x] **1.8 Pipeline.** `kyoko/engine/pipeline.py` and `python -m kyoko.cli --ckpt ... --prompt ...`.
  PNG `parameters` text uses the A1111 format.
  Check: an image is written, and its metadata loads in A1111 PNG Info.
- [x] **1.9 Full parity on the RTX 3090.** Write a small A1111 extension in `tools/a1111_dump/` that saves token ids, conditioning, start noise, sigmas, first UNet output, final latent and image. The user installs it in a working A1111, not in `a1111-ref`.
  Compare with the same Torch version, checkpoint and SDP attention: 20 seeds, Euler a and DPM++ 2M, with and without LoRA, eps and v-pred.
  Check: report the first stage that differs. Ask the user to approve the images before moving on.
  Result, 2026-12-29, A1111 1.10.1, Torch 2.7.0+cu128, `waiIllustriousSDXL_v170` (eps): 80 of 80 runs equal at every stage. Approved by the user.
  Not done, by decision of the user: the same runs with a v-prediction checkpoint. Only its parts are tested.

## Step 2: API

- [x] **2.1** FastAPI server, bound to `127.0.0.1` by default: `/sdapi/v1/txt2img`, `progress`, `interrupt`, `sd-models`, `samplers`, `schedulers`, `loras`, `png-info`, `options`.
  Check: a request written for A1111 works unchanged.

## Step 3: UI

- [x] **3.1** A1111 layout: checkpoint on top, prompts with Generate on the right, settings left, gallery right, tabs, LoRA cards.
- [x] **3.2** Tag complete from a1111-sd-webui-tagcomplete (MIT): Danbooru tags, aliases, LoRA, embeddings, wildcards.
- [x] **3.3** PNG Info, and sending settings back to txt2img.

## Step 4: image tools

- [x] **4.1** Hires fix
- [x] **4.2** img2img and inpaint
- [x] **4.3** Ultimate Upscale, dynamic thresholding

## Step 5

- [ ] **5.1** ControlNet for SDXL. Set aside by the user on 2026-12-29: rarely used. Do not start it without being asked. It would need OpenCV as a new dependency.

## Step 6, asked for by the user

- [x] **6.1** Wildcards: `__name__` becomes a random line of a file, same lines as the extension.
- [x] **6.2** Coloured type badges (SDXL, Unknown, SD1.5, ...) for LoRAs and checkpoints, read from the file.
- [x] **6.3** Page style in the spirit of luci-theme-footstrap.
- [x] **6.4** Linux: `webui-run.sh` installs and starts, with a portable Python 3.11 if needed. Without an NVIDIA card it uses the CPU.
  Tested on Linux Mint 22.3 without a card. Not tested: an NVIDIA card on Linux, and a whole image.
