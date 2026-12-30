# kyoko-diffusion-webui

SDXL-only image generator with its own engine and an A1111-style web UI.
Goal: same prompt, seed and settings give the same image as A1111, without A1111 at runtime.

Current work: `TASKS.md`. Start at the first unchecked task.

## Paths

| Path | Content |
|---|---|
| `kyoko/config.py` | `EngineSettings` (A1111 options), `GenerationConfig` (one request) |
| `kyoko/prompt/` | parser, 77-token chunks, emphasis, both tokenizers |
| `kyoko/engine/` | noise, sigma schedules, sampler table |
| `kyoko/server/` | HTTP API with the addresses of A1111 |
| `kyoko/server/static/` | web page: plain HTML, CSS and JavaScript, no build step |
| `tests/parity/` | runs real A1111 code beside ours |
| `.refs/` | pinned k-diffusion, generative-models and A1111 extensions, gitignored |
| `E:\a1111-ref` | A1111 `dev` source. READ ONLY, never edit |

## Commands

```
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv\Scripts\python scripts\fetch_refs.py
.venv\Scripts\python -m pytest
```

On Linux: `python3.11 -m venv .venv`, then `.venv/bin/python` in place of `.venv\Scripts\python`.
`webui-run.cmd` (Windows) and `webui-run.sh` (Linux) do the same. Change both.

A1111 is found at `../a1111-ref`. Override with `KYOKO_A1111_REF`.
On the CUDA machine every test must run. A skipped test there is a setup problem.

## Rules

1. Read the A1111 source before porting. Do not write sampler, prompt or conditioning math from memory.
2. Port first with the math unchanged, prove parity, then clean up.
3. Every ported part gets a test in `tests/parity/` that runs the original. Exact match on CPU: `torch.equal`.
   Do not loosen a test to make it pass.
4. No global settings. Pass `EngineSettings`. Defaults equal A1111, except `randn_source`: CPU here, GPU in A1111. `test_settings_defaults` checks this.
5. No monkey-patching of torch or libraries inside `kyoko/`.
6. No Gradio. No imports from A1111 inside `kyoko/`. No downloads at runtime.
7. SDXL only. No SD1.5, SD2, SD3 or Flux code.
8. Name the source file and license at the top of ported files, and add a row to `THIRD_PARTY.md`.
9. One task per commit. Ask before pushing, adding a dependency or changing the pinned Torch.
10. Never commit checkpoints, LoRAs or generated images.
11. Docs style: short, factual, no em-dash.

## A1111 behaviour that is easy to get wrong

Text encoders
- CLIP-L context is `hidden_states[11]`, with no final layer norm.
- SDXL ignores clip skip unless `sdxl_clip_l_skip` is on, and then only CLIP-L uses it.
- bigG context is the penultimate layer, with no `ln_final`.
- Pooled output is `ln_final(last)` at the highest token id, times `text_projection`. Only the first chunk's pooled output is used.
- "Original" emphasis uses the mean of the whole batch. Encode all schedule steps of one prompt in one batch, as A1111 does.
- bigG pads with 0 after the first end token. CLIP-L pads with the end token.
- If the negative prompt is empty, both text embeddings and the pooled vector are zeros, not an encoded empty prompt.
- Size values are `(height, width)` and crop is `(top, left)`. Vector: 1280 pooled + 6 x 256 = 2816.

Sampling
- Starting latent is `noise * sigmas[0]`. `sgm_noise_multiplier` is off by default.
- UNet batch order is `[cond, uncond]`.
- If cond and uncond have different lengths, A1111 runs them as separate UNet calls. It does not pad by default.
- Second-order samplers count 2 steps per step for prompt schedules. Use `SamplerInfo.total_steps`.
- A1111 replaces `to_d` with `(x - denoised) / sigma`, and `torch.randn_like` inside k-diffusion with per-image noise. Pass `ImageRNG.next` as the noise source instead.
- DPM++ SDE samplers use a Brownian tree seeded per image. Its noise comes from `devices.randn_local`, which follows `randn_source`.
- Timesteps from `sigma_to_t` are fractional. Do not round them.

Precision
- UNet and text encoders are float16 under `torch.autocast("cuda")`. Sigmas stay float32.
- VAE decode runs without autocast, one image at a time. If the output is NaN, A1111 retries in float32.
- Final pixels are `(255 * x).astype(uint8)`: truncated, not rounded.

Attention
- With no flags on CUDA and no xformers, A1111 picks **Doggettx** (priority 90), not SDP (80 and 70).
  Run A1111 with `--opt-sdp-no-mem-attention` when making references, and use SDP here.

Checkpoints
- A `v_pred` key in the state dict selects v-prediction. A `ztsnr` key turns on zero terminal SNR.
- VAE scale factor is 0.13025.

LoRA
- Weights are merged into the layer and restored from a CPU backup, not applied at runtime.
- `<lora:name:te:unet>`: with one number, the UNet uses the same value.
- The text encoder multiplier is used when the first 20 characters of the module key contain `transformer`.
