"""A1111 script "Kyoko parity dump": saves every stage of a set of txt2img runs.

One .safetensors file and one PNG for each run, in <data dir>/outputs/kyoko_dump/<time>/.
Read by tools/compare_dumps.py. Changes nothing in A1111: the hooks exist only during a run.
"""

import copy
import json
import os
import time

import gradio as gr
import torch
from safetensors.torch import save_file

from modules import devices, processing, scripts, sd_hijack, sd_samplers, shared
from modules.paths_internal import data_path

SAMPLERS = ["Euler a", "DPM++ 2M"]

# The fields of kyoko.config.EngineSettings. Options that this A1111 version does not have are left out.
OPTIONS = [
    "emphasis", "comma_padding_backtrack", "use_old_scheduling", "CLIP_stop_at_last_layers", "sdxl_clip_l_skip",
    "sdxl_crop_top", "sdxl_crop_left", "randn_source", "eta_noise_seed_delta", "enable_quantization", "eta_ancestral",
    "s_churn", "s_tmin", "s_tmax", "s_noise", "s_min_uncond", "s_min_uncond_all", "skip_early_cond",
    "sgm_noise_multiplier", "batch_cond_uncond", "pad_cond_uncond", "pad_cond_uncond_v0", "sigma_min", "sigma_max", "rho",
    "always_discard_next_to_last_sigma", "use_old_karras_scheduler_sigmas", "beta_dist_alpha", "beta_dist_beta",
    "sd_noise_schedule", "use_downcasted_alpha_bar",
    "img2img_extra_noise", "upscaler_for_img2img", "ESRGAN_tile", "ESRGAN_tile_overlap",
    "img2img_fix_steps", "initial_noise_multiplier", "img2img_background_color", "overlay_inpaint",
    "wildcards_same_seed", "wildcards_write_infotext",
]
CONFIG = ["prompt", "negative_prompt", "width", "height", "steps", "cfg_scale", "sampler_name", "scheduler", "seed", "subseed",
          "subseed_strength", "seed_resize_from_w", "seed_resize_from_h"]


def flatten(name, schedules, out):
    """schedules: list of ScheduledPromptConditioning."""
    out[f"{name}/end_at_step"] = torch.tensor([x.end_at_step for x in schedules])
    for i, x in enumerate(schedules):
        for key in ("crossattn", "vector"):
            out[f"{name}/{i}/{key}"] = x.cond[key]


def tokens(name, text, out):
    for encoder, embedder in zip("lg", shared.sd_model.conditioner.embedders):
        chunks, _ = embedder.tokenize_line(text)
        out[f"tokens/{name}/{encoder}"] = torch.tensor([chunk.tokens for chunk in chunks])
        out[f"tokens/{name}/{encoder}/weights"] = torch.tensor([chunk.multipliers for chunk in chunks])


class Recorder:
    """Wraps the methods of one processing object."""

    def __init__(self, p):
        self.out = {}
        self.p = p
        self.original_sample = p.sample
        p.sample = self.sample

    def sample(self, conditioning, unconditional_conditioning, **kwargs):
        out, p = self.out, self.p
        tokens("prompt", p.prompts[0], out)
        tokens("negative", p.negative_prompts[0], out)
        flatten("uncond", unconditional_conditioning[0], out)
        for i, part in enumerate(conditioning.batch[0]):
            flatten(f"cond/{i}", part.schedules, out)

        draw = p.rng.next

        def first_noise():
            noise = draw()
            out.setdefault("noise", noise.clone())
            return noise

        p.rng.next = first_noise
        create_sampler = sd_samplers.create_sampler

        def create(*args, **kw):
            sampler = create_sampler(*args, **kw)
            get_sigmas = sampler.get_sigmas

            def save_sigmas(*a, **k):
                out["sigmas"] = get_sigmas(*a, **k)
                return out["sigmas"]

            sampler.get_sigmas = save_sigmas
            return sampler

        def after_unet(module, args, result):
            if "unet" not in out:
                out["unet_input"], out["unet"] = args[0].clone(), result.clone()

        hook = shared.sd_model.model.diffusion_model.register_forward_hook(after_unet)
        sd_samplers.create_sampler = create
        try:
            latent = self.original_sample(conditioning=conditioning, unconditional_conditioning=unconditional_conditioning, **kwargs)
        finally:
            sd_samplers.create_sampler = create_sampler
            hook.remove()
        out["latent"] = latent.clone()
        return latent


def describe(p, seed):
    config = {name: getattr(p, name) for name in CONFIG}
    config["seed"] = seed
    vae = getattr(shared.opts, "sd_vae", None)
    return {
        "config": config,
        "settings": {name: getattr(shared.opts, name) for name in OPTIONS if hasattr(shared.opts, name)},
        "a1111": processing.program_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
        "attention": sd_hijack.model_hijack.optimization_method,
        "checkpoint": shared.sd_model.sd_checkpoint_info.name_for_extra,
        "checkpoint_hash": shared.sd_model.sd_model_hash,
        "vae": vae if vae not in ("Automatic", "None") else None,
        "dtype": str(devices.dtype),
        "token_merging": p.get_token_merging_ratio(),
    }


class Script(scripts.Script):
    def title(self):
        return "Kyoko parity dump"

    def show(self, is_img2img):
        return not is_img2img

    def ui(self, is_img2img):
        gr.HTML("<p>Runs every seed with Euler a and DPM++ 2M, without and with the LoRA. Set batch size 1 and no Hires fix.</p>")
        count = gr.Number(label="Number of seeds, starting at the Seed above", value=20, precision=0)
        lora = gr.Textbox(label="LoRA tag, empty for none", placeholder="<lora:name:0.8>")
        return [count, lora]

    def run(self, p, count, lora):
        if not shared.sd_model.is_sdxl:
            raise ValueError("Select an SDXL checkpoint first.")
        if getattr(p, "enable_hr", False) or p.batch_size != 1:
            raise ValueError("Set batch size to 1 and turn Hires fix off.")
        processing.fix_seed(p)
        folder = os.path.join(data_path, "outputs", "kyoko_dump", time.strftime("%Y%m%d-%H%M%S"))
        os.makedirs(folder, exist_ok=True)

        runs = [(tag, sampler, p.seed + i) for tag in (["", lora.strip()] if lora.strip() else [""])
                for sampler in SAMPLERS for i in range(int(count))]
        shared.state.job_count = len(runs)
        images, texts = [], []
        processed = None
        for number, (tag, sampler, seed) in enumerate(runs):
            if shared.state.interrupted or shared.state.stopping_generation:
                break
            shared.state.job = f"{number + 1} out of {len(runs)}"
            q = copy.copy(p)
            q.extra_generation_params = dict(p.extra_generation_params)
            q.prompt, q.sampler_name, q.seed, q.n_iter = p.prompt + tag, sampler, seed, 1
            q.do_not_save_samples = q.do_not_save_grid = True
            recorder = Recorder(q)
            metadata = describe(q, seed)
            processed = processing.process_images(q)
            if "latent" not in recorder.out or shared.state.interrupted:
                break
            tensors = {name: value.detach().cpu().contiguous().clone() for name, value in recorder.out.items()}
            save_file(tensors, os.path.join(folder, f"{number:03}.safetensors"), {"run": json.dumps(metadata)})
            processed.images[0].save(os.path.join(folder, f"{number:03}.png"))
            images.append(processed.images[0])
            texts.append(processed.infotexts[0])
        print(f"Kyoko parity dump: {len(images)} runs saved in {folder}")
        if processed is None:
            return processing.Processed(p, [])
        processed.images, processed.infotexts = images, texts
        return processed
