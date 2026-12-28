"""Dynamic thresholding: a high CFG scale with the contrast of a lower one, the mimic scale.

Ported from mcmonkeyprojects/sd-dynamic-thresholding dynthres_core.py, scripts/dynamic_thresholding.py (MIT).
Left out: experiment_mode, which has no field in A1111 either.
"""

from __future__ import annotations

import math

import torch

from kyoko.config import ThresholdConfig

MODES = ("Constant", "Linear Down", "Cosine Down", "Half Cosine Down", "Linear Up", "Cosine Up", "Half Cosine Up", "Power Up", "Power Down",
         "Linear Repeating", "Cosine Repeating", "Sawtooth")
MODES_WITH_VALUE = ("Power Up", "Power Down", "Linear Repeating", "Cosine Repeating", "Sawtooth")
STARTPOINTS = ("MEAN", "ZERO")
VARIABILITIES = ("AD", "STD")


def scheduled(scale: float, mode: str, low: float, frac: float, value: float) -> float:
    """The scale at a step. frac: 0 at the first step, 1 at the last. value: only for MODES_WITH_VALUE."""
    scale -= low
    if mode == "Linear Down":
        scale *= 1.0 - frac
    elif mode == "Half Cosine Down":
        scale *= math.cos(frac)
    elif mode == "Cosine Down":
        scale *= math.cos(frac * 1.5707)
    elif mode == "Linear Up":
        scale *= frac
    elif mode == "Half Cosine Up":
        scale *= 1.0 - math.cos(frac)
    elif mode == "Cosine Up":
        scale *= 1.0 - math.cos(frac * 1.5707)
    elif mode == "Power Up":
        scale *= math.pow(frac, value)
    elif mode == "Power Down":
        scale *= 1.0 - math.pow(frac, value)
    elif mode == "Linear Repeating":
        portion = (frac * value) % 1.0
        scale *= (0.5 - portion) * 2 if portion < 0.5 else (portion - 0.5) * 2
    elif mode == "Cosine Repeating":
        scale *= math.cos(frac * 6.28318 * value) * 0.5 + 0.5
    elif mode == "Sawtooth":
        scale *= (frac * value) % 1.0
    return scale + low


def combine(t: ThresholdConfig, cond: torch.Tensor, uncond: torch.Tensor, cfg_scale: float, weights: torch.Tensor, step: int,
            total_steps: int) -> torch.Tensor:
    """In place of guidance. cond: every AND part of every image. weights: (images, parts)."""
    frac = step / (total_steps - 1) if total_steps > 1 else 0.0  # the original fails with one step
    mimic_scale = scheduled(t.mimic_scale, t.mimic_mode, t.mimic_scale_min, frac, t.sched_val)
    cfg_scale = scheduled(cfg_scale, t.cfg_mode, t.cfg_scale_min, frac, t.sched_val)

    diff = cond.reshape((-1, weights.shape[1]) + uncond.shape[1:]) - uncond.unsqueeze(1)
    relative = (diff * weights.reshape(*weights.shape, 1, 1, 1)).sum(1)
    mim_target = uncond + relative * mimic_scale
    cfg_target = uncond + relative * cfg_scale

    # scale around the average of each channel
    mim_flattened, cfg_flattened = mim_target.flatten(2), cfg_target.flatten(2)
    cfg_means = cfg_flattened.mean(dim=2).unsqueeze(2)
    mim_centered = mim_flattened - mim_flattened.mean(dim=2).unsqueeze(2)
    cfg_centered = cfg_flattened - cfg_means

    percentile = t.threshold_percentile * 0.01
    if t.separate_feature_channels:
        if t.variability_measure == "STD":
            mim_ref, cfg_ref = (x.std(dim=2).unsqueeze(2) for x in (mim_centered, cfg_centered))
        else:
            mim_ref = mim_centered.abs().max(dim=2).values.unsqueeze(2)
            cfg_ref = torch.quantile(cfg_centered.abs(), percentile, dim=2).unsqueeze(2)
    elif t.variability_measure == "STD":
        mim_ref, cfg_ref = mim_centered.std(), cfg_centered.std()
    else:
        mim_ref, cfg_ref = mim_centered.abs().max(), torch.quantile(cfg_centered.abs(), percentile)

    if t.scaling_startpoint == "ZERO":
        result = cfg_flattened * (mim_ref / cfg_ref)
    elif t.variability_measure == "STD":
        result = (cfg_centered / cfg_ref) * mim_ref + cfg_means
    else:
        max_ref = torch.maximum(mim_ref, cfg_ref)
        result = (cfg_centered.clamp(-max_ref, max_ref) / max_ref) * mim_ref + cfg_means

    result = result.unflatten(2, mim_target.shape[2:])
    if t.interpolate_phi != 1.0:
        result = result * t.interpolate_phi + cfg_target * (1.0 - t.interpolate_phi)
    return result


def threshold_params(t: ThresholdConfig) -> dict:
    """The entries of the PNG text."""
    result = {
        "Dynamic thresholding enabled": True, "Mimic scale": t.mimic_scale, "Separate Feature Channels": t.separate_feature_channels,
        "Scaling Startpoint": t.scaling_startpoint, "Variability Measure": t.variability_measure, "Interpolate Phi": t.interpolate_phi,
        "Threshold percentile": t.threshold_percentile,
    }
    if t.mimic_mode != "Constant":
        result.update({"Mimic mode": t.mimic_mode, "Mimic scale minimum": t.mimic_scale_min})
    if t.cfg_mode != "Constant":
        result.update({"CFG mode": t.cfg_mode, "CFG scale minimum": t.cfg_scale_min})
    if t.cfg_mode in MODES_WITH_VALUE or t.mimic_mode in MODES_WITH_VALUE:
        result["Scheduler value"] = t.sched_val
    return result
