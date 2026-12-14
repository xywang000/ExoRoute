#!/usr/bin/env python3
"""Generate egocentric clips from precomputed exocentric semantic-context features."""

import argparse
import glob
import os
import sys

import cv2
import imageio
import numpy as np
import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import LearnedTaskEmbedding, NullTextContext, compute_seq_len, inject_ffn_lora, inject_lora
from wan.modules.model import WanModel, add_exo_condition
from wan.modules.vae2_2 import Wan2_2_VAE
from wan.utils.fm_solvers_unipc import FlowUniPCMultistepScheduler


def build_model(config, ckpt_path, device, dtype):
    """Build the conditioned Wan2.2 model in the same order as train.py and load
    the trainable tensors saved in the checkpoint."""
    vae = Wan2_2_VAE(vae_pth=config['vae_path'], dtype=torch.float32, device=str(device))
    model = WanModel.from_pretrained(config['model_path']).to(dtype=dtype, device=device)

    exo_cfg = config['exo_condition']
    add_exo_condition(
        model,
        vlm_dim=exo_cfg['vlm_dim'],
        num_tokens=exo_cfg['num_tokens'],
        num_frames=config['num_frames'],
        context_dim=exo_cfg['context_dim'],
        inject_blocks_start=exo_cfg['inject_blocks_start'],
        inject_blocks_end=exo_cfg['inject_blocks_end'],
        gate_init=exo_cfg['gate_init'],
        device=device,
        dtype=dtype,
    )
    inject_lora(model, config['lora_rank'], config['lora_alpha'])
    if config.get('ffn_lora', False):
        inject_ffn_lora(model, config['ffn_lora_rank'], config['ffn_lora_alpha'])

    sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)['trainable_sd']
    model_sd = {k.removeprefix('norm_mod.'): v for k, v in sd.items() if not k.startswith('ctx_module.')}
    missing, unexpected = model.load_state_dict(model_sd, strict=False)
    # The frozen backbone is not stored; every trained tensor must be present.
    missing = [k for k in missing if any(s in k for s in ('context_', 'temporal_resampler', 'lora_'))]
    if missing or unexpected:
        raise RuntimeError(f"Checkpoint mismatch: missing {missing[:5]}, unexpected {unexpected[:5]}")
    model.to(dtype=dtype, device=device).eval().requires_grad_(False)

    if config.get('context_mode', 'learned') == 'learned':
        ctx_module = LearnedTaskEmbedding(config['num_task_tokens'], config['text_dim'])
        ctx_module.load_state_dict(
            {k.removeprefix('ctx_module.'): v for k, v in sd.items() if k.startswith('ctx_module.')})
    else:
        ctx_module = NullTextContext(config['text_dim'])
    ctx_module.to(device=device, dtype=dtype).eval()
    return vae, model, ctx_module


@torch.no_grad()
def sample(model, exo_cond, context, seq_len, z_shape, num_steps, shift,
           guidance_scale, device, dtype, seed=None):
    """UniPC flow-matching sampling with classifier-free guidance; the
    unconditional branch uses the learned null context (exo_cond=None)."""
    generator = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    latent = torch.randn(z_shape, dtype=torch.float32, device=device, generator=generator)

    scheduler = FlowUniPCMultistepScheduler(num_train_timesteps=1000, shift=1, use_dynamic_shifting=False)
    scheduler.set_timesteps(num_steps, device=device, shift=shift)

    for t in scheduler.timesteps:
        kwargs = dict(x=[latent], t=torch.stack([t]), context=context, seq_len=seq_len)
        with torch.amp.autocast('cuda', dtype=dtype):
            v = model(exo_cond_features=exo_cond, **kwargs)[0]
            if guidance_scale > 1.0:
                v_uncond = model(exo_cond_features=None, **kwargs)[0]
                v = v_uncond + guidance_scale * (v - v_uncond)
        latent = scheduler.step(v.float().unsqueeze(0), t, latent.unsqueeze(0), return_dict=False)[0].squeeze(0)
    return latent


def read_frames(frame_dir, indices, height, width):
    frames = []
    for i in indices:
        path = os.path.join(frame_dir, f'{i:05d}.jpg')
        if not os.path.exists(path):
            return None
        frames.append(cv2.resize(imageio.imread(path)[..., :3], (width, height)))
    return frames


def main():
    parser = argparse.ArgumentParser(description="ExoRoute generation")
    parser.add_argument('--config', required=True, help='YAML config used for training.')
    parser.add_argument('--ckpt', required=True, help='Checkpoint saved by train.py.')
    parser.add_argument('--output_dir', default=None, help='Default: <output_dir>/generated.')
    parser.add_argument('--num_steps', type=int, default=50)
    parser.add_argument('--guidance_scale', type=float, default=None, help='Default: config value.')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--compare', action='store_true',
                        help='Also write exocentric | ground truth | generated side-by-side videos.')
    args = parser.parse_args()

    with open(args.config) as f:
        config = yaml.safe_load(f)
    device = torch.device('cuda')
    dtype = torch.bfloat16 if config.get('bf16', True) else torch.float16
    guidance_scale = args.guidance_scale if args.guidance_scale is not None else config.get('guidance_scale', 1.0)
    out_root = args.output_dir or os.path.join(config['output_dir'], 'generated')

    vae, model, ctx_module = build_model(config, args.ckpt, device, dtype)

    h, w, nf = config['height'], config['width'], config['num_frames']
    lat_T, lat_H, lat_W = (nf - 1) // 4 + 1, h // 16, w // 16
    z_shape = (model.out_dim, lat_T, lat_H, lat_W)
    seq_len = compute_seq_len(lat_T, lat_H, lat_W)
    feature_key = config['exo_condition']['feature_key']

    test = config['test']
    feat_root = os.path.join(config['datadir'], test['vlm_exo_path'])
    pt_paths = sorted(glob.glob(os.path.join(feat_root, '*', '*.pt')))
    print(f"{len(pt_paths)} clips, guidance_scale={guidance_scale}, steps={args.num_steps}")

    for i, pt_path in enumerate(pt_paths):
        video_id = os.path.basename(os.path.dirname(pt_path))
        clip = os.path.splitext(os.path.basename(pt_path))[0]
        out_path = os.path.join(out_root, video_id, f'{clip}.mp4')
        if os.path.exists(out_path):
            continue

        exo_cond = torch.load(pt_path, map_location='cpu', weights_only=False)[feature_key]
        exo_cond = exo_cond.unsqueeze(0).to(device=device, dtype=dtype)
        latent = sample(model, exo_cond, ctx_module(1, device, dtype), seq_len, z_shape,
                        args.num_steps, config.get('sample_shift', 5.0), guidance_scale,
                        device, dtype, seed=args.seed + i)
        video = vae.decode([latent])[0]                                  # [C, T, H, W] in [-1, 1]
        frames = ((video.permute(1, 2, 3, 0).float().cpu().numpy() + 1) * 127.5).clip(0, 255).astype(np.uint8)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        imageio.mimwrite(out_path, list(frames), fps=8)

        if args.compare:
            start, end = (int(x) for x in clip.split('_'))
            indices = range(start, end + 1)
            exo = read_frames(os.path.join(config['datadir'], test['exo_path'], video_id), indices, h, w)
            ego = read_frames(os.path.join(config['datadir'], test['ego_path'], video_id), indices, h, w)
            if exo is not None and ego is not None:
                rows = [np.concatenate([a, b, c], axis=1) for a, b, c in zip(exo, ego, frames)]
                imageio.mimwrite(out_path.replace('.mp4', '_compare.mp4'), rows, fps=8)
        print(f"[{i + 1}/{len(pt_paths)}] {video_id}/{clip}")


if __name__ == '__main__':
    main()
