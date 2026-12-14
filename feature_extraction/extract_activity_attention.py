#!/usr/bin/env python3
"""Extract activity saliency: Qwen3-VL prompt-to-video attention.

The prompt is placed after the video, so the prompt tokens attend back to the
video tokens of the causal decoder. Attention is averaged over heads and prompt
tokens, normalized over the video tokens, averaged over three layers (8th,
12th and 16th from the top) and renormalized. Saved per clip as `attn_tsd`
with shape [T, S] = [9, 100] for 17-frame 320x320 clips.
"""

import argparse

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from common import PROMPT, add_common_args, load_frames, merged_grid, run_over_videos, to_device, video_token_id

LAYERS = (-8, -12, -16)


@torch.no_grad()
def extract(model, processor, frame_paths, device, dtype):
    text = f"{processor.video_token}\n{PROMPT}"
    batch = processor(text=[text], videos=[load_frames(frame_paths)], return_tensors="pt",
                      do_sample_frames=False, padding=True)
    input_ids = batch["input_ids"].clone()
    attention_mask = batch.get("attention_mask", torch.ones_like(input_ids))
    t, h, w = merged_grid(batch["video_grid_thw"][0], model)

    video_pos = (input_ids[0] == video_token_id(processor, model)).nonzero().squeeze(-1)
    valid_pos = (attention_mask[0] > 0).nonzero().squeeze(-1)
    prompt_pos = valid_pos[valid_pos > video_pos.max()]

    outputs = model(**{k: v for k, v in to_device(batch, device, dtype).items()
                       if k in ("input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw")},
                    output_attentions=True, return_dict=True)

    q, k = prompt_pos.to(device), video_pos.to(device)
    scores = []
    for layer in LAYERS:
        attn = outputs.attentions[len(outputs.attentions) + layer][0].float()   # [heads, query, key]
        score = attn[:, q][:, :, k].mean(dim=(0, 1))
        score = score / score.sum().clamp_min(1e-8)
        scores.append(score.cpu().to(torch.float16).float())
    attn_tsd = torch.stack(scores).mean(dim=0)
    attn_tsd = attn_tsd / attn_tsd.sum().clamp_min(1e-8)
    if attn_tsd.numel() != t * h * w:
        raise RuntimeError(f"expected {t * h * w} video tokens, got {attn_tsd.numel()}")
    return {"attn_tsd": attn_tsd.view(t, h * w).to(torch.float16)}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser)
    args = parser.parse_args()

    dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(args.model)
    # Attention weights are only returned by the eager attention implementation.
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        args.model, torch_dtype=dtype, attn_implementation="eager").model
    model.to(args.device).eval()

    run_over_videos(args.input_root, args.output_root, args.stride,
                    lambda frames: extract(model, processor, frames, args.device, dtype))


if __name__ == "__main__":
    main()
