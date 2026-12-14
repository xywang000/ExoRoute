#!/usr/bin/env python3
"""Extract the semantic context: Qwen3-VL video-token hidden states.

The prompt is placed before the video, so the video tokens are conditioned on
it. Hidden states of the 12th decoder layer from the top are saved per clip
as `hidden_m12_promptfirst_tsd` with shape [T, S, D] = [9, 100, 4096] for
17-frame 320x320 clips.
"""

import argparse

import torch
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from common import PROMPT, add_common_args, load_frames, merged_grid, run_over_videos, to_device, video_token_id

LAYER = -12


@torch.no_grad()
def extract(model, processor, frame_paths, device, dtype):
    text = f"{PROMPT}\n{processor.video_token}"
    batch = processor(text=[text], videos=[load_frames(frame_paths)], return_tensors="pt",
                      do_sample_frames=False, padding=True)
    input_ids = batch["input_ids"].clone()
    t, h, w = merged_grid(batch["video_grid_thw"][0], model)

    outputs = model(**{k: v for k, v in to_device(batch, device, dtype).items()
                       if k in ("input_ids", "attention_mask", "pixel_values_videos", "video_grid_thw")},
                    output_hidden_states=True, return_dict=True)

    video_pos = (input_ids[0] == video_token_id(processor, model)).nonzero().squeeze(-1)
    hidden = outputs.hidden_states[len(outputs.hidden_states) + LAYER][0].cpu()
    video_hidden = hidden[video_pos].to(torch.bfloat16)
    if video_hidden.shape[0] != t * h * w:
        raise RuntimeError(f"expected {t * h * w} video tokens, got {video_hidden.shape[0]}")
    return {
        "hidden_m12_promptfirst_tsd": video_hidden.view(t, h * w, -1).contiguous(),
        "video_grid_thw_qwen": torch.tensor([t, h, w], dtype=torch.long),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    add_common_args(parser)
    args = parser.parse_args()

    dtype = torch.bfloat16
    processor = AutoProcessor.from_pretrained(args.model)
    model = Qwen3VLForConditionalGeneration.from_pretrained(args.model, torch_dtype=dtype).model
    model.to(args.device).eval()

    run_over_videos(args.input_root, args.output_root, args.stride,
                    lambda frames: extract(model, processor, frames, args.device, dtype))


if __name__ == "__main__":
    main()
