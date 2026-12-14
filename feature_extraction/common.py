"""Shared utilities for Qwen3-VL feature extraction."""

import json
import os
from pathlib import Path
from typing import Dict, List

import torch
from PIL import Image

MODEL_NAME = "Qwen/Qwen3-VL-8B-Instruct"
NUM_FRAMES = 17
PROMPT = (
    "Focus on the most localized interaction cues involved in the ongoing activity, "
    "especially the active body parts and any task-relevant object or tool if present."
)


def add_common_args(parser):
    parser.add_argument("--input_root", required=True,
                        help="Directory of videos, each a folder of frames named 00000.jpg, 00001.jpg, ...")
    parser.add_argument("--output_root", required=True)
    parser.add_argument("--stride", type=int, default=16,
                        help="Window stride in frames (16 for training, 17 for non-overlapping test clips).")
    parser.add_argument("--model", default=MODEL_NAME)
    parser.add_argument("--device", default="cuda:0")


def list_frame_files(video_dir: Path) -> List[Path]:
    files = []
    for ext in ("*.jpg", "*.png", "*.jpeg", "*.JPG", "*.PNG", "*.JPEG"):
        files.extend(video_dir.glob(ext))
    return sorted(files)


def build_clip_windows(frame_files: List[Path], num_frames: int, stride: int) -> List[List[Path]]:
    return [frame_files[s:s + num_frames]
            for s in range(0, len(frame_files) - num_frames + 1, stride)]


def clip_name(frame_paths: List[Path]) -> str:
    """Clips are named by their first and last frame, e.g. 00000_00016."""
    return f"{frame_paths[0].stem}_{frame_paths[-1].stem}"


def load_frames(frame_paths: List[Path]) -> List[Image.Image]:
    return [Image.open(p).convert("RGB") for p in frame_paths]


def to_device(batch: Dict, device, dtype) -> Dict:
    out = {}
    for k, v in batch.items():
        if isinstance(v, torch.Tensor):
            v = v.to(device=device)
            if torch.is_floating_point(v):
                v = v.to(dtype=dtype)
        out[k] = v
    return out


def video_token_id(processor, model) -> int:
    if getattr(processor, "video_token_id", None) is not None:
        return int(processor.video_token_id)
    if getattr(model.config, "video_token_id", None) is not None:
        return int(model.config.video_token_id)
    return int(processor.tokenizer.convert_tokens_to_ids(processor.video_token))


def merged_grid(video_grid_thw: torch.Tensor, model):
    """(T, H, W) of the video tokens after Qwen3-VL's spatial merge."""
    merge = int(getattr(model.config.vision_config, "spatial_merge_size", 1))
    t, h, w = video_grid_thw.tolist()
    return t, h // merge, w // merge


def run_over_videos(input_root, output_root, stride, extract_fn):
    """Apply extract_fn(frame_paths) -> dict to every clip and save it as
    <output_root>/<video_id>/<start>_<end>.pt. Existing files are skipped."""
    input_root, output_root = Path(input_root), Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    error_log = output_root / "errors.jsonl"
    videos = sorted(p for p in input_root.iterdir() if p.is_dir())

    done = skipped = failed = 0
    for i, video_dir in enumerate(videos):
        print(f"[{i + 1}/{len(videos)}] {video_dir.name}")
        out_dir = output_root / video_dir.name
        out_dir.mkdir(parents=True, exist_ok=True)
        for frame_paths in build_clip_windows(list_frame_files(video_dir), NUM_FRAMES, stride):
            name = clip_name(frame_paths)
            save_path, tmp_path = out_dir / f"{name}.pt", out_dir / f"{name}.tmp.pt"
            if save_path.exists():
                skipped += 1
                continue
            try:
                torch.save(extract_fn(frame_paths), tmp_path)
                os.replace(tmp_path, save_path)
                done += 1
            except Exception as e:
                failed += 1
                with open(error_log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"video": video_dir.name, "clip": name, "error": str(e)}) + "\n")
                print(f"  ERROR {name}: {e}")
            finally:
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
    print(f"done={done} skipped={skipped} failed={failed}")
