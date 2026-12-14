"""Clip-aligned dataset: precomputed exocentric VLM features paired with egocentric frames."""

import os
import logging

import cv2
import imageio
import numpy as np
import torch
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# Qwen3-VL semantic context: video-token hidden states of the 12th decoder layer
# from the top, extracted with the prompt placed before the video.
DEFAULT_FEATURE_KEY = "hidden_m12_promptfirst_tsd"



class ClipDataset(Dataset):
    """17-frame clips: exocentric semantic context and the paired egocentric frames."""

    def __init__(
        self,
        vlm_exo_path: str,
        ego_frame_path: str,
        feature_key: str = DEFAULT_FEATURE_KEY,
        num_frames: int = 17,
        num_tokens: int = 100,
        vlm_dim: int = 4096,
        height: int = 256,
        width: int = 256,
    ):
        super().__init__()
        assert (num_frames - 1) % 4 == 0, (
            f"num_frames={num_frames} must satisfy (num_frames-1) % 4 == 0 "
            f"for the Wan2.x VAE temporal downsampling (e.g. 5,9,13,17,21)."
        )

        self.vlm_exo_path        = vlm_exo_path
        self.ego_frame_path      = ego_frame_path
        self.feature_key         = feature_key
        self.num_frames          = num_frames
        self.height              = height
        self.width               = width
        # Qwen3-VL merges every 2 frames into one temporal position.
        self.feature_shape       = ((num_frames + 1) // 2, num_tokens, vlm_dim)

        # ── Build paired sample list: (video_id, clip_stem) ──────────────────
        exo_vids = set(
            d for d in os.listdir(vlm_exo_path)
            if os.path.isdir(os.path.join(vlm_exo_path, d))
        )
        ego_vids = set(
            d for d in os.listdir(ego_frame_path)
            if os.path.isdir(os.path.join(ego_frame_path, d))
        )
        common_vids = sorted(exo_vids & ego_vids)
        assert len(common_vids) > 0, (
            f"No matching clips found.\n"
            f"  vlm_exo_path   : {vlm_exo_path}  ({len(exo_vids)} subdirs)\n"
            f"  ego_frame_path : {ego_frame_path} ({len(ego_vids)} subdirs)"
        )

        # Enumerate clip feature files for each paired video.
        self.samples = []
        for vid in common_vids:
            exo_dir = os.path.join(vlm_exo_path, vid)
            for fname in sorted(os.listdir(exo_dir)):
                if not fname.endswith(".pt"):
                    continue
                stem = fname[:-3]
                parts = stem.split("_")
                if len(parts) != 2:
                    logger.warning(f"Unexpected clip filename: {vid}/{fname}, skipping.")
                    continue
                start_f = int(parts[0])
                end_f   = int(parts[1])
                span = end_f - start_f + 1
                assert span == num_frames, (
                    f"Clip {vid}/{fname} has frame span {span} "
                    f"(start={start_f}, end={end_f}) but num_frames={num_frames}. "
                    f"VLM features assume the clip's exact [start_f, end_f] window; "
                    f"a mismatch would silently break ego<->VLM temporal alignment."
                )
                self.samples.append((vid, stem, start_f, end_f))

        assert len(self.samples) > 0, (
            f"No clip .pt files found under {vlm_exo_path}."
        )
        logger.info(
            f"ClipDataset: {len(common_vids)} videos, "
            f"{len(self.samples)} clip samples "
            f"(feature_key='{self.feature_key}', "
            f"expected_shape={self.feature_shape})."
        )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _sample_indices(self, start_f: int, end_f: int):
        """Return the exact frame interval used to extract the paired VLM feature."""
        return list(range(start_f, end_f + 1))

    def _read_frame(self, path: str) -> np.ndarray:
        frame = imageio.imread(path)
        if frame.ndim == 2:
            frame = np.stack([frame, frame, frame], axis=-1)
        frame = cv2.resize(
            frame, (self.width, self.height), interpolation=cv2.INTER_LINEAR
        )
        return frame

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        try:
            return self._load_item(idx)
        except Exception as exc:
            vid, stem = self.samples[idx][:2]
            raise RuntimeError(f"Failed to load clip {vid}/{stem}: {exc}") from exc

    def _load_item(self, idx: int) -> dict:
        vid, stem, start_f, end_f = self.samples[idx]
        indices = self._sample_indices(start_f, end_f)
        fname = f"{stem}.pt"

        # ── VLM features ──────────────────────────────────────────────────
        pt_path = os.path.join(self.vlm_exo_path, vid, fname)
        data = torch.load(pt_path, map_location="cpu", weights_only=False)

        if self.feature_key not in data:
            raise KeyError(
                f"Feature key '{self.feature_key}' not found in {pt_path}. "
                f"Available keys: {list(data.keys())}"
            )

        exo_cond_features = data[self.feature_key]
        if exo_cond_features.shape != torch.Size(self.feature_shape):
            raise ValueError(
                f"Unexpected feature shape {tuple(exo_cond_features.shape)} "
                f"in {pt_path} (key='{self.feature_key}'). "
                f"Expected {self.feature_shape}."
            )
        if exo_cond_features.dtype != torch.bfloat16:
            exo_cond_features = exo_cond_features.to(torch.bfloat16)

        # ── Ego frames ────────────────────────────────────────────────────
        ego_dir    = os.path.join(self.ego_frame_path, vid)
        ego_frames = []
        for i in indices:
            ego_frames.append(self._read_frame(os.path.join(ego_dir, f"{i:05d}.jpg")))
        ego = self._to_tensor(ego_frames)

        out = {
            "exo_cond_features": exo_cond_features,
            "ego"              : ego,
            "name"             : f"{vid}/{stem}",
        }
        return out

    @staticmethod
    def _to_tensor(frames) -> torch.Tensor:
        arr = np.stack(frames, axis=0).astype(np.float32)
        arr = arr / 127.5 - 1.0
        arr = arr.transpose(3, 0, 1, 2)
        return torch.from_numpy(arr)
