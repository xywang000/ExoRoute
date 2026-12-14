#!/usr/bin/env python3
"""ExoRoute training: adapt Wan2.2 to exocentric semantic-context conditioning."""

import argparse
import contextlib
import logging
import math
import os
import random
import sys

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import GradScaler
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.checkpoint import checkpoint as gradient_checkpoint
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from wan.modules.model import WanModel, add_exo_condition
from wan.modules.vae2_2 import Wan2_2_VAE
from loaders import ClipDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)
logger = logging.getLogger(__name__)


def set_random_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Text-context strategies  (no T5 text encoder needed)
# ─────────────────────────────────────────────────────────────────────────────

class NullTextContext(nn.Module):
    def __init__(self, text_dim: int = 4096):
        super().__init__()
        self.text_dim = text_dim

    def forward(self, batch_size: int, device, dtype) -> list:
        zero = torch.zeros(1, self.text_dim, device=device, dtype=dtype)
        return [zero] * batch_size


class LearnedTaskEmbedding(nn.Module):
    def __init__(self, num_tokens: int = 4, text_dim: int = 4096, init_std: float = 0.02):
        super().__init__()
        self.embedding = nn.Parameter(torch.randn(num_tokens, text_dim) * init_std)

    def forward(self, batch_size: int, device, dtype) -> list:
        emb = self.embedding.to(device=device, dtype=dtype)
        return [emb for _ in range(batch_size)]


def build_context_module(args) -> nn.Module:
    if args.context_mode == "null":
        logger.info("Text context: NullTextContext (zeros).")
        return NullTextContext(text_dim=args.text_dim)
    elif args.context_mode == "learned":
        logger.info(
            f"Text context: LearnedTaskEmbedding "
            f"(num_tokens={args.num_task_tokens}, text_dim={args.text_dim})."
        )
        return LearnedTaskEmbedding(
            num_tokens=args.num_task_tokens,
            text_dim=args.text_dim,
        )
    else:
        raise ValueError(f"Unknown context_mode: {args.context_mode!r}")


# ─────────────────────────────────────────────────────────────────────────────
# 2.  LoRA
# ─────────────────────────────────────────────────────────────────────────────

class LoRALinear(nn.Module):
    def __init__(self, linear: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.original = linear
        self.rank = rank
        self.scale = alpha / rank

        device = linear.weight.device
        dtype  = linear.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, linear.in_features, device=device, dtype=dtype))
        self.lora_B = nn.Parameter(torch.zeros(linear.out_features, rank,  device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (
            self.original(x)
            + self.scale * F.linear(F.linear(x, self.lora_A), self.lora_B)
        )


def inject_lora(model: WanModel, rank: int, alpha: float) -> list:
    lora_params = []
    for block in model.blocks:
        for attn_name in ("self_attn", "cross_attn"):
            attn = getattr(block, attn_name, None)
            if attn is None:
                continue
            for attr in ("q", "k", "v", "o"):
                linear = getattr(attn, attr, None)
                if not isinstance(linear, nn.Linear):
                    continue
                lora_mod = LoRALinear(linear, rank, alpha)
                setattr(attn, attr, lora_mod)
                lora_params += [lora_mod.lora_A, lora_mod.lora_B]

    num_modules = len(lora_params) // 2
    logger.info(
        f"Attn LoRA injected into {num_modules} linear layers "
        f"(rank={rank}, alpha={alpha}, scale={alpha/rank:.3f})."
    )
    return lora_params


def inject_ffn_lora(model: WanModel, rank: int, alpha: float) -> list:
    lora_params = []
    for block in model.blocks:
        ffn = getattr(block, "ffn", None)
        if not isinstance(ffn, nn.Sequential):
            continue
        for idx in (0, 2):
            if isinstance(ffn[idx], nn.Linear):
                lora_mod = LoRALinear(ffn[idx], rank, alpha)
                ffn[idx] = lora_mod
                lora_params += [lora_mod.lora_A, lora_mod.lora_B]

    num_modules = len(lora_params) // 2
    logger.info(
        f"FFN LoRA injected into {num_modules} linear layers "
        f"(rank={rank}, alpha={alpha}, scale={alpha/rank:.3f})."
    )
    return lora_params


def collect_trainable_norm_params(model: WanModel) -> list:
    param_map = dict(model.named_parameters())
    results   = []
    for i in range(len(model.blocks)):
        key = f"blocks.{i}.modulation"
        if key in param_map:
            results.append((key, param_map[key]))
        for sfx in ("norm3.weight", "norm3.bias"):
            key = f"blocks.{i}.{sfx}"
            if key in param_map:
                results.append((key, param_map[key]))

    total = sum(p.numel() for _, p in results)
    logger.info(
        f"Norm/modulation params: {len(results)} tensors, {total:,} params total."
    )
    return results


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Gradient checkpointing
# ─────────────────────────────────────────────────────────────────────────────

def apply_gradient_checkpointing(model: WanModel):
    """Wrap each WanAttentionBlock.forward with gradient checkpointing."""
    for block in model.blocks:
        _orig_fwd = block.forward

        def _ckpt_fwd(x, e, seq_lens, grid_sizes, freqs, context, context_lens,
                      z_ctx=None, _fwd=_orig_fwd):
            return gradient_checkpoint(
                _fwd,
                x, e, seq_lens, grid_sizes, freqs, context, context_lens, z_ctx,
                use_reentrant=False,
            )
        block.forward = _ckpt_fwd

    logger.info(
        f"Gradient checkpointing enabled on {len(model.blocks)} WanAttentionBlocks."
    )


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Misc helpers
# ─────────────────────────────────────────────────────────────────────────────

def is_main_process() -> bool:
    return (not dist.is_available()) or (not dist.is_initialized()) or (dist.get_rank() == 0)


def setup_ddp() -> int:
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    if "LOCAL_RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(local_rank)
    return local_rank


def teardown_ddp():
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def compute_seq_len(lat_T: int, lat_H: int, lat_W: int,
                    patch_t: int = 1, patch_h: int = 2, patch_w: int = 2) -> int:
    return (lat_T // patch_t) * (lat_H // patch_h) * (lat_W // patch_w)


def wrap_loader(loader, sampler=None, epoch=0):
    """Iterate over the loader forever, reshuffling the distributed sampler every epoch."""
    while True:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in loader:
            yield batch
        epoch += 1


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Trainer
# ─────────────────────────────────────────────────────────────────────────────

class ExoRouteTrainer:

    # Wan2.2 TI2V-5B: Wan2_2_VAE has stride (4, 16, 16)
    VAE_TEMPORAL_STRIDE = 4
    VAE_SPATIAL_STRIDE  = 16

    def __init__(self, args):
        self.args   = args
        self.device = torch.device(f"cuda:{args.local_rank}")
        self.dtype  = torch.bfloat16 if args.bf16 else torch.float16

        if is_main_process():
            os.makedirs(args.output_dir, exist_ok=True)
            self.writer = SummaryWriter(os.path.join(args.output_dir, "logs"))
        else:
            self.writer = None

        # ── VAE  (frozen, float32 for numerical stability) ─────────────────
        logger.info("Loading Wan2_2_VAE …")
        self.vae = Wan2_2_VAE(
            vae_pth = args.vae_path,
            dtype   = torch.float32,
            device  = str(self.device),
        )

        # ── DiT backbone ───────────────────────────────────────────────────
        logger.info(f"Loading WanModel from {args.model_path} …")
        self.model = WanModel.from_pretrained(args.model_path)
        self.model = self.model.to(dtype=self.dtype, device=self.device)

        # ── Semantic-context conditioning ──────────────────────────────────
        add_exo_condition(
            self.model,
            vlm_dim             = args.vlm_dim,
            num_tokens          = args.num_tokens,
            num_frames          = args.num_frames,
            context_dim         = args.context_dim,
            inject_blocks_start = args.inject_blocks_start,
            inject_blocks_end   = args.inject_blocks_end,
            gate_init           = args.gate_init,
            device              = self.device,
            dtype               = self.dtype,
        )
        logger.info(
            f"Semantic-context conditioning added to blocks "
            f"{args.inject_blocks_start}-{self.model.inject_blocks_end}."
        )

        # Freeze the backbone; train the conditioning branch, LoRA and task context.
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.cond_params = list(self.model.temporal_resampler.parameters())
        self.cond_params.append(self.model.context_null_embed)
        for block in self.model.blocks:
            if hasattr(block, 'context_cross_attn'):
                self.cond_params += list(block.context_cross_attn.parameters())
                self.cond_params += list(block.context_ln.parameters())
                self.cond_params.append(block.context_gate)
        for p in self.cond_params:
            p.requires_grad_(True)

        # ── Inject attention LoRA ──────────────────────────────────────────
        self.lora_params = inject_lora(self.model, args.lora_rank, args.lora_alpha)
        train_lora = bool(getattr(args, 'train_lora', True))
        for p in self.lora_params:
            p.requires_grad_(train_lora)

        # ── FFN LoRA (optional) ────────────────────────────────────────────
        self.ffn_lora_params = []
        if args.ffn_lora:
            self.ffn_lora_params = inject_ffn_lora(
                self.model, args.ffn_lora_rank, args.ffn_lora_alpha)
            for p in self.ffn_lora_params:
                p.requires_grad_(True)

        # ── Norm / modulation (optional) ──────────────────────────────────
        self.norm_params = []
        if args.train_norm:
            self.norm_params = collect_trainable_norm_params(self.model)
            for _, p in self.norm_params:
                p.requires_grad_(True)

        # ── Gradient checkpointing (optional) ─────────────────────────────
        if args.gradient_checkpointing:
            apply_gradient_checkpointing(self.model)

        # ── Text context module (lives outside DDP) ────────────────────────
        self.ctx_module = build_context_module(args).to(device=self.device)

        # ── Trainable param summary ────────────────────────────────────────
        ctx_params   = list(self.ctx_module.parameters())
        norm_tensors = [p for _, p in self.norm_params]
        trainable = (self.cond_params
                     + (self.lora_params if train_lora else [])
                     + self.ffn_lora_params + norm_tensors + ctx_params)

        def count(params):
            return sum(p.numel() for p in params)
        logger.info(
            f"Trainable params: {count(trainable):,} "
            f"(conditioning={count(self.cond_params):,}, "
            f"attn_LoRA={count(self.lora_params) if train_lora else 0:,}, "
            f"ffn_LoRA={count(self.ffn_lora_params):,}, norm={count(norm_tensors):,}, "
            f"task_context={count(ctx_params):,}); "
            f"total model params: {count(self.model.parameters()):,}"
        )

        # ── Resume from checkpoint (before DDP wrap) ───────────────────────
        self.start_iter = 0
        self.last_saved_iter = None
        if args.resume_ckpt:
            self._load_checkpoint(args.resume_ckpt)

        # ── DDP wrap ───────────────────────────────────────────────────────
        if dist.is_available() and dist.is_initialized():
            self.model = DDP(
                self.model,
                device_ids             = [args.local_rank],
                output_device          = args.local_rank,
                # Conditioning dropout leaves either the resampler or the null
                # context unused in a step.
                find_unused_parameters = True,
            )

        # The task context lives outside DDP; start every rank from rank 0's values.
        if dist.is_available() and dist.is_initialized():
            for p in self.ctx_module.parameters():
                dist.broadcast(p.data, src=0)

        # ── Optimiser ───────────────────────────────────────────────────
        self.opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
        self.lr_scheduler = self._build_lr_scheduler()
        self.scaler = GradScaler("cuda", enabled=(not args.bf16))

        optimizer_restored = False
        warmstart_only = False
        if getattr(self, "_pending_opt_state", None) is not None:
            try:
                pending_opt_state = self._pending_opt_state
                saved_groups = pending_opt_state.get("param_groups", [])
                current_groups = self.opt.param_groups
                if len(saved_groups) != len(current_groups):
                    raise ValueError(
                        f"optimizer group count changed: checkpoint has "
                        f"{len(saved_groups)}, current run has {len(current_groups)}")

                saved_state = pending_opt_state.get("state", {})
                for group_idx, (saved_group, current_group) in enumerate(
                        zip(saved_groups, current_groups)):
                    saved_params = saved_group.get("params", [])
                    current_params = current_group.get("params", [])
                    if len(saved_params) != len(current_params):
                        raise ValueError(
                            f"optimizer group {group_idx} param count changed: "
                            f"checkpoint has {len(saved_params)}, current run has "
                            f"{len(current_params)}")
                    for param_idx, (saved_param_id, current_param) in enumerate(
                            zip(saved_params, current_params)):
                        state = saved_state.get(saved_param_id, {})
                        for state_key, state_value in state.items():
                            if (torch.is_tensor(state_value)
                                    and state_value.ndim > 0
                                    and tuple(state_value.shape) != tuple(current_param.shape)):
                                raise ValueError(
                                    f"optimizer state shape mismatch at group "
                                    f"{group_idx} param {param_idx} {state_key}: "
                                    f"checkpoint {tuple(state_value.shape)} vs "
                                    f"current {tuple(current_param.shape)}")

                self.opt.load_state_dict(pending_opt_state)
                optimizer_restored = True
                logger.info(f"Optimizer state restored (resuming from iter {self.start_iter}).")
            except ValueError as exc:
                warmstart_only = True
                logger.warning(
                    "Optimizer state does not match current trainable tensor set; "
                    "treating checkpoint as model-weight warmstart only and "
                    "resetting training iteration to 0: %s", exc)
                self.start_iter = 0
                self._pending_opt_state = None
                self._pending_scheduler_state = None
                self._pending_scaler_state = None
        elif self.start_iter > 0:
            warmstart_only = True
            logger.info(
                "Checkpoint has no optimizer state; treating checkpoint as "
                "model-weight warmstart only and resetting training iteration to 0."
            )
            self.start_iter = 0

        if optimizer_restored and getattr(self, "_pending_scheduler_state", None) is not None:
            try:
                self.lr_scheduler.load_state_dict(self._pending_scheduler_state)
                logger.info("LR scheduler state restored.")
            except ValueError as exc:
                logger.warning(
                    "Skipping LR scheduler state restore because optimizer "
                    "groups changed between checkpoints: %s", exc)
        elif optimizer_restored and self.start_iter > 0:
            # Backward-compatible resume from checkpoints created before the
            # scheduler existed. Scheduler steps are optimizer steps.
            resume_opt_step = self.start_iter // max(1, args.gradient_accumulation_steps)
            self.lr_scheduler.last_epoch = resume_opt_step
            lr_scale = self._lr_scale(resume_opt_step)
            for base_lr, group in zip(self.lr_scheduler.base_lrs,
                                      self.opt.param_groups):
                group["lr"] = base_lr * lr_scale
        elif warmstart_only:
            logger.info("LR scheduler starts fresh for warmstart training.")
        if (getattr(self, "_pending_scaler_state", None) is not None
                and self.scaler.is_enabled()):
            self.scaler.load_state_dict(self._pending_scaler_state)
        self._pending_opt_state    = None
        self._pending_scheduler_state = None
        self._pending_scaler_state = None

        # ── Data ───────────────────────────────────────────────────────────
        dataset = ClipDataset(
            vlm_exo_path       = args.vlm_exo_path,
            ego_frame_path     = args.ego_path,
            feature_key        = args.feature_key,
            num_frames         = args.num_frames,
            num_tokens         = args.num_tokens,
            vlm_dim            = args.vlm_dim,
            height             = args.height,
            width              = args.width,
        )
        sampler = (
            DistributedSampler(dataset, shuffle=True)
            if (dist.is_available() and dist.is_initialized())
            else None
        )
        loader = DataLoader(
            dataset,
            batch_size  = args.batch_size,
            sampler     = sampler,
            shuffle     = (sampler is None),
            num_workers = args.num_workers,
            pin_memory  = True,
            drop_last   = True,
        )
        self.loader = wrap_loader(loader, sampler, epoch=self.start_iter // max(1, len(loader)))

    def _lr_scale(self, opt_step: int) -> float:
        scheduler_type = getattr(self.args, "lr_scheduler", "constant")
        warmup_steps = max(0, int(getattr(self.args, "lr_warmup_steps", 0)))
        min_ratio = float(getattr(self.args, "lr_min_ratio", 0.0))
        grad_acc = max(1, int(getattr(self.args, "gradient_accumulation_steps", 1)))
        total_steps = max(1, math.ceil(self.args.total_iters / grad_acc))

        if scheduler_type == "constant":
            return 1.0

        if warmup_steps > 0 and opt_step < warmup_steps:
            return max(1e-8, float(opt_step + 1) / float(warmup_steps))

        if scheduler_type == "constant_with_warmup":
            return 1.0

        if scheduler_type == "cosine":
            decay_steps = max(1, total_steps - warmup_steps)
            progress = min(1.0, max(0.0, (opt_step - warmup_steps) / decay_steps))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + (1.0 - min_ratio) * cosine

        raise ValueError(f"Unknown lr_scheduler: {scheduler_type!r}")

    def _build_lr_scheduler(self):
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.opt,
            lr_lambda=self._lr_scale,
        )
        logger.info(
            "LR scheduler: %s (warmup_steps=%d opt steps, min_ratio=%.4f).",
            self.args.lr_scheduler,
            self.args.lr_warmup_steps,
            self.args.lr_min_ratio,
        )
        return scheduler

    # ------------------------------------------------------------------
    # VAE encoding
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _encode(self, videos_BCTHW: torch.Tensor) -> list:
        videos_BCTHW = videos_BCTHW.to(device=self.device, dtype=torch.float32)
        video_list   = [videos_BCTHW[i] for i in range(videos_BCTHW.size(0))]
        return self.vae.encode(video_list)

    # ------------------------------------------------------------------
    # Single training step
    # ------------------------------------------------------------------

    def _training_step(self, batch: dict) -> torch.Tensor:
        exo_cond = batch["exo_cond_features"]  # [B, 9, K, vlm_dim] bfloat16, cpu
        ego_vid  = batch["ego"]                # [B, C, T, H, W] float32, cpu
        B = ego_vid.size(0)

        # 1. Encode ego with frozen VAE (fp32, no grad)
        z_ego_list = self._encode(ego_vid)

        # 2. Move exo features to GPU in training dtype
        exo_cond = exo_cond.to(device=self.device, dtype=self.dtype)

        # Joint conditional dropout for classifier-free guidance.
        p_drop = float(getattr(self.args, 'cond_dropout_prob', 0.0) or 0.0)
        drop_condition = p_drop > 0.0 and random.random() < p_drop
        exo_cond_fwd = None if drop_condition else exo_cond

        # 3. Sample timestep t ∈ [0, 1]  (rectified flow)
        t = torch.rand(B, device=self.device, dtype=torch.float32)

        # 4. Build noisy ego inputs + velocity targets
        x_inputs  = []
        v_targets = []
        for i, z_ego in enumerate(z_ego_list):
            z_ego = z_ego.to(dtype=self.dtype)
            noise = torch.randn_like(z_ego)
            ti    = t[i].view(1, 1, 1, 1)
            x_inputs.append((1.0 - ti) * z_ego + ti * noise)
            v_targets.append(noise - z_ego)

        # 5. Sequence length for Wan positional encoding
        _, lat_T, lat_H, lat_W = x_inputs[0].shape
        seq_len = compute_seq_len(lat_T, lat_H, lat_W)

        # 6. Discrete timestep (0-999) + text/task context
        t_int   = (t * 999.0).long()
        context = self.ctx_module(B, self.device, self.dtype)

        # 7. Forward through model (must go via self.model to preserve DDP sync)
        with torch.amp.autocast('cuda', dtype=self.dtype, enabled=True):
            v_preds = self.model(
                x                 = x_inputs,
                t                 = t_int,
                context           = context,
                seq_len           = seq_len,
                exo_cond_features = exo_cond_fwd,   # [B, 9, K, vlm_dim] or None (joint drop)
            )

        # 8. Rectified-flow velocity objective.
        loss = torch.stack([
            F.mse_loss(v_pred.float(), v_tgt.float())
            for v_pred, v_tgt in zip(v_preds, v_targets)
        ]).mean()
        return loss

    # ------------------------------------------------------------------
    # Checkpoint helpers  (save only trainable tensors)
    # ------------------------------------------------------------------

    def _collect_trainable_state_dict(self) -> dict:
        raw_model = self.model.module if isinstance(self.model, DDP) else self.model
        sd = {}

        # Semantic-context branch
        for k, v in raw_model.temporal_resampler.state_dict().items():
            sd[f"temporal_resampler.{k}"] = v.cpu()
        sd['context_null_embed'] = raw_model.context_null_embed.data.cpu()
        for i, block in enumerate(raw_model.blocks):
            if hasattr(block, 'context_cross_attn'):
                for k, v in block.context_cross_attn.state_dict().items():
                    sd[f"blocks.{i}.context_cross_attn.{k}"] = v.cpu()
                for k, v in block.context_ln.state_dict().items():
                    sd[f"blocks.{i}.context_ln.{k}"] = v.cpu()
                sd[f"blocks.{i}.context_gate"] = block.context_gate.data.cpu()

        # LoRA tensors (both attn and optional ffn)
        for name, mod in raw_model.named_modules():
            if isinstance(mod, LoRALinear):
                sd[f"{name}.lora_A"] = mod.lora_A.data.cpu()
                sd[f"{name}.lora_B"] = mod.lora_B.data.cpu()

        # Optional norm / modulation params
        for name, p in self.norm_params:
            sd[f"norm_mod.{name}"] = p.data.cpu()

        # Context module (lives outside raw_model)
        for k, v in self.ctx_module.state_dict().items():
            sd[f"ctx_module.{k}"] = v.cpu()

        return sd

    def _save_checkpoint(self, iteration: int):
        if not is_main_process():
            return
        ckpt = {
            "iteration"   : iteration,
            "context_mode": self.args.context_mode,
            "condition_meta": {
                k: getattr(self.args, k) for k in (
                    "feature_key", "vlm_dim", "num_tokens", "num_frames",
                    "context_dim", "inject_blocks_start",
                    "inject_blocks_end", "gate_init")
            },
            "lora_rank"   : self.args.lora_rank,
            "lora_alpha"  : self.args.lora_alpha,
            "train_lora"  : self.args.train_lora,
            "trainable_sd": self._collect_trainable_state_dict(),
            "opt"         : self.opt.state_dict(),
            "lr_scheduler": self.lr_scheduler.state_dict(),
            "scaler"      : self.scaler.state_dict(),
        }
        self.last_saved_iter = iteration
        path = os.path.join(self.args.output_dir, f"ckpt_{iteration:08d}.pth")
        torch.save(ckpt, path)
        torch.save(ckpt, os.path.join(self.args.output_dir, "ckpt_latest.pth"))
        logger.info(f"Checkpoint saved → {path}")

    def _load_checkpoint(self, ckpt_path: str):
        logger.info(f"Resuming from {ckpt_path} …")
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.start_iter = ckpt.get("iteration", 0)
        sd = ckpt["trainable_sd"]

        self._pending_opt_state       = ckpt.get("opt", None)
        self._pending_scheduler_state = ckpt.get("lr_scheduler", None)
        self._pending_scaler_state    = ckpt.get("scaler", None)

        raw_model = self.model  # DDP not yet wrapped at load time

        def sub(prefix):
            return {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix)}

        # Semantic-context branch
        if sub("temporal_resampler."):
            raw_model.temporal_resampler.load_state_dict(sub("temporal_resampler."), strict=True)
        if 'context_null_embed' in sd:
            raw_model.context_null_embed.data.copy_(sd['context_null_embed'])
        for i, block in enumerate(raw_model.blocks):
            if hasattr(block, 'context_cross_attn'):
                if sub(f"blocks.{i}.context_cross_attn."):
                    block.context_cross_attn.load_state_dict(
                        sub(f"blocks.{i}.context_cross_attn."), strict=True)
                block.context_ln.load_state_dict(sub(f"blocks.{i}.context_ln."), strict=False)
                gate_key = f"blocks.{i}.context_gate"
                if gate_key in sd:
                    block.context_gate.data.copy_(sd[gate_key])

        # LoRA
        for name, mod in raw_model.named_modules():
            if isinstance(mod, LoRALinear):
                key_A = f"{name}.lora_A"
                key_B = f"{name}.lora_B"
                if key_A in sd:
                    mod.lora_A.data.copy_(sd[key_A].to(mod.lora_A.device))
                    mod.lora_B.data.copy_(sd[key_B].to(mod.lora_B.device))

        # Norm / modulation
        for name, p in self.norm_params:
            key = f"norm_mod.{name}"
            if key in sd:
                p.data.copy_(sd[key].to(p.device))

        # Context module
        ctx_sd = {k[len("ctx_module."):]: v
                  for k, v in sd.items() if k.startswith("ctx_module.")}
        if ctx_sd:
            self.ctx_module.load_state_dict(ctx_sd, strict=False)

        logger.info(f"Model weights loaded (iteration={self.start_iter}).")

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    def train(self):
        args     = self.args
        model    = self.model
        grad_acc = getattr(args, "gradient_accumulation_steps", 1)

        model.train()
        self.ctx_module.train()

        # ctx_module lives outside DDP, include it explicitly for clipping
        _clip_params = (
            [p for p in model.parameters() if p.requires_grad]
            + list(self.ctx_module.parameters())
        )

        pbar = tqdm(
            range(self.start_iter, args.total_iters),
            desc    = "Training",
            disable = not is_main_process(),
        )

        accum_loss = 0.0
        self.opt.zero_grad(set_to_none=True)

        for it in pbar:
            batch    = next(self.loader)
            is_accum = ((it + 1) % grad_acc != 0)

            # DDP no_sync during accumulation, real sync on boundary
            ddp_ctx = (
                model.no_sync()
                if (is_accum and isinstance(model, DDP))
                else contextlib.nullcontext()
            )
            with ddp_ctx:
                loss = self._training_step(batch) / grad_acc
                if self.scaler.is_enabled():
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()

            accum_loss += loss.item()

            if not is_accum:
                # ctx_module gradients are NOT inside DDP; all-reduce manually
                if dist.is_available() and dist.is_initialized():
                    for p in self.ctx_module.parameters():
                        if p.grad is not None:
                            dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)

                if self.scaler.is_enabled():
                    self.scaler.unscale_(self.opt)
                    nn.utils.clip_grad_norm_(_clip_params, max_norm=1.0)
                    self.scaler.step(self.opt)
                    self.scaler.update()
                else:
                    nn.utils.clip_grad_norm_(_clip_params, max_norm=1.0)
                    self.opt.step()

                self.lr_scheduler.step()
                self.opt.zero_grad(set_to_none=True)

                if is_main_process():
                    opt_step = (it + 1) // grad_acc
                    if opt_step % 10 == 0:
                        pbar.set_postfix(loss=f"{accum_loss:.4f}")
                        if self.writer is not None:
                            self.writer.add_scalar("train/loss", accum_loss, opt_step)

                accum_loss = 0.0

            # Save only after a complete optimizer step; the stored iteration
            # is the number of finished iterations, where training resumes.
            if is_main_process() and not is_accum and (it + 1) % args.save_every == 0:
                self._save_checkpoint(it + 1)

        if is_main_process():
            if self.last_saved_iter != args.total_iters:
                self._save_checkpoint(args.total_iters)
            if self.writer:
                self.writer.close()
        logger.info("Training complete.")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Config loading  (YAML → argparse namespace)
# ─────────────────────────────────────────────────────────────────────────────

def _load_yaml(path: str) -> dict:
    cfg_dir = os.path.dirname(os.path.abspath(path))

    with open(path) as f:
        raw = yaml.safe_load(f)

    flat = {}

    # Simple top-level keys
    for key in (
        "model_path", "vae_path", "output_dir", "resume_ckpt",
        "num_frames", "height", "width",
        "num_workers",
        "batch_size", "gradient_accumulation_steps",
        "lr", "lr_scheduler", "lr_warmup_steps", "lr_min_ratio",
        "total_iters", "save_every", "bf16",
        "gradient_checkpointing", "seed",
        "lora_rank", "lora_alpha", "train_lora",
        "ffn_lora", "ffn_lora_rank", "ffn_lora_alpha",
        "train_norm",
        "context_mode", "num_task_tokens", "text_dim",
        "cond_dropout_prob",
    ):
        if key in raw and raw[key] is not None:
            flat[key] = raw[key]

    # Dataset paths
    datadir = raw.get("datadir", "")
    if not os.path.isabs(datadir):
        datadir = os.path.normpath(os.path.join(cfg_dir, "..", datadir))

    train_sec = raw.get("train", {})
    if "vlm_exo_path" in train_sec:
        flat["vlm_exo_path"] = os.path.join(datadir, train_sec["vlm_exo_path"])
    if "ego_path" in train_sec:
        flat["ego_path"] = os.path.join(datadir, train_sec["ego_path"])

    # exo_condition section
    exo_sec = raw.get("exo_condition", {})

    if "feature_key" in exo_sec and exo_sec["feature_key"] is not None:
        flat["feature_key"] = exo_sec["feature_key"]

    for key in ("vlm_dim", "num_tokens", "context_dim",
                "inject_blocks_start", "inject_blocks_end", "gate_init"):
        if exo_sec.get(key) is not None:
            flat[key] = exo_sec[key]

    # Resolve model / output paths relative to config dir
    for key in ("model_path", "vae_path", "output_dir"):
        if key in flat and not os.path.isabs(flat[key]):
            flat[key] = os.path.normpath(os.path.join(cfg_dir, "..", flat[key]))

    return flat


def parse_args():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config",     default=None)
    pre.add_argument("--local_rank", type=int, default=0)
    pre_args, remaining = pre.parse_known_args()

    defaults = {}
    if pre_args.config:
        defaults.update(_load_yaml(pre_args.config))
        logger.info(f"Loaded config: {pre_args.config}")

    p = argparse.ArgumentParser(
        description="ExoRoute training",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        parents=[pre],
    )

    g = p.add_argument_group("Paths")
    g.add_argument("--model_path")
    g.add_argument("--vae_path")
    g.add_argument("--vlm_exo_path")
    g.add_argument("--ego_path")
    g.add_argument("--output_dir")
    g.add_argument("--resume_ckpt", default=None)

    g = p.add_argument_group("Data")
    g.add_argument("--feature_key",
                   help="Key used to read precomputed VLM features from .pt files.")
    g.add_argument("--num_frames",          type=int)
    g.add_argument("--height",              type=int)
    g.add_argument("--width",               type=int)
    g.add_argument("--num_workers",         type=int)

    g = p.add_argument_group("Training")
    g.add_argument("--batch_size",                  type=int)
    g.add_argument("--gradient_accumulation_steps", type=int)
    g.add_argument("--lr",                          type=float)
    g.add_argument("--lr_scheduler",                choices=["constant", "constant_with_warmup", "cosine"])
    g.add_argument("--lr_warmup_steps",             type=int,
                   help="Warmup length in optimizer steps, not raw dataloader iterations.")
    g.add_argument("--lr_min_ratio",                type=float,
                   help="Final LR ratio for cosine decay, relative to --lr.")
    g.add_argument("--total_iters",                 type=int)
    g.add_argument("--save_every",                  type=int)
    g.add_argument("--seed",                        type=int, default=None)
    g.add_argument("--bf16",                        action="store_true")
    g.add_argument("--gradient_checkpointing",      action="store_true")
    g.add_argument("--cond_dropout_prob",           type=float,
                   help="Per-batch conditional dropout for classifier-free guidance.")

    g = p.add_argument_group("Attention LoRA")
    g.add_argument("--lora_rank",  type=int)
    g.add_argument("--lora_alpha", type=float)
    g.add_argument("--train_lora",
                   type=lambda v: str(v).lower() in ("1","true","yes"),
                   help="If false, inject LoRA modules for checkpoint compatibility but freeze them.")

    g = p.add_argument_group("FFN LoRA & Norm")
    g.add_argument("--ffn_lora",       action="store_true")
    g.add_argument("--ffn_lora_rank",  type=int)
    g.add_argument("--ffn_lora_alpha", type=float)
    g.add_argument("--train_norm",     action="store_true")

    g = p.add_argument_group("Text conditioning")
    g.add_argument("--context_mode",     choices=["null", "learned"])
    g.add_argument("--num_task_tokens",  type=int)
    g.add_argument("--text_dim",         type=int)

    g = p.add_argument_group("Semantic-context conditioning")
    g.add_argument("--vlm_dim",             type=int, help="VLM hidden width (Qwen3-VL-8B: 4096).")
    g.add_argument("--num_tokens",          type=int, help="VLM tokens per temporal position.")
    g.add_argument("--context_dim",         type=int, help="DiT width (Wan2.2-TI2V-5B: 3072).")
    g.add_argument("--inject_blocks_start", type=int)
    g.add_argument("--inject_blocks_end",   type=int)
    g.add_argument("--gate_init",           type=float)

    p.set_defaults(**defaults)

    args = p.parse_args()
    if not args.config:
        p.error("--config is required; use one of the supplied YAML files.")
    args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))

    for required in ("model_path", "vae_path", "vlm_exo_path", "ego_path"):
        if not getattr(args, required, None):
            p.error(
                f"'{required}' is not set. "
                f"Provide it in --config yaml or as a CLI flag --{required}."
            )

    return args


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    setup_ddp()

    if args.seed is not None:
        # Unique-per-rank but deterministic offset so augmentation differs
        # across workers while remaining reproducible.
        rank_seed = args.seed + (dist.get_rank() if dist.is_initialized() else 0)
        set_random_seed(rank_seed)

    if is_main_process():
        logger.info("=" * 65)
        logger.info("ExoRoute training")
        logger.info(f"  model_path        : {args.model_path}")
        logger.info(f"  vlm_exo_path      : {args.vlm_exo_path}")
        logger.info(f"  ego_path          : {args.ego_path}")
        logger.info(f"  output_dir        : {args.output_dir}")
        logger.info(f"  resolution        : {args.height}x{args.width}, T={args.num_frames}")
        logger.info(f"  inject blocks     : {args.inject_blocks_start}-{args.inject_blocks_end}")
        logger.info(f"  batch_size        : {args.batch_size} x {args.gradient_accumulation_steps} grad_acc")
        logger.info(f"  lr                : {args.lr}")
        logger.info(
            f"  lr_scheduler      : {args.lr_scheduler} "
            f"(warmup={args.lr_warmup_steps} opt steps, "
            f"min_ratio={args.lr_min_ratio})")
        logger.info(f"  seed              : {args.seed}")
        logger.info(f"  attn LoRA         : rank={args.lora_rank}, alpha={args.lora_alpha}")
        logger.info(f"  context_mode      : {args.context_mode}")
        logger.info(f"  dtype             : {'bfloat16' if args.bf16 else 'float16'}")
        logger.info(f"  total_iters       : {args.total_iters}")
        logger.info("=" * 65)

    trainer = ExoRouteTrainer(args)
    trainer.train()
    teardown_ddp()


if __name__ == "__main__":
    main()
