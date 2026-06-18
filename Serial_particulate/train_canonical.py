#!/usr/bin/env python3
"""Train Particulate with motion parameters predicted in PCA part frames."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from Serial_particulate.dataset import (
    ParticulateDataset,
    collate_particulate_batch,
)
from particulate.models import PAT_B, PAT_L, PAT_S, PAT_XL


MODEL_BUILDERS = {
    "S": PAT_S,
    "B": PAT_B,
    "L": PAT_L,
    "XL": PAT_XL,
}

DEFAULT_LOSS_WEIGHTS = {
    "point_mask_loss": 1.0,
    "dice_loss": 1.0,
    "motion_hierarchy_loss": 1.0,
    "part_motion_classification_loss": 1.0,
    "part_motion_axis_loss_revolute": 1.0,
    "part_motion_axis_loss_prismatic": 1.0,
    "part_motion_range_loss_revolute": 1.0,
    "part_motion_range_loss_prismatic": 1.0,
    "point_closest_point_on_axis_loss": 1.0,
}

MODEL_BATCH_KEYS = {
    "xyz",
    "part_ids",
    "num_valid_parts",
    "part_structure_matrix",
    "gt_part_motion_class",
    "gt_revolute_plucker",
    "gt_revolute_range",
    "gt_prismatic_axis",
    "gt_prismatic_range",
    "gt_closest_point_on_axis",
    "normals",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def parse_loss_weights(value: str) -> Dict[str, float]:
    weights = dict(DEFAULT_LOSS_WEIGHTS)
    if not value:
        return weights
    for assignment in value.split(","):
        if not assignment.strip():
            continue
        if "=" not in assignment:
            raise argparse.ArgumentTypeError(
                f"Invalid loss assignment '{assignment}'; expected name=value"
            )
        name, raw_weight = assignment.split("=", 1)
        name = name.strip()
        if name not in weights:
            raise argparse.ArgumentTypeError(f"Unknown loss name '{name}'")
        weights[name] = float(raw_weight)
    return weights


def jsonable_arguments(args: argparse.Namespace) -> Dict[str, Any]:
    return {
        key: str(value) if isinstance(value, Path) else value
        for key, value in vars(args).items()
    }


def build_model(config_path: Path) -> tuple[torch.nn.Module, Dict[str, Any]]:
    config = OmegaConf.to_container(
        OmegaConf.load(config_path),
        resolve=True,
    )
    if not isinstance(config, dict):
        raise ValueError(f"Model config {config_path} is not a mapping")
    config = dict(config)
    model_size = str(config.pop("model_size", "B")).upper()
    if model_size not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported model size '{model_size}'")
    return MODEL_BUILDERS[model_size](**config), {
        "model_size": model_size,
        **config,
    }


class PartFieldFeatureExtractor:
    """Frozen PartField wrapper using one sample per forward for stability."""

    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise RuntimeError(
                "Online PartField feature extraction requires CUDA. Use "
                "--feature-source cached for precomputed features, or "
                "--feature-source zeros only for pipeline debugging."
            )
        from partfield_utils import get_partfield_model, obtain_partfield_feats

        self.device = device
        self.obtain_features = obtain_partfield_feats
        self.model = get_partfield_model(device=str(device))
        self.model.requires_grad_(False)
        self.model.eval()

    @torch.inference_mode()
    def __call__(
        self,
        encoder_points: torch.Tensor,
        decoder_points: torch.Tensor,
    ) -> torch.Tensor:
        features = []
        for batch_index in range(len(encoder_points)):
            feature = self.obtain_features(
                self.model,
                encoder_points[batch_index : batch_index + 1],
                decoder_points[batch_index : batch_index + 1],
            )
            features.append(feature.float())
        return torch.cat(features, dim=0)


def create_dataloader(
    dataset: ParticulateDataset,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    seed: int,
    pin_memory: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=num_workers > 0,
        worker_init_fn=seed_worker,
        generator=generator,
        collate_fn=collate_particulate_batch,
        drop_last=False,
    )


def move_batch_to_device(
    batch: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    return {
        key: (
            value.to(device, non_blocking=True)
            if torch.is_tensor(value)
            else value
        )
        for key, value in batch.items()
    }


def obtain_features(
    batch: Mapping[str, Any],
    feature_source: str,
    feature_extractor: Optional[PartFieldFeatureExtractor],
    input_dim: int,
) -> torch.Tensor:
    if feature_source == "partfield":
        if feature_extractor is None:
            raise RuntimeError("PartField feature extractor is not initialized")
        return feature_extractor(batch["encoder_points"], batch["xyz"])
    if feature_source == "cached":
        if "feats" not in batch:
            raise KeyError(
                "The dataset does not contain cached 'partfield_features'"
            )
        features = batch["feats"]
        if features.shape[-1] != input_dim:
            raise ValueError(
                f"Cached feature dimension is {features.shape[-1]}, "
                f"but the model expects {input_dim}"
            )
        return features
    if feature_source == "zeros":
        return torch.zeros(
            (*batch["xyz"].shape[:2], input_dim),
            device=batch["xyz"].device,
            dtype=batch["xyz"].dtype,
        )
    raise ValueError(f"Unknown feature source '{feature_source}'")


def _zero_loss_like_model(model: torch.nn.Module) -> torch.Tensor:
    return next(model.parameters()).sum() * 0


def _apply_pca_sign_convention(frames: torch.Tensor) -> torch.Tensor:
    """Make PCA frame signs deterministic and right-handed.

    ``frames`` stores PCA axes as columns.  The first two axes are flipped so
    their largest-absolute world-coordinate component is positive, then the
    third axis is rebuilt as axis0 x axis1.
    """
    axis0 = frames[..., :, 0]
    axis1 = frames[..., :, 1]

    def orient_axis(axis: torch.Tensor) -> torch.Tensor:
        dominant = axis.abs().argmax(dim=-1, keepdim=True)
        dominant_value = torch.gather(axis, dim=-1, index=dominant)
        sign = torch.where(
            dominant_value < 0,
            -torch.ones_like(dominant_value),
            torch.ones_like(dominant_value),
        )
        return axis * sign

    axis0 = orient_axis(axis0)
    axis1 = orient_axis(axis1)
    axis2 = torch.cross(axis0, axis1, dim=-1)
    axis2 = axis2 / axis2.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    return torch.stack((axis0, axis1, axis2), dim=-1)


def predicted_part_pca_frames(
    xyz: torch.Tensor,
    point_mask_logits: torch.Tensor,
    num_valid_parts: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute weighted PCA frames from predicted part memberships.

    Returns centers with shape ``(B, M, 3)`` and frame matrices with shape
    ``(B, M, 3, 3)``.  Frame columns are local PCA axes in global coordinates.
    """
    with torch.no_grad():
        xyz_float = xyz.float()
        weights = torch.softmax(point_mask_logits.float(), dim=-1)
        batch_size, _, num_parts = weights.shape
        device = xyz.device

        valid_parts = (
            torch.arange(num_parts, device=device).unsqueeze(0)
            < num_valid_parts.unsqueeze(1)
        )
        weights = weights * valid_parts.unsqueeze(1)
        mass = weights.sum(dim=1)
        safe_mass = mass.clamp_min(eps)

        centers = torch.einsum("bnm,bnd->bmd", weights, xyz_float)
        centers = centers / safe_mass.unsqueeze(-1)

        offsets = xyz_float.unsqueeze(2) - centers.unsqueeze(1)
        covariance = torch.einsum(
            "bnm,bnmi,bnmj->bmij",
            weights,
            offsets,
            offsets,
        )
        covariance = covariance / safe_mass[..., None, None]

        identity = torch.eye(3, device=device, dtype=torch.float32)
        identity = identity.expand(batch_size, num_parts, 3, 3)
        valid_mass = (mass > eps) & valid_parts
        covariance = torch.where(
            valid_mass[..., None, None],
            covariance,
            identity,
        )

        _, eigvecs = torch.linalg.eigh(covariance)
        frames = eigvecs.index_select(
            dim=-1,
            index=torch.tensor([2, 1, 0], device=device),
        )
        frames = _apply_pca_sign_convention(frames)
        frames = torch.where(valid_mass[..., None, None], frames, identity)
        centers = torch.where(
            valid_mass[..., None],
            centers,
            torch.zeros_like(centers),
        )

    return centers.to(dtype=xyz.dtype), frames.to(dtype=xyz.dtype)


def transform_vectors_from_local_frame(
    vectors: torch.Tensor,
    frames: torch.Tensor,
) -> torch.Tensor:
    return torch.einsum("bmij,bmj->bmi", frames.to(vectors.dtype), vectors)


def gather_part_frames(
    frames: torch.Tensor,
    part_ids: torch.Tensor,
) -> torch.Tensor:
    indices = part_ids[..., None, None].expand(-1, -1, 3, 3)
    return torch.gather(frames, dim=1, index=indices)


def gather_part_centers(
    centers: torch.Tensor,
    part_ids: torch.Tensor,
) -> torch.Tensor:
    indices = part_ids[..., None].expand(-1, -1, 3)
    return torch.gather(centers, dim=1, index=indices)


def transform_points_from_local_frame(
    points: torch.Tensor,
    frames: torch.Tensor,
    centers: torch.Tensor,
    part_ids: torch.Tensor,
) -> torch.Tensor:
    point_frames = gather_part_frames(frames, part_ids).to(points.dtype)
    point_centers = gather_part_centers(centers, part_ids).to(points.dtype)
    return torch.einsum("bnij,bnj->bni", point_frames, points) + point_centers


def transform_plucker_from_local_frame(
    plucker: torch.Tensor,
    frames: torch.Tensor,
    centers: torch.Tensor,
) -> torch.Tensor:
    direction = transform_vectors_from_local_frame(plucker[..., :3], frames)
    moment = transform_vectors_from_local_frame(plucker[..., 3:], frames)
    moment = moment + torch.cross(
        direction,
        centers.to(direction.dtype),
        dim=-1,
    )
    return torch.cat((direction, moment), dim=-1)


def transform_motion_predictions_from_local_frames(
    model: torch.nn.Module,
    point_mask: torch.Tensor,
    xyz: torch.Tensor,
    num_valid_parts: torch.Tensor,
    part_ids: torch.Tensor,
    revolute_plucker: Optional[torch.Tensor],
    prismatic_axis: Optional[torch.Tensor],
    closest_point_on_axis: Optional[torch.Tensor],
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    centers, frames = predicted_part_pca_frames(
        xyz,
        point_mask,
        num_valid_parts,
    )

    if prismatic_axis is not None:
        prismatic_axis = transform_vectors_from_local_frame(
            prismatic_axis,
            frames,
        )

    motion_representation = getattr(model, "motion_representation", None)
    if revolute_plucker is not None:
        if motion_representation == "per_part_plucker":
            revolute_plucker = transform_plucker_from_local_frame(
                revolute_plucker,
                frames,
                centers,
            )
        elif motion_representation == "per_point_closest":
            revolute_plucker = transform_vectors_from_local_frame(
                revolute_plucker,
                frames,
            )
        else:
            raise ValueError(
                f"Unsupported motion representation '{motion_representation}'"
            )

    if closest_point_on_axis is not None:
        closest_point_on_axis = transform_points_from_local_frame(
            closest_point_on_axis,
            frames,
            centers,
            part_ids,
        )

    return revolute_plucker, prismatic_axis, closest_point_on_axis


def model_forward(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    features: torch.Tensor,
    run_matching: bool,
) -> Dict[str, torch.Tensor]:
    forward_motion_class = batch.get("gt_part_motion_class") is not None
    motion_representation = getattr(model, "motion_representation", None)
    has_part_motion_targets = any(
        batch.get(key) is not None
        for key in (
            "gt_revolute_plucker",
            "gt_revolute_range",
            "gt_prismatic_axis",
            "gt_prismatic_range",
        )
    )
    forward_motion_params = (
        has_part_motion_targets and motion_representation == "per_part_plucker"
    ) or (
        has_part_motion_targets
        and batch.get("gt_closest_point_on_axis") is not None
        and motion_representation == "per_point_closest"
    )

    (
        point_mask,
        part_adjacency_matrix,
        part_motion_logits,
        revolute_plucker,
        revolute_range,
        prismatic_axis,
        prismatic_range,
        closest_point_on_axis,
        _,
        _,
    ) = model.forward_results(
        batch["xyz"],
        features,
        None,
        None,
        batch.get("normals"),
        None,
        forward_motion_class,
        forward_motion_params,
        gt_part_ids=batch["part_ids"],
        overwrite_part_ids=batch["part_ids"],
        num_valid_parts=batch["num_valid_parts"],
        run_matching=run_matching,
    )

    if forward_motion_params:
        revolute_plucker, prismatic_axis, closest_point_on_axis = (
            transform_motion_predictions_from_local_frames(
                model,
                point_mask,
                batch["xyz"],
                batch["num_valid_parts"],
                batch["part_ids"],
                revolute_plucker,
                prismatic_axis,
                closest_point_on_axis,
            )
        )

    point_mask_loss = model.compute_point_mask_loss(
        point_mask,
        batch["part_ids"],
    )
    dice_loss = model.compute_dice_loss(
        point_mask,
        batch["part_ids"],
        batch["num_valid_parts"],
    )
    motion_hierarchy_loss = model.compute_motion_hierarchy_loss(
        part_adjacency_matrix,
        batch["part_structure_matrix"],
        batch["num_valid_parts"],
    )

    part_motion_classification_loss = _zero_loss_like_model(model)
    if (
        forward_motion_class
        and part_motion_logits is not None
        and batch.get("gt_part_motion_class") is not None
    ):
        part_motion_classification_loss = (
            model.compute_part_motion_classification_loss(
                part_motion_logits,
                batch["gt_part_motion_class"],
                batch["num_valid_parts"],
            )
        )

    part_motion_axis_loss_revolute = _zero_loss_like_model(model)
    part_motion_axis_loss_prismatic = _zero_loss_like_model(model)
    if forward_motion_params and (
        revolute_plucker is not None
        and prismatic_axis is not None
        and batch.get("gt_revolute_plucker") is not None
        and batch.get("gt_prismatic_axis") is not None
    ):
        (
            part_motion_axis_loss_revolute,
            part_motion_axis_loss_prismatic,
        ) = model.compute_motion_axis_losses(
            revolute_plucker,
            prismatic_axis,
            batch["gt_revolute_plucker"],
            batch["gt_prismatic_axis"],
            batch["num_valid_parts"],
        )

    part_motion_range_loss_revolute = _zero_loss_like_model(model)
    part_motion_range_loss_prismatic = _zero_loss_like_model(model)
    if forward_motion_params and (
        revolute_range is not None
        and prismatic_range is not None
        and batch.get("gt_revolute_range") is not None
        and batch.get("gt_prismatic_range") is not None
    ):
        (
            part_motion_range_loss_revolute,
            part_motion_range_loss_prismatic,
        ) = model.compute_motion_range_losses(
            revolute_range,
            prismatic_range,
            batch["gt_revolute_range"],
            batch["gt_prismatic_range"],
            batch["num_valid_parts"],
        )

    point_closest_point_on_axis_loss = _zero_loss_like_model(model)
    if forward_motion_params and (
        closest_point_on_axis is not None
        and batch.get("gt_closest_point_on_axis") is not None
    ):
        per_point_motion_type = torch.gather(
            batch["gt_part_motion_class"],
            dim=1,
            index=batch["part_ids"],
        )
        revolute_points_flag = (
            per_point_motion_type.eq(1) | per_point_motion_type.eq(3)
        )
        if revolute_points_flag.any():
            point_closest_point_on_axis_loss = torch.nn.functional.l1_loss(
                closest_point_on_axis[revolute_points_flag],
                batch["gt_closest_point_on_axis"][revolute_points_flag],
            )

    return {
        "point_mask_loss": point_mask_loss,
        "dice_loss": dice_loss,
        "motion_hierarchy_loss": motion_hierarchy_loss,
        "part_motion_classification_loss": part_motion_classification_loss,
        "part_motion_axis_loss_revolute": part_motion_axis_loss_revolute,
        "part_motion_axis_loss_prismatic": part_motion_axis_loss_prismatic,
        "part_motion_range_loss_revolute": part_motion_range_loss_revolute,
        "part_motion_range_loss_prismatic": part_motion_range_loss_prismatic,
        "point_closest_point_on_axis_loss": point_closest_point_on_axis_loss,
    }


def weighted_total_loss(
    losses: Mapping[str, torch.Tensor],
    weights: Mapping[str, float],
) -> torch.Tensor:
    total: Optional[torch.Tensor] = None
    for name, loss in losses.items():
        weighted = loss * weights.get(name, 1.0)
        total = weighted if total is None else total + weighted
    if total is None:
        raise RuntimeError("The model returned no losses")
    return total


def autocast_context(
    device: torch.device,
    precision: str,
):
    if precision == "fp32":
        return nullcontext()
    if device.type != "cuda":
        raise RuntimeError(f"{precision} precision requires CUDA")
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def aggregate_metrics(
    totals: Dict[str, float],
    losses: Mapping[str, torch.Tensor],
    total_loss: torch.Tensor,
    batch_size: int,
) -> None:
    totals["total_loss"] = totals.get("total_loss", 0.0) + (
        float(total_loss.detach()) * batch_size
    )
    for name, loss in losses.items():
        totals[name] = totals.get(name, 0.0) + (
            float(loss.detach()) * batch_size
        )
    totals["samples"] = totals.get("samples", 0.0) + batch_size


def mean_metrics(totals: Mapping[str, float]) -> Dict[str, float]:
    sample_count = max(totals.get("samples", 0.0), 1.0)
    return {
        name: value / sample_count
        for name, value in totals.items()
        if name != "samples"
    }


def train_one_epoch(
    model: torch.nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    feature_source: str,
    feature_extractor: Optional[PartFieldFeatureExtractor],
    input_dim: int,
    loss_weights: Mapping[str, float],
    device: torch.device,
    precision: str,
    accumulation_steps: int,
    gradient_clip: float,
    run_matching: bool,
    log_every: int,
    global_step: int,
) -> tuple[Dict[str, float], int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals: Dict[str, float] = {}
    started = time.time()

    for batch_index, batch in enumerate(loader):
        batch = move_batch_to_device(batch, device)
        features = obtain_features(
            batch,
            feature_source,
            feature_extractor,
            input_dim,
        )
        with autocast_context(device, precision):
            losses = model_forward(
                model,
                batch,
                features,
                run_matching,
            )
            total_loss = weighted_total_loss(losses, loss_weights)
            backward_loss = total_loss / accumulation_steps

        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"Non-finite loss for samples {batch['sample_path']}: "
                f"{float(total_loss.detach())}"
            )

        scaler.scale(backward_loss).backward()
        should_step = (
            (batch_index + 1) % accumulation_steps == 0
            or batch_index + 1 == len(loader)
        )
        if should_step:
            if gradient_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    gradient_clip,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1

        batch_size = int(batch["xyz"].shape[0])
        aggregate_metrics(totals, losses, total_loss, batch_size)
        if log_every > 0 and (batch_index + 1) % log_every == 0:
            elapsed = time.time() - started
            print(
                f"  batch {batch_index + 1:04d}/{len(loader):04d} "
                f"loss={float(total_loss.detach()):.5f} "
                f"lr={optimizer.param_groups[0]['lr']:.3e} "
                f"time={elapsed:.1f}s",
                flush=True,
            )
            started = time.time()
    return mean_metrics(totals), global_step


@torch.inference_mode()
def validate(
    model: torch.nn.Module,
    loader: DataLoader,
    feature_source: str,
    feature_extractor: Optional[PartFieldFeatureExtractor],
    input_dim: int,
    loss_weights: Mapping[str, float],
    device: torch.device,
    precision: str,
    run_matching: bool,
) -> Dict[str, float]:
    model.eval()
    totals: Dict[str, float] = {}
    for batch in loader:
        batch = move_batch_to_device(batch, device)
        features = obtain_features(
            batch,
            feature_source,
            feature_extractor,
            input_dim,
        )
        with autocast_context(device, precision):
            losses = model_forward(
                model,
                batch,
                features,
                run_matching,
            )
            total_loss = weighted_total_loss(losses, loss_weights)
        if not torch.isfinite(total_loss):
            raise FloatingPointError(
                f"Non-finite validation loss for samples "
                f"{batch['sample_path']}: {float(total_loss)}"
            )
        aggregate_metrics(
            totals,
            losses,
            total_loss,
            int(batch["xyz"].shape[0]),
        )
    return mean_metrics(totals)


def format_metrics(metrics: Mapping[str, float]) -> str:
    ordered = ["total_loss", *DEFAULT_LOSS_WEIGHTS]
    return " ".join(
        f"{name}={metrics[name]:.5f}"
        for name in ordered
        if name in metrics
    )


def make_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
) -> torch.optim.lr_scheduler.LambdaLR:
    def learning_rate_multiplier(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = (step - warmup_steps) / max(
            total_steps - warmup_steps,
            1,
        )
        progress = min(max(progress, 0.0), 1.0)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        learning_rate_multiplier,
    )


def load_initial_weights(
    model: torch.nn.Module,
    path: Path,
    strict: bool,
) -> None:
    checkpoint = torch.load(path, map_location="cpu")
    if isinstance(checkpoint, dict) and "model" in checkpoint:
        state_dict = checkpoint["model"]
    else:
        state_dict = checkpoint
    incompatible = model.load_state_dict(state_dict, strict=strict)
    if not strict:
        print(
            f"Loaded initial weights with missing={len(incompatible.missing_keys)} "
            f"unexpected={len(incompatible.unexpected_keys)}"
        )


def save_checkpoint(
    output_dir: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    best_val_loss: float,
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
    is_best: bool,
) -> None:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "epoch": epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "arguments": jsonable_arguments(args),
        "model_config": dict(model_config),
    }
    torch.save(checkpoint, checkpoint_dir / "latest.pt")
    torch.save(model.state_dict(), output_dir / "latest_model.pt")
    if is_best:
        torch.save(checkpoint, checkpoint_dir / "best.pt")
        torch.save(model.state_dict(), output_dir / "best_model.pt")


def append_history(
    output_dir: Path,
    record: Mapping[str, Any],
) -> None:
    with (output_dir / "history.jsonl").open("a", encoding="utf-8") as output:
        output.write(json.dumps(record, sort_keys=True) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--train-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data/Serial3/train",
    )
    parser.add_argument(
        "--val-dir",
        type=Path,
        default=REPOSITORY_ROOT / "data/Serial3/val",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=REPOSITORY_ROOT / "configs/particulate-B.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "training_outputs/Serial3_canonical",
    )
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--encoder-points", type=int, default=10_000)
    parser.add_argument("--decoder-points", type=int, default=2_048)
    parser.add_argument("--min-decoder-points-per-part", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16", "bf16"),
        default="bf16",
    )
    parser.add_argument(
        "--feature-source",
        choices=("partfield", "cached", "zeros"),
        default="partfield",
    )
    parser.add_argument(
        "--feature-key",
        default="partfield_features",
        help="NPZ key used with --feature-source cached",
    )
    parser.add_argument(
        "--loss-weights",
        type=parse_loss_weights,
        default=dict(DEFAULT_LOSS_WEIGHTS),
        metavar="NAME=VALUE,...",
    )
    parser.add_argument(
        "--run-matching",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Hungarian-match predicted part slots to each sample's labels",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--validate-every", type=int, default=1)
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--init-checkpoint", type=Path)
    parser.add_argument("--non-strict-init", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--no-sample-validation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.epochs < 1:
        raise ValueError("--epochs must be positive")
    if args.batch_size < 1:
        raise ValueError("--batch-size must be positive")
    if args.accumulation_steps < 1:
        raise ValueError("--accumulation-steps must be positive")
    if args.validate_every < 1:
        raise ValueError("--validate-every must be positive")
    if args.save_every < 1:
        raise ValueError("--save-every must be positive")
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("--warmup-ratio must be in [0, 1)")
    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")

    args.train_dir = args.train_dir.expanduser().resolve()
    args.val_dir = args.val_dir.expanduser().resolve()
    args.model_config = args.model_config.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    if args.feature_source == "zeros":
        print("Warning: zero features are intended only for pipeline debugging.")

    model, model_config = build_model(args.model_config)
    max_parts = int(model_config["max_parts"])
    input_dim = int(model_config["input_dim"])

    train_dataset = ParticulateDataset(
        args.train_dir,
        encoder_points=args.encoder_points,
        decoder_points=args.decoder_points,
        max_parts=max_parts,
        min_decoder_points_per_part=args.min_decoder_points_per_part,
        training=True,
        seed=args.seed,
        validate_samples=not args.no_sample_validation,
        feature_key=args.feature_key,
    )
    val_dataset = ParticulateDataset(
        args.val_dir,
        encoder_points=args.encoder_points,
        decoder_points=args.decoder_points,
        max_parts=max_parts,
        min_decoder_points_per_part=args.min_decoder_points_per_part,
        training=False,
        seed=args.seed,
        validate_samples=not args.no_sample_validation,
        feature_key=args.feature_key,
    )
    train_loader = create_dataloader(
        train_dataset,
        args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        seed=args.seed,
        pin_memory=device.type == "cuda",
    )
    val_loader = create_dataloader(
        val_dataset,
        args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        seed=args.seed + 1,
        pin_memory=device.type == "cuda",
    )

    model.to(device)
    feature_extractor = (
        PartFieldFeatureExtractor(device)
        if args.feature_source == "partfield"
        else None
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    updates_per_epoch = math.ceil(
        len(train_loader) / args.accumulation_steps
    )
    total_steps = max(updates_per_epoch * args.epochs, 1)
    scheduler = make_scheduler(
        optimizer,
        total_steps,
        int(total_steps * args.warmup_ratio),
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=device.type == "cuda" and args.precision == "fp16"
    )

    start_epoch = 0
    global_step = 0
    best_val_loss = float("inf")
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_val_loss = float(checkpoint.get("best_val_loss", float("inf")))
        print(f"Resumed from epoch {start_epoch}")
    elif args.init_checkpoint:
        load_initial_weights(
            model,
            args.init_checkpoint,
            strict=not args.non_strict_init,
        )

    run_metadata = {
        "arguments": jsonable_arguments(args),
        "model_config": model_config,
        "loss_weights": args.loss_weights,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
    }
    with (args.output_dir / "run_config.json").open(
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(run_metadata, output, indent=2, sort_keys=True)

    print(
        f"Training {model_config['model_size']} model on {len(train_dataset)} "
        f"samples; validating on {len(val_dataset)} samples."
    )
    print(
        f"encoder_points={args.encoder_points} "
        f"decoder_points={args.decoder_points} "
        f"batch_size={args.batch_size} feature_source={args.feature_source}"
    )

    for epoch in range(start_epoch, args.epochs):
        epoch_started = time.time()
        train_metrics, global_step = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            feature_source=args.feature_source,
            feature_extractor=feature_extractor,
            input_dim=input_dim,
            loss_weights=args.loss_weights,
            device=device,
            precision=args.precision,
            accumulation_steps=args.accumulation_steps,
            gradient_clip=args.gradient_clip,
            run_matching=args.run_matching,
            log_every=args.log_every,
            global_step=global_step,
        )

        val_metrics: Optional[Dict[str, float]] = None
        if (epoch + 1) % args.validate_every == 0:
            val_metrics = validate(
                model=model,
                loader=val_loader,
                feature_source=args.feature_source,
                feature_extractor=feature_extractor,
                input_dim=input_dim,
                loss_weights=args.loss_weights,
                device=device,
                precision=args.precision,
                run_matching=args.run_matching,
            )

        monitored_loss = (
            val_metrics["total_loss"]
            if val_metrics is not None
            else train_metrics["total_loss"]
        )
        is_best = monitored_loss < best_val_loss
        if is_best:
            best_val_loss = monitored_loss

        if (epoch + 1) % args.save_every == 0 or is_best:
            save_checkpoint(
                args.output_dir,
                model,
                optimizer,
                scheduler,
                scaler,
                epoch,
                global_step,
                best_val_loss,
                args,
                model_config,
                is_best,
            )

        record = {
            "epoch": epoch,
            "global_step": global_step,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.time() - epoch_started,
            "train": train_metrics,
            "val": val_metrics,
            "best_val_loss": best_val_loss,
        }
        append_history(args.output_dir, record)
        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"  train {format_metrics(train_metrics)}")
        if val_metrics is not None:
            print(f"  val   {format_metrics(val_metrics)}")
        print(
            f"  elapsed={record['elapsed_seconds']:.1f}s "
            f"best={best_val_loss:.5f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
