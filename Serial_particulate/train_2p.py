#!/usr/bin/env python3
"""Train Particulate on generated serial-kinematics point-cloud samples."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Union

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader, Dataset

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:  # tensorboard is optional; training still runs without it.
    SummaryWriter = None

from Serial_particulate.dataset import (
    ParticulateDataset_2p,
    collate_particulate_batch,
)
from particulate.models_2p import PAT_B, PAT_L, PAT_S, PAT_XL


MODEL_BUILDERS = {
    "S": PAT_S,
    "B": PAT_B,
    "L": PAT_L,
    "XL": PAT_XL,
}

DEFAULT_LOSS_WEIGHTS = {
    "point_mask_loss": 0.5,
    "dice_loss": 1.0,
    "motion_hierarchy_loss": 0.5,
    "part_motion_classification_loss": 0.5,
    "part_motion_axis_loss_revolute": 2.0,
    "part_motion_axis_loss_prismatic": 2.0,
    "part_motion_range_loss_revolute": 1.0,
    "part_motion_range_loss_prismatic": 1.0,
    "point_closest_point_on_axis_loss": 2.0,
}

# Groups of component losses tracked as independent "best" checkpoints. Each
# group value is the plain (unweighted) sum of its component losses; "total" is
# the existing weighted total_loss. Group names double as the ``best_model_*.pt``
# filename suffix (``total`` keeps the legacy ``best_model.pt`` name).
LOSS_GROUPS = {
    "segmentation": ["dice_loss", "point_mask_loss"],
    "hierarchy": ["motion_hierarchy_loss", "part_motion_classification_loss"],
    "motion": [
        "part_motion_axis_loss_revolute",
        "part_motion_axis_loss_prismatic",
        "part_motion_range_loss_revolute",
        "part_motion_range_loss_prismatic",
        "point_closest_point_on_axis_loss",
    ],
}

MONITORED_LOSS_NAMES = ["total", *LOSS_GROUPS]


def compute_monitored_losses(metrics: Mapping[str, float]) -> Dict[str, float]:
    """Reduce a metrics dict to the four monitored losses used for checkpointing."""
    monitored = {"total": float(metrics["total_loss"])}
    for group, names in LOSS_GROUPS.items():
        monitored[group] = float(sum(metrics.get(name, 0.0) for name in names))
    return monitored


MODEL_BATCH_KEYS = {
    "xyz",
    "xyz2",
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
    "normals2",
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
    dataset: Dataset,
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


def resolve_sample_dirs(pattern: str) -> List[Path]:
    """Expand a glob pattern into sorted, existing sample directories.

    Accepts either a plain directory (``data/dataset1/train/samples``) or a glob
    that fans out over several dataset roots
    (``data/dataset*_4k_points_partfield/train/samples``). A plain path with no
    glob magic is used verbatim when it exists.
    """
    expanded = os.path.expanduser(pattern)
    matches = sorted(Path(match).resolve() for match in glob.glob(expanded))
    if not matches:
        candidate = Path(expanded).resolve()
        if candidate.exists():
            matches = [candidate]
    directories = [match for match in matches if match.is_dir()]
    if not directories:
        raise FileNotFoundError(
            f"No directories matched --*-dir pattern '{pattern}'"
        )
    return directories


def build_dataset(
    pattern: str,
    training: bool,
    **dataset_kwargs: Any,
) -> tuple[Union[ParticulateDataset_2p, ConcatDataset], List[Path]]:
    """Build a dataset from one or many sample directories matching ``pattern``.

    Each matched directory becomes its own ``ParticulateDataset_2p``; multiple
    matches are concatenated so a single run can train across several dataset
    roots. Returns the dataset and the list of resolved directories.
    """
    directories = resolve_sample_dirs(pattern)
    datasets = [
        ParticulateDataset_2p(directory, training=training, **dataset_kwargs)
        for directory in directories
    ]
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return dataset, directories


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
    suffix: str = "",
) -> torch.Tensor:
    """Obtain point features for one pose.

    ``suffix`` selects the pose: "" for pose 1 (``xyz``/``encoder_points``/
    ``feats``) and "2" for pose 2 (``xyz2``/``encoder_points2``/``feats2``).
    """
    xyz_key = f"xyz{suffix}"
    encoder_key = f"encoder_points{suffix}"
    feats_key = f"feats{suffix}"
    if feature_source == "partfield":
        if feature_extractor is None:
            raise RuntimeError("PartField feature extractor is not initialized")
        return feature_extractor(batch[encoder_key], batch[xyz_key])
    if feature_source == "cached":
        if feats_key not in batch:
            raise KeyError(
                f"The dataset does not contain cached '{feats_key}' features"
            )
        features = batch[feats_key]
        if features.shape[-1] != input_dim:
            raise ValueError(
                f"Cached feature dimension is {features.shape[-1]}, "
                f"but the model expects {input_dim}"
            )
        return features
    if feature_source == "zeros":
        return torch.zeros(
            (*batch[xyz_key].shape[:2], input_dim),
            device=batch[xyz_key].device,
            dtype=batch[xyz_key].dtype,
        )
    raise ValueError(f"Unknown feature source '{feature_source}'")


def model_forward(
    model: torch.nn.Module,
    batch: Mapping[str, Any],
    features: torch.Tensor,
    features2: torch.Tensor,
    run_matching: bool,
) -> Dict[str, torch.Tensor]:
    kwargs = {
        key: batch[key]
        for key in MODEL_BATCH_KEYS
    }
    losses, _ = model(
        feats=features,
        feats2=features2,
        run_matching=run_matching,
        **kwargs,
    )
    return losses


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
    writer: Optional[Any] = None,
) -> tuple[Dict[str, float], int]:
    model.train()
    optimizer.zero_grad(set_to_none=True)
    totals: Dict[str, float] = {}
    started = time.time()
    # import time as _time
    # def _sync():
    #     if torch.cuda.is_available():
    #         torch.cuda.synchronize()
    for batch_index, batch in enumerate(loader):
        # _sync(); _t0 = _time.perf_counter()

        batch = move_batch_to_device(batch, device)
        # _sync(); _t1 = _time.perf_counter()
        features = obtain_features(
            batch,
            feature_source,
            feature_extractor,
            input_dim,
        )
        features2 = obtain_features(
            batch,
            feature_source,
            feature_extractor,
            input_dim,
            suffix="2",
        )
        # _sync(); _t2 = _time.perf_counter()

        with autocast_context(device, precision):
            losses = model_forward(
                model,
                batch,
                features,
                features2,
                run_matching,
            )
            total_loss = weighted_total_loss(losses, loss_weights)
            backward_loss = total_loss / accumulation_steps
        # _sync(); _t3 = _time.perf_counter()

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
            grad_norm: Optional[torch.Tensor] = None
            if gradient_clip > 0:
                scaler.unscale_(optimizer)
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(),
                    gradient_clip,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1
            if writer is not None:
                writer.add_scalar(
                    "batch/train_total_loss",
                    float(total_loss.detach()),
                    global_step,
                )
                writer.add_scalar(
                    "batch/learning_rate",
                    optimizer.param_groups[0]["lr"],
                    global_step,
                )
                if grad_norm is not None:
                    writer.add_scalar(
                        "batch/grad_norm",
                        float(grad_norm),
                        global_step,
                    )
        # _sync(); _t4 = _time.perf_counter()

        # # --- per-example timing for THIS batch ---
        # bs = int(batch["xyz"].shape[0])
        # print(
        #     f"  step {batch_index + 1:04d} bs={bs} | per-example ms: "
        #     f"data={1000*(_t1-_t0)/bs:.1f} "
        #     f"partfield={1000*(_t2-_t1)/bs:.1f} "
        #     f"pat_fwd={1000*(_t3-_t2)/bs:.1f} "
        #     f"bwd_step={1000*(_t4-_t3)/bs:.1f} "
        #     f"total={1000*(_t4-_t0)/bs:.1f}",
        #     flush=True,
        # )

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
        features2 = obtain_features(
            batch,
            feature_source,
            feature_extractor,
            input_dim,
            suffix="2",
        )
        with autocast_context(device, precision):
            losses = model_forward(
                model,
                batch,
                features,
                features2,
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


def log_metrics_to_tensorboard(
    writer: Optional[Any],
    metrics: Mapping[str, float],
    split: str,
    step: int,
) -> None:
    """Log each metric as ``<name>/<split>`` so train/val overlay on one chart."""
    if writer is None:
        return
    for name, value in metrics.items():
        writer.add_scalar(f"{name}/{split}", float(value), step)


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
    epoch: int,
    global_step: int,
    best_val_loss: float,
    args: argparse.Namespace,
    model_config: Mapping[str, Any],
    improved: Iterable[str],
) -> None:
    """Save the latest weights plus a ``best_model_*.pt`` for each improved loss.

    Only ``model.state_dict()`` is written to keep checkpoints small; the full
    training-state dict below is kept (commented out) for when space allows and
    resuming is needed. ``total`` keeps the legacy ``best_model.pt`` name.
    """
    # checkpoint_dir = output_dir / "checkpoints"
    # checkpoint_dir.mkdir(parents=True, exist_ok=True)
    # checkpoint = {
    #     "model": model.state_dict(),
    #     "optimizer": optimizer.state_dict(),
    #     "scheduler": scheduler.state_dict(),
    #     "scaler": scaler.state_dict(),
    #     "epoch": epoch,
    #     "global_step": global_step,
    #     "best_val_loss": best_val_loss,
    #     "arguments": jsonable_arguments(args),
    #     "model_config": dict(model_config),
    # }
    # torch.save(checkpoint, checkpoint_dir / "latest.pt")
    state_dict = model.state_dict()
    torch.save(state_dict, output_dir / "latest_model.pt")
    for name in improved:
        # torch.save(checkpoint, checkpoint_dir / f"best_{name}.pt")
        filename = "best_model.pt" if name == "total" else f"best_model_{name}.pt"
        torch.save(state_dict, output_dir / filename)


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
        default=str(REPOSITORY_ROOT / "dataset/train/samples"),
        help=(
            "Training sample directory, or a glob matching several dataset "
            "roots, e.g. 'data/dataset*_4k_points_partfield/train/samples'. "
            "Quote globs so the shell passes the pattern through."
        ),
    )
    parser.add_argument(
        "--val-dir",
        default=str(REPOSITORY_ROOT / "dataset/val/samples"),
        help="Validation sample directory or glob (see --train-dir).",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=REPOSITORY_ROOT / "configs/particulate-B.yaml",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPOSITORY_ROOT / "training_outputs/2poses_all",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--num-workers", type=int, default=4)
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
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Log training/validation metrics to TensorBoard.",
    )
    parser.add_argument(
        "--log-dir",
        type=Path,
        default=None,
        help="TensorBoard log directory (default: <output-dir>/tensorboard).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:1")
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

    dataset_kwargs = dict(
        encoder_points=args.encoder_points,
        decoder_points=args.decoder_points,
        max_parts=max_parts,
        min_decoder_points_per_part=args.min_decoder_points_per_part,
        seed=args.seed,
        validate_samples=not args.no_sample_validation,
        feature_key=args.feature_key,
    )
    train_dataset, train_dirs = build_dataset(
        args.train_dir,
        training=True,
        **dataset_kwargs,
    )
    val_dataset, val_dirs = build_dataset(
        args.val_dir,
        training=False,
        **dataset_kwargs,
    )
    print(
        f"Train samples from {len(train_dirs)} directory(ies): "
        + ", ".join(str(directory) for directory in train_dirs)
    )
    print(
        f"Val samples from {len(val_dirs)} directory(ies): "
        + ", ".join(str(directory) for directory in val_dirs)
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
    best_losses = {name: float("inf") for name in MONITORED_LOSS_NAMES}
    if args.resume:
        checkpoint = torch.load(args.resume, map_location="cpu")
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        if checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint.get("global_step", 0))
        best_losses["total"] = float(checkpoint.get("best_val_loss", float("inf")))
        print(f"Resumed from epoch {start_epoch}")
    elif args.init_checkpoint:
        load_initial_weights(
            model,
            args.init_checkpoint,
            strict=not args.non_strict_init,
        )

    num_parameters = sum(p.numel() for p in model.parameters())
    num_trainable_parameters = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    run_metadata = {
        "arguments": jsonable_arguments(args),
        "model_config": model_config,
        "loss_weights": args.loss_weights,
        "train_samples": len(train_dataset),
        "val_samples": len(val_dataset),
        "train_dirs": [str(directory) for directory in train_dirs],
        "val_dirs": [str(directory) for directory in val_dirs],
        "num_parameters": num_parameters,
        "num_trainable_parameters": num_trainable_parameters,
    }
    with (args.output_dir / "run_config.json").open(
        "w",
        encoding="utf-8",
    ) as output:
        json.dump(run_metadata, output, indent=2, sort_keys=True)

    writer = None
    if args.tensorboard:
        if SummaryWriter is None:
            print(
                "Warning: tensorboard is not installed; skipping TensorBoard "
                "logging. Install it with 'pip install tensorboard'."
            )
        else:
            log_dir = (
                args.log_dir.expanduser().resolve()
                if args.log_dir is not None
                else args.output_dir / "tensorboard"
            )
            writer = SummaryWriter(log_dir=str(log_dir))
            writer.add_text(
                "run_config",
                "```json\n"
                + json.dumps(run_metadata, indent=2, sort_keys=True)
                + "\n```",
                0,
            )
            writer.add_scalar("model/num_parameters", num_parameters, 0)
            writer.add_scalar(
                "model/num_trainable_parameters", num_trainable_parameters, 0
            )
            print(f"TensorBoard logging to {log_dir}")
            print(f"  tensorboard --logdir '{log_dir}'")
    print(
        f"Model parameters: {num_parameters:,} total, "
        f"{num_trainable_parameters:,} trainable"
    )

    print(
        f"Training {model_config['model_size']} model on {len(train_dataset)} "
        f"samples; validating on {len(val_dataset)} samples."
    )
    print(
        f"encoder_points={args.encoder_points} "
        f"decoder_points={args.decoder_points} "
        f"batch_size={args.batch_size} feature_source={args.feature_source}"
    )

    total_train_seconds = 0.0
    total_val_seconds = 0.0
    trained_epochs = 0
    validated_epochs = 0
    for epoch in range(start_epoch, args.epochs):
        epoch_started = time.time()
        train_started = time.time()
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
            writer=writer,
        )
        train_seconds = time.time() - train_started
        total_train_seconds += train_seconds
        trained_epochs += 1

        val_metrics: Optional[Dict[str, float]] = None
        val_seconds: Optional[float] = None
        if (epoch + 1) % args.validate_every == 0:
            val_started = time.time()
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
            val_seconds = time.time() - val_started
            total_val_seconds += val_seconds
            validated_epochs += 1

        monitored = compute_monitored_losses(
            val_metrics if val_metrics is not None else train_metrics
        )
        improved = [
            name for name, value in monitored.items() if value < best_losses[name]
        ]
        for name in improved:
            best_losses[name] = monitored[name]

        if (epoch + 1) % args.save_every == 0 or improved:
            save_checkpoint(
                args.output_dir,
                model,
                optimizer,
                scheduler,
                epoch,
                global_step,
                best_losses["total"],
                args,
                model_config,
                improved,
            )

        avg_train_seconds = total_train_seconds / max(trained_epochs, 1)
        avg_val_seconds = total_val_seconds / max(validated_epochs, 1)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "elapsed_seconds": time.time() - epoch_started,
            "train_seconds": train_seconds,
            "val_seconds": val_seconds,
            "avg_train_seconds": avg_train_seconds,
            "avg_val_seconds": avg_val_seconds,
            "train": train_metrics,
            "val": val_metrics,
            "monitored": monitored,
            "best_losses": dict(best_losses),
            "best_val_loss": best_losses["total"],
        }
        append_history(args.output_dir, record)

        if writer is not None:
            log_metrics_to_tensorboard(writer, train_metrics, "train", epoch)
            if val_metrics is not None:
                log_metrics_to_tensorboard(writer, val_metrics, "val", epoch)
            writer.add_scalar("epoch/learning_rate", record["learning_rate"], epoch)
            writer.add_scalar("epoch/elapsed_seconds", record["elapsed_seconds"], epoch)
            for name, value in monitored.items():
                writer.add_scalar(f"epoch/monitored_{name}_loss", value, epoch)
            for name, value in best_losses.items():
                writer.add_scalar(f"epoch/best_{name}_loss", value, epoch)
            writer.add_scalar("time/train_seconds", train_seconds, epoch)
            writer.add_scalar("time/avg_train_seconds", avg_train_seconds, epoch)
            if val_seconds is not None:
                writer.add_scalar("time/val_seconds", val_seconds, epoch)
                writer.add_scalar("time/avg_val_seconds", avg_val_seconds, epoch)
            writer.flush()

        print(f"Epoch {epoch + 1}/{args.epochs}")
        print(f"  train {format_metrics(train_metrics)}")
        if val_metrics is not None:
            print(f"  val   {format_metrics(val_metrics)}")
        print(
            f"  elapsed={record['elapsed_seconds']:.1f}s "
            f"best_total={best_losses['total']:.5f}"
            + (f" improved={improved}" if improved else ""),
            flush=True,
        )

    if writer is not None:
        writer.close()


if __name__ == "__main__":
    main()
