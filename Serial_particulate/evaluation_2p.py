#!/usr/bin/env python3
"""Evaluate Serial Particulate checkpoints on generated point-cloud samples."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping, Optional

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from torch.utils.data import DataLoader

from Serial_particulate.dataset import (
    ParticulateDataset_2p,
    collate_particulate_batch,
)
from particulate.articulation_utils import plucker_to_axis_point
from particulate.models_2p import PAT_B, PAT_L, PAT_S, PAT_XL


MODEL_BUILDERS = {
    "S": PAT_S,
    "B": PAT_B,
    "L": PAT_L,
    "XL": PAT_XL,
}


class PartFieldFeatureExtractor:
    """Frozen PartField wrapper matching the training/inference feature path."""

    def __init__(self, device: torch.device) -> None:
        if device.type != "cuda":
            raise RuntimeError(
                "Online PartField feature extraction requires CUDA. Use "
                "--feature-source cached if precomputed features are available."
            )
        from partfield_utils import get_partfield_model, obtain_partfield_feats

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


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(config_path: Path) -> tuple[torch.nn.Module, Dict[str, Any]]:
    config = OmegaConf.to_container(
        OmegaConf.load(config_path),
        resolve=True,
    )
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: model config must be a mapping")
    config = dict(config)
    model_size = str(config.pop("model_size", "B")).upper()
    if model_size not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported model size '{model_size}'")
    return MODEL_BUILDERS[model_size](**config), {
        "model_size": model_size,
        **config,
    }


def load_model_weights(model: torch.nn.Module, checkpoint_path: Path) -> Dict[str, Any]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    return checkpoint if isinstance(checkpoint, dict) else {}


def create_dataloader(
    dataset: ParticulateDataset_2p,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=1,
        shuffle=False,
        num_workers=0,
        pin_memory=False,
        generator=generator,
        collate_fn=collate_particulate_batch,
        drop_last=False,
    )


def move_batch_to_device(
    batch: Mapping[str, Any],
    device: torch.device,
) -> Dict[str, Any]:
    return {
        key: value.to(device, non_blocking=True) if torch.is_tensor(value) else value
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
                f"Dataset does not contain cached '{feats_key}' features. Use "
                "--feature-source partfield or regenerate cached features."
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


def axis_angle_degrees(axis_a: np.ndarray, axis_b: np.ndarray) -> float:
    norm_a = float(np.linalg.norm(axis_a))
    norm_b = float(np.linalg.norm(axis_b))
    if norm_a < 1e-8 or norm_b < 1e-8:
        return float("nan")
    unit_a = axis_a / norm_a
    unit_b = axis_b / norm_b
    cosine = abs(float(np.clip(unit_a @ unit_b, -1.0, 1.0)))
    return float(np.degrees(np.arccos(cosine)))


def line_distance(
    plucker_a: np.ndarray,
    plucker_b: np.ndarray,
) -> float:
    axis_a, point_a = plucker_to_axis_point(plucker_a)
    axis_b, point_b = plucker_to_axis_point(plucker_b)
    axis_a = axis_a / max(float(np.linalg.norm(axis_a)), 1e-8)
    axis_b = axis_b / max(float(np.linalg.norm(axis_b)), 1e-8)
    cross_axes = np.cross(axis_a, axis_b)
    cross_norm = float(np.linalg.norm(cross_axes))
    delta = point_b - point_a
    if cross_norm < 1e-8:
        return float(np.linalg.norm(np.cross(delta, axis_a)))
    return float(abs(delta @ cross_axes) / cross_norm)


def range_l1(pred_range: np.ndarray, gt_range: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(pred_range) - np.asarray(gt_range))))


def motion_class(
    is_revolute: bool,
    is_prismatic: bool,
) -> int:
    return int(is_revolute) + 2 * int(is_prismatic)


def part_iou_matching(
    pred_part_ids: np.ndarray,
    gt_part_ids: np.ndarray,
    num_gt_parts: int,
) -> Dict[int, int]:
    pred_ids = np.unique(pred_part_ids)
    gt_ids = np.arange(num_gt_parts)
    if len(pred_ids) == 0 or len(gt_ids) == 0:
        return {}

    iou = np.zeros((len(gt_ids), len(pred_ids)), dtype=np.float64)
    for gt_index, gt_id in enumerate(gt_ids):
        gt_mask = gt_part_ids == gt_id
        for pred_index, pred_id in enumerate(pred_ids):
            pred_mask = pred_part_ids == pred_id
            intersection = np.logical_and(gt_mask, pred_mask).sum()
            union = np.logical_or(gt_mask, pred_mask).sum()
            iou[gt_index, pred_index] = intersection / max(float(union), 1.0)

    row_indices, col_indices = linear_sum_assignment(-iou)
    mapping = {}
    for row_index, col_index in zip(row_indices, col_indices):
        if iou[row_index, col_index] > 0.0:
            mapping[int(gt_ids[row_index])] = int(pred_ids[col_index])
    return mapping


def apply_pca_sign_convention(frame: np.ndarray) -> np.ndarray:
    axis0 = frame[:, 0]
    axis1 = frame[:, 1]

    def orient(axis: np.ndarray) -> np.ndarray:
        dominant = int(np.argmax(np.abs(axis)))
        return -axis if axis[dominant] < 0 else axis

    axis0 = orient(axis0)
    axis1 = orient(axis1)
    axis2 = np.cross(axis0, axis1)
    axis2 = axis2 / max(float(np.linalg.norm(axis2)), 1e-8)
    return np.stack((axis0, axis1, axis2), axis=-1)


def pca_frames_from_part_ids(
    points: np.ndarray,
    part_ids: np.ndarray,
    num_parts: int,
) -> tuple[np.ndarray, np.ndarray]:
    centers = np.zeros((num_parts, 3), dtype=np.float64)
    frames = np.tile(np.eye(3, dtype=np.float64), (num_parts, 1, 1))
    for part_id in range(num_parts):
        part_points = points[part_ids == part_id]
        if len(part_points) < 3:
            continue
        center = part_points.mean(axis=0)
        offsets = part_points - center
        covariance = (offsets.T @ offsets) / max(len(part_points), 1)
        _, eigvecs = np.linalg.eigh(covariance)
        frame = eigvecs[:, [2, 1, 0]]
        centers[part_id] = center
        frames[part_id] = apply_pca_sign_convention(frame)
    return centers, frames


def transform_vector_from_frame(vector: np.ndarray, frame: np.ndarray) -> np.ndarray:
    return frame @ vector


def transform_plucker_from_frame(
    plucker: np.ndarray,
    frame: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    direction = transform_vector_from_frame(plucker[:3], frame)
    moment = transform_vector_from_frame(plucker[3:], frame)
    moment = moment + np.cross(direction, center)
    return np.concatenate((direction, moment), axis=0)


def transform_canonical_prediction_to_global(
    prediction: Dict[str, Any],
    points: np.ndarray,
) -> Dict[str, Any]:
    part_ids = np.asarray(prediction["part_ids"], dtype=np.int64)
    num_parts = len(prediction["is_part_revolute"])
    centers, frames = pca_frames_from_part_ids(points, part_ids, num_parts)

    prediction = dict(prediction)
    if prediction.get("revolute_plucker") is not None:
        revolute = np.asarray(prediction["revolute_plucker"]).copy()
        for part_id in range(len(revolute)):
            revolute[part_id] = transform_plucker_from_frame(
                revolute[part_id],
                frames[part_id],
                centers[part_id],
            )
        prediction["revolute_plucker"] = revolute

    if prediction.get("prismatic_axis") is not None:
        prismatic = np.asarray(prediction["prismatic_axis"]).copy()
        for part_id in range(len(prismatic)):
            prismatic[part_id] = transform_vector_from_frame(
                prismatic[part_id],
                frames[part_id],
            )
        prediction["prismatic_axis"] = prismatic

    return prediction


def detect_prediction_frame(
    requested: str,
    checkpoint_path: Path,
    checkpoint: Mapping[str, Any],
) -> str:
    if requested != "auto":
        return requested
    candidates = [str(checkpoint_path)]
    arguments = checkpoint.get("arguments")
    if isinstance(arguments, Mapping):
        output_dir = arguments.get("output_dir")
        if output_dir is not None:
            candidates.append(str(output_dir))
    joined = " ".join(candidates).lower()
    return "pca-local" if "canonical" in joined else "global"


def evaluate_joint(
    gt_part_id: int,
    pred_part_id: Optional[int],
    prediction: Mapping[str, Any],
    gt_motion_class: np.ndarray,
    gt_revolute_plucker: np.ndarray,
    gt_revolute_range: np.ndarray,
    gt_prismatic_axis: np.ndarray,
    gt_prismatic_range: np.ndarray,
) -> Dict[str, float]:
    gt_class = int(gt_motion_class[gt_part_id])
    gt_is_revolute = gt_class in (1, 3)
    gt_is_prismatic = gt_class in (2, 3)

    metrics: Dict[str, float] = {
        "count": 1.0,
        "matched": 0.0,
        "motion_class_accuracy": 0.0,
    }
    if pred_part_id is None:
        return metrics

    pred_is_revolute = bool(prediction["is_part_revolute"][pred_part_id])
    pred_is_prismatic = bool(prediction["is_part_prismatic"][pred_part_id])
    pred_class = motion_class(pred_is_revolute, pred_is_prismatic)
    metrics["matched"] = 1.0
    metrics["motion_class_accuracy"] = float(pred_class == gt_class)

    if gt_is_revolute:
        pred_plucker = np.asarray(prediction["revolute_plucker"][pred_part_id])
        gt_plucker = gt_revolute_plucker[gt_part_id]
        metrics["revolute_axis_angle_deg"] = axis_angle_degrees(
            pred_plucker[:3],
            gt_plucker[:3],
        )
        metrics["revolute_axis_line_distance"] = line_distance(
            pred_plucker,
            gt_plucker,
        )
        metrics["revolute_range_l1"] = range_l1(
            prediction["revolute_range"][pred_part_id],
            gt_revolute_range[gt_part_id],
        )

    if gt_is_prismatic:
        metrics["prismatic_axis_angle_deg"] = axis_angle_degrees(
            prediction["prismatic_axis"][pred_part_id],
            gt_prismatic_axis[gt_part_id],
        )
        metrics["prismatic_range_l1"] = range_l1(
            prediction["prismatic_range"][pred_part_id],
            gt_prismatic_range[gt_part_id],
        )

    return metrics


def add_metric_record(
    accumulator: Dict[str, list[float]],
    record: Mapping[str, float],
) -> None:
    for key, value in record.items():
        if value is None:
            continue
        if isinstance(value, float) and math.isnan(value):
            continue
        accumulator[key].append(float(value))


def mean_metrics(accumulator: Mapping[str, Iterable[float]]) -> Dict[str, float]:
    output = {}
    for key, values in accumulator.items():
        values = list(values)
        if values:
            output[key] = float(np.mean(values))
    return output


def print_metric_block(title: str, metrics: Mapping[str, float]) -> None:
    print(title)
    for key in sorted(metrics):
        print(f"  {key}: {metrics[key]:.6f}")


@torch.inference_mode()
def evaluate(
    model: torch.nn.Module,
    loader: DataLoader,
    feature_source: str,
    feature_extractor: Optional[PartFieldFeatureExtractor],
    input_dim: int,
    device: torch.device,
    prediction_frame: str,
    min_part_confidence: float,
) -> Dict[str, Any]:
    all_joint_metrics: Dict[str, list[float]] = defaultdict(list)
    per_joint_metrics: Dict[int, Dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    sample_records = []

    model.eval()
    for batch_index, batch in enumerate(loader):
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
        predictions = model.infer(
            xyz=batch["xyz"],
            feats=features,
            xyz2=batch["xyz2"],
            feats2=features2,
            normals=batch["normals"],
            normals2=batch["normals2"],
            output_all_hyps=False,
            min_part_confidence=min_part_confidence,
        )
        prediction = predictions[0]

        points = batch["xyz"][0].detach().cpu().numpy()
        gt_part_ids = batch["part_ids"][0].detach().cpu().numpy()
        num_parts = int(batch["num_valid_parts"][0].detach().cpu())
        if prediction_frame == "pca-local":
            prediction = transform_canonical_prediction_to_global(
                prediction,
                points,
            )

        pred_part_ids = np.asarray(prediction["part_ids"], dtype=np.int64)
        mapping_gt_to_pred = part_iou_matching(
            pred_part_ids,
            gt_part_ids,
            num_parts,
        )

        gt_motion_class = (
            batch["gt_part_motion_class"][0, :num_parts].detach().cpu().numpy()
        )
        gt_revolute_plucker = (
            batch["gt_revolute_plucker"][0, :num_parts].detach().cpu().numpy()
        )
        gt_revolute_range = (
            batch["gt_revolute_range"][0, :num_parts].detach().cpu().numpy()
        )
        gt_prismatic_axis = (
            batch["gt_prismatic_axis"][0, :num_parts].detach().cpu().numpy()
        )
        gt_prismatic_range = (
            batch["gt_prismatic_range"][0, :num_parts].detach().cpu().numpy()
        )

        sample_joint_records = {}
        for gt_part_id in range(num_parts):
            if gt_motion_class[gt_part_id] == 0:
                continue
            record = evaluate_joint(
                gt_part_id,
                mapping_gt_to_pred.get(gt_part_id),
                prediction,
                gt_motion_class,
                gt_revolute_plucker,
                gt_revolute_range,
                gt_prismatic_axis,
                gt_prismatic_range,
            )
            add_metric_record(all_joint_metrics, record)
            add_metric_record(per_joint_metrics[gt_part_id], record)
            sample_joint_records[f"joint_{gt_part_id}"] = record

        sample_path = batch["sample_path"][0]
        sample_records.append(
            {
                "sample_index": batch_index,
                "sample_path": sample_path,
                "joint_metrics": sample_joint_records,
            }
        )

    return {
        "all_joints": mean_metrics(all_joint_metrics),
        "per_joint": {
            f"joint_{joint_id}": mean_metrics(metrics)
            for joint_id, metrics in sorted(per_joint_metrics.items())
        },
        "samples": sample_records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=REPOSITORY_ROOT / "dataset_4k_points_partfield/test/samples",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=REPOSITORY_ROOT / "configs/particulate-B.yaml",
    )
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPOSITORY_ROOT / "evaluation_outputs/metrics.json",
    )
    parser.add_argument("--encoder-points", type=int, default=4096)
    parser.add_argument("--decoder-points", type=int, default=2_048)
    parser.add_argument("--min-decoder-points-per-part", type=int, default=64)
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
        "--prediction-frame",
        choices=("auto", "global", "pca-local"),
        default="auto",
        help=(
            "Use 'global' for train.py checkpoints and 'pca-local' for "
            "train_canonical.py checkpoints. 'auto' detects canonical paths."
        ),
    )
    parser.add_argument("--min-part-confidence", type=float, default=0.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-sample-validation", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    args.data_dir = args.data_dir.expanduser().resolve()
    args.model_config = args.model_config.expanduser().resolve()
    args.ckpt_path = args.ckpt_path.expanduser().resolve()
    args.output_json = args.output_json.expanduser().resolve()

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model, model_config = build_model(args.model_config)
    checkpoint = load_model_weights(model, args.ckpt_path)
    prediction_frame = detect_prediction_frame(
        args.prediction_frame,
        args.ckpt_path,
        checkpoint,
    )
    model.to(device).eval()

    max_parts = int(model_config["max_parts"])
    input_dim = int(model_config["input_dim"])
    dataset = ParticulateDataset_2p(
        args.data_dir,
        encoder_points=args.encoder_points,
        decoder_points=args.decoder_points,
        max_parts=max_parts,
        min_decoder_points_per_part=args.min_decoder_points_per_part,
        training=False,
        seed=args.seed,
        validate_samples=not args.no_sample_validation,
        feature_key=args.feature_key,
    )
    loader = create_dataloader(dataset, args.seed)
    feature_extractor = (
        PartFieldFeatureExtractor(device)
        if args.feature_source == "partfield"
        else None
    )

    print(
        f"Evaluating {args.ckpt_path} on {len(dataset)} samples "
        f"with prediction_frame={prediction_frame}"
    )
    results = evaluate(
        model,
        loader,
        args.feature_source,
        feature_extractor,
        input_dim,
        device,
        prediction_frame,
        args.min_part_confidence,
    )

    print_metric_block("All joints average metrics", results["all_joints"])
    for joint_name, metrics in results["per_joint"].items():
        joint_id = joint_name.removeprefix("joint_")
        print_metric_block(f"joint:{joint_id} average metrics", metrics)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "checkpoint": str(args.ckpt_path),
        "data_dir": str(args.data_dir),
        "model_config": str(args.model_config),
        "prediction_frame": prediction_frame,
        "metrics": results,
    }
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
    print(f"Saved metrics to {args.output_json}")


if __name__ == "__main__":
    main()
