#!/usr/bin/env python3
"""Evaluate Serial Particulate checkpoints on generated point-cloud samples."""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import numpy as np
import torch
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from torch.utils.data import ConcatDataset, DataLoader, Dataset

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


def resolve_sample_dirs(pattern: str) -> List[Path]:
    """Expand a glob pattern into sorted, existing sample directories.

    Accepts either a plain directory (``data/dataset1/test/samples``) or a glob
    that fans out over several dataset roots
    (``data/dataset*_4k_points_partfield/test/samples``). A plain path with no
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
            f"No directories matched --data-dir pattern '{pattern}'"
        )
    return directories


def build_dataset(
    pattern: str,
    **dataset_kwargs: Any,
) -> tuple[Dataset, List[Path]]:
    """Build a dataset from one or many sample directories matching ``pattern``.

    Each matched directory becomes its own ``ParticulateDataset_2p``; multiple
    matches are concatenated so a single run can evaluate across several dataset
    roots. Returns the dataset and the list of resolved directories.
    """
    directories = resolve_sample_dirs(pattern)
    datasets = [
        ParticulateDataset_2p(directory, **dataset_kwargs)
        for directory in directories
    ]
    dataset = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
    return dataset, directories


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
    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True, mmap=True
    )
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


def box_giou(points_a: np.ndarray, points_b: np.ndarray) -> float:
    """Generalized IoU between the axis-aligned 3D bounding boxes of two clouds.

    Point-membership sets have GIoU that degenerates to IoU (the smallest
    enclosing set is just the union), so segmentation GIoU is computed on each
    part's 3D bounding box instead. Returns a value in ``[-1, 1]``.

    Flat/linear parts (doors, lids, panels) have a zero-thickness box in one or
    more axes, which would make the volume ratios undefined. Each box is padded
    by a small fraction of the enclosing-box scale so every axis has positive
    thickness; the padding is negligible for volumetric parts.
    """
    if len(points_a) == 0 or len(points_b) == 0:
        return float("nan")
    min_a, max_a = points_a.min(axis=0), points_a.max(axis=0)
    min_b, max_b = points_b.min(axis=0), points_b.max(axis=0)

    enclosing_extent = np.maximum(max_a, max_b) - np.minimum(min_a, min_b)
    pad = max(1e-3 * float(enclosing_extent.max()), 1e-6)
    min_a, max_a = min_a - pad, max_a + pad
    min_b, max_b = min_b - pad, max_b + pad

    volume_a = float(np.prod(max_a - min_a))
    volume_b = float(np.prod(max_b - min_b))
    intersection = float(
        np.prod(np.clip(np.minimum(max_a, max_b) - np.maximum(min_a, min_b), 0.0, None))
    )
    union = volume_a + volume_b - intersection
    enclosing = float(np.prod(np.maximum(max_a, max_b) - np.minimum(min_a, min_b)))

    iou = intersection / union
    return float(iou - (enclosing - union) / enclosing)


def evaluate_segmentation(
    points: np.ndarray,
    pred_part_ids: np.ndarray,
    gt_part_ids: np.ndarray,
    num_parts: int,
    mapping_gt_to_pred: Mapping[int, int],
) -> Dict[str, float]:
    """Per-part segmentation quality for one sample: point mIoU and box GIoU.

    Each ground-truth part contributes one score. A matched part uses the
    point-membership IoU (and the 3D box GIoU) against its assigned prediction;
    a ground-truth part with no matched prediction is a miss and is penalised
    with IoU 0 and GIoU -1, so both metrics reflect under-segmentation.

    Also reports ``point_accuracy``: the fraction of all points in the object
    classified correctly, where a point's predicted label is remapped into
    ground-truth ids via the IoU matching (unmatched predictions can never be
    correct). Unlike the macro per-part mIoU, this is a micro, point-level score
    dominated by larger parts.
    """
    ious: list[float] = []
    gious: list[float] = []
    matched = 0
    for gt_id in range(num_parts):
        gt_mask = gt_part_ids == gt_id
        if not gt_mask.any():
            continue
        pred_id = mapping_gt_to_pred.get(gt_id)
        if pred_id is None:
            ious.append(0.0)
            gious.append(-1.0)
            continue
        matched += 1
        pred_mask = pred_part_ids == pred_id
        intersection = float(np.logical_and(pred_mask, gt_mask).sum())
        union = float(np.logical_or(pred_mask, gt_mask).sum())
        ious.append(intersection / union if union > 0.0 else 0.0)
        gious.append(box_giou(points[pred_mask], points[gt_mask]))

    # Overall point accuracy: remap predicted labels into GT ids (unmatched
    # predictions -> -1, which matches no part) and count correct points over
    # all points in the object.
    remapped_pred = np.full(pred_part_ids.shape, -1, dtype=np.int64)
    for gt_id, pred_id in mapping_gt_to_pred.items():
        remapped_pred[pred_part_ids == pred_id] = gt_id
    point_accuracy = (
        float(np.mean(remapped_pred == gt_part_ids))
        if gt_part_ids.size
        else float("nan")
    )

    def _mean(values: Iterable[float]) -> float:
        finite = [value for value in values if not math.isnan(value)]
        return float(np.mean(finite)) if finite else float("nan")

    num_gt_parts = len(ious)
    return {
        "segmentation_count": float(num_gt_parts),
        "segmentation_matched_fraction": (
            matched / num_gt_parts if num_gt_parts else float("nan")
        ),
        "segmentation_point_accuracy": point_accuracy,
        "segmentation_miou": _mean(ious),
        "segmentation_giou": _mean(gious),
    }


def predicted_hierarchy_matrix(
    predicted_hierarchy: Iterable[tuple[int, int]],
    num_parts: int,
    mapping_gt_to_pred: Mapping[int, int],
) -> np.ndarray:
    """Render predicted edges as a ``(num_parts, num_parts)`` matrix in GT ids.

    The predicted ``(parent, child)`` edges are indexed by the model's own,
    arbitrary part ids, so they are translated into ground-truth part ids via
    the inverse of the IoU matching before being placed in the matrix. Edges
    whose endpoints are unmatched (spurious predicted parts) have no cell to
    occupy and are dropped.
    """
    matrix = np.zeros((num_parts, num_parts), dtype=bool)
    pred_to_gt = {pred: gt for gt, pred in mapping_gt_to_pred.items()}
    for parent, child in predicted_hierarchy:
        gt_parent = pred_to_gt.get(int(parent))
        gt_child = pred_to_gt.get(int(child))
        if gt_parent is not None and gt_child is not None and gt_parent != gt_child:
            matrix[gt_parent, gt_child] = True
    return matrix


def evaluate_hierarchy(
    predicted_hierarchy: Iterable[tuple[int, int]],
    gt_structure: np.ndarray,
    num_parts: int,
    mapping_gt_to_pred: Mapping[int, int],
) -> Dict[str, float]:
    """Per-edge binary classification of the motion hierarchy for one sample.

    Every off-diagonal ordered pair ``(i, j)`` of ground-truth parts is one
    binary decision: an edge is present (1) or not (0). After aligning the
    predicted adjacency matrix into ground-truth part ids, each cell is tallied
    as a true/false positive/negative. Returns the raw confusion counts for the
    sample plus ``exact_match`` (1 when the predicted and ground-truth matrices
    are identical, i.e. no misclassified edge).
    """
    gt = np.asarray(gt_structure, dtype=bool)[:num_parts, :num_parts].copy()
    np.fill_diagonal(gt, False)
    pred = predicted_hierarchy_matrix(
        predicted_hierarchy,
        num_parts,
        mapping_gt_to_pred,
    )

    off_diagonal = ~np.eye(num_parts, dtype=bool)
    gt_flat = gt[off_diagonal]
    pred_flat = pred[off_diagonal]

    true_positives = int(np.logical_and(pred_flat, gt_flat).sum())
    false_positives = int(np.logical_and(pred_flat, ~gt_flat).sum())
    false_negatives = int(np.logical_and(~pred_flat, gt_flat).sum())
    true_negatives = int(np.logical_and(~pred_flat, ~gt_flat).sum())

    return {
        "hierarchy_count": 1.0,
        "hierarchy_true_positives": float(true_positives),
        "hierarchy_false_positives": float(false_positives),
        "hierarchy_false_negatives": float(false_negatives),
        "hierarchy_true_negatives": float(true_negatives),
        "hierarchy_exact_match": float(
            false_positives == 0 and false_negatives == 0
        ),
    }


def summarize_hierarchy(records: Iterable[Mapping[str, float]]) -> Dict[str, float]:
    """Micro-average per-sample confusion counts into corpus-level metrics."""
    records = list(records)
    if not records:
        return {}

    true_positives = sum(record["hierarchy_true_positives"] for record in records)
    false_positives = sum(record["hierarchy_false_positives"] for record in records)
    false_negatives = sum(record["hierarchy_false_negatives"] for record in records)
    true_negatives = sum(record["hierarchy_true_negatives"] for record in records)

    predicted_positives = true_positives + false_positives
    actual_positives = true_positives + false_negatives
    total = predicted_positives + false_negatives + true_negatives

    precision = (
        true_positives / predicted_positives if predicted_positives else float("nan")
    )
    recall = true_positives / actual_positives if actual_positives else float("nan")
    if math.isnan(precision) or math.isnan(recall) or (precision + recall) == 0.0:
        f1 = float("nan")
    else:
        f1 = 2.0 * precision * recall / (precision + recall)

    return {
        "hierarchy_count": float(len(records)),
        "hierarchy_true_positives": true_positives,
        "hierarchy_false_positives": false_positives,
        "hierarchy_false_negatives": false_negatives,
        "hierarchy_true_negatives": true_negatives,
        "hierarchy_edge_precision": precision,
        "hierarchy_edge_recall": recall,
        "hierarchy_edge_f1": f1,
        "hierarchy_edge_accuracy": (true_positives + true_negatives) / total
        if total
        else float("nan"),
        "hierarchy_exact_match": float(
            np.mean([record["hierarchy_exact_match"] for record in records])
        ),
    }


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


def save_sample_results(
    output_dir: Path,
    batch: Mapping[str, Any],
    prediction: Mapping[str, Any],
    mapping_gt_to_pred: Mapping[int, int],
    record: Mapping[str, Any],
    feature_key: str,
    checkpoint_path: Optional[Path],
) -> Path:
    """Export source data, exact sampled inputs/targets and predictions, without features.

    Namespaces keep original pose-relative targets separate from the effective
    absolute-limit targets used by the evaluator. Prediction labels index the
    sampled reference cloud, not the original 4096-point cloud.
    """
    source_path = Path(batch["sample_path"][0])
    dataset_name = source_path.parents[2].name
    directory = output_dir / dataset_name
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / source_path.name
    if destination.exists():
        raise FileExistsError(f"Refusing to overwrite sample export: {destination}")

    arrays = {}
    with np.load(source_path, allow_pickle=False) as source:
        for key in source.files:
            if (key == feature_key or key.startswith(feature_key + "_")
                    or key.startswith("partfield_features")):
                continue
            arrays[f"source__{key}"] = source[key]

    num_parts = int(batch["num_valid_parts"][0].cpu())
    for key, value in batch.items():
        if key in {"feats", "feats2", "sample_path", "object_path"}:
            continue
        if not torch.is_tensor(value):
            continue
        value = value[0].detach().cpu().numpy()
        is_target = key.startswith("gt_") or key in {
            "part_ids", "num_valid_parts", "part_structure_matrix"
        }
        if key == "part_structure_matrix":
            value = value[:num_parts, :num_parts]
        elif key.startswith("gt_") and key != "gt_closest_point_on_axis":
            value = value[:num_parts]
        namespace = "ground_truth" if is_target else "input"
        arrays[f"{namespace}__{key}"] = value

    # Context labels are useful for visualization even though only the reference
    # pose is predicted. Save the correspondence to both original source clouds.
    pose_keys = arrays.get("source__pose_keys", np.asarray(["start", "end"]))
    for suffix, pose in (("", str(pose_keys[0])), ("2", str(pose_keys[1]))):
        labels = arrays.get(f"source__part_ids_{pose}")
        if labels is None:
            labels = arrays[f"source__point_to_bone_{pose}"]
        arrays[f"ground_truth__part_ids{suffix}"] = labels[
            arrays[f"input__decoder_indices{suffix}"]
        ]

    for key, value in prediction.items():
        if value is None:
            continue
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        value = np.asarray(value)
        if key == "motion_hierarchy":
            value = value.astype(np.int64).reshape(-1, 2)
        if value.dtype.hasobject:
            raise TypeError(f"Prediction {key} cannot be saved without pickle")
        arrays[f"prediction__{key}"] = value

    pred_ids = np.asarray(prediction["part_ids"], dtype=np.int64)
    max_parts = len(prediction["is_part_revolute"])
    arrays["prediction__point_masks"] = pred_ids[:, None] == np.arange(max_parts)
    arrays["prediction__present_part_ids"] = np.unique(pred_ids)
    arrays["prediction__part_motion_class"] = (
        np.asarray(prediction["is_part_revolute"], dtype=np.int8)
        + 2 * np.asarray(prediction["is_part_prismatic"], dtype=np.int8)
    )
    adjacency = np.zeros((max_parts, max_parts), dtype=bool)
    edges = arrays["prediction__motion_hierarchy"]
    if len(edges):
        adjacency[edges[:, 0], edges[:, 1]] = True
    arrays["prediction__part_structure_matrix"] = adjacency
    arrays["matching__gt_to_pred"] = np.asarray(
        sorted(mapping_gt_to_pred.items()), dtype=np.int64
    ).reshape(-1, 2)
    aligned = np.full(pred_ids.shape, -1, dtype=np.int64)
    for gt_id, pred_id in mapping_gt_to_pred.items():
        aligned[pred_ids == pred_id] = gt_id
    arrays["matching__aligned_pred_part_ids"] = aligned
    arrays["metadata__sample_path"] = np.asarray(str(source_path))
    arrays["metadata__sample_index"] = np.asarray(record["sample_index"])
    arrays["metadata__checkpoint"] = np.asarray(str(checkpoint_path or ""))
    arrays["metadata__predicted_pose"] = np.asarray(str(pose_keys[0]))
    arrays["metadata__schema_version"] = np.asarray(1, dtype=np.int16)

    temporary = destination.with_suffix(".tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(destination)
    with destination.with_suffix(".json").open("w", encoding="utf-8") as handle:
        json.dump({**record, "results_path": str(destination)}, handle, indent=2)
    return destination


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
    predictions_dir: Optional[Path] = None,
    feature_key: str = "partfield_features",
    checkpoint_path: Optional[Path] = None,
    log_every: int = 10,
) -> Dict[str, Any]:
    all_joint_metrics: Dict[str, list[float]] = defaultdict(list)
    per_joint_metrics: Dict[int, Dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    hierarchy_records: list[Dict[str, float]] = []
    all_segmentation_metrics: Dict[str, list[float]] = defaultdict(list)
    sample_records = []

    model.eval()
    started = time.monotonic()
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
            return_scores=predictions_dir is not None,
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

        gt_structure = (
            batch["part_structure_matrix"][0].detach().cpu().numpy()
        )
        hierarchy_record = evaluate_hierarchy(
            prediction["motion_hierarchy"],
            gt_structure,
            num_parts,
            mapping_gt_to_pred,
        )
        hierarchy_records.append(hierarchy_record)

        segmentation_record = evaluate_segmentation(
            points,
            pred_part_ids,
            gt_part_ids,
            num_parts,
            mapping_gt_to_pred,
        )
        add_metric_record(all_segmentation_metrics, segmentation_record)

        sample_path = batch["sample_path"][0]
        sample_record = {
            "sample_index": batch_index,
            "sample_path": sample_path,
            "joint_metrics": sample_joint_records,
            "hierarchy_metrics": hierarchy_record,
            "segmentation_metrics": segmentation_record,
        }
        if predictions_dir is not None:
            exported = save_sample_results(
                predictions_dir, batch, prediction, mapping_gt_to_pred,
                sample_record, feature_key, checkpoint_path,
            )
            sample_record["results_path"] = str(exported)
        sample_records.append(sample_record)
        if log_every > 0 and (
            (batch_index + 1) % log_every == 0 or batch_index == 0
            or batch_index + 1 == len(loader)
        ):
            elapsed = time.monotonic() - started
            remaining = elapsed / (batch_index + 1) * (len(loader) - batch_index - 1)
            print(
                f"Evaluated {batch_index + 1}/{len(loader)} samples "
                f"in {elapsed:.1f}s; estimated remaining {remaining / 60:.1f} min",
                flush=True,
            )

    return {
        "all_joints": mean_metrics(all_joint_metrics),
        "per_joint": {
            f"joint_{joint_id}": mean_metrics(metrics)
            for joint_id, metrics in sorted(per_joint_metrics.items())
        },
        "hierarchy": summarize_hierarchy(hierarchy_records),
        "segmentation": mean_metrics(all_segmentation_metrics),
        "samples": sample_records,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=str,
        default=str(REPOSITORY_ROOT / "dataset*_4k_points_partfield/test/samples"),
        help=(
            "Evaluation sample directory, or a glob matching several dataset "
            "roots, e.g. 'data/dataset*_4k_points_partfield/test/samples'. "
            "Quote globs so the shell passes the pattern through."
        ),
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=REPOSITORY_ROOT / "configs/particulate-B.yaml",
    )
    parser.add_argument("--ckpt-path", type=Path, required=True)
    parser.add_argument(
        "--predictions-dir", type=Path, default=None,
        help="Save each sample's predictions, source data and sampled inputs/GT "
             "as NPZ/JSON files, excluding PartField features.",
    )
    parser.add_argument("--log-every", type=int, default=10)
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
    args.model_config = args.model_config.expanduser().resolve()
    args.ckpt_path = args.ckpt_path.expanduser().resolve()
    args.output_json = args.output_json.expanduser().resolve()
    if args.predictions_dir is not None:
        args.predictions_dir = args.predictions_dir.expanduser().resolve()
        if args.predictions_dir.exists() and any(args.predictions_dir.rglob("*.npz")):
            raise FileExistsError(
                f"Choose an empty --predictions-dir: {args.predictions_dir}"
            )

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
    dataset, data_dirs = build_dataset(
        args.data_dir,
        encoder_points=args.encoder_points,
        decoder_points=args.decoder_points,
        max_parts=max_parts,
        min_decoder_points_per_part=args.min_decoder_points_per_part,
        training=False,
        seed=args.seed,
        validate_samples=not args.no_sample_validation,
        feature_key=args.feature_key,
        include_sample_indices=args.predictions_dir is not None,
    )
    print(
        f"Eval samples from {len(data_dirs)} directory(ies): "
        + ", ".join(str(directory) for directory in data_dirs)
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
        predictions_dir=args.predictions_dir,
        feature_key=args.feature_key,
        checkpoint_path=args.ckpt_path,
        log_every=args.log_every,
    )

    print_metric_block("All joints average metrics", results["all_joints"])
    print_metric_block("Segmentation average metrics", results["segmentation"])
    print_metric_block("Motion hierarchy average metrics", results["hierarchy"])
    for joint_name, metrics in results["per_joint"].items():
        joint_id = joint_name.removeprefix("joint_")
        print_metric_block(f"joint:{joint_id} average metrics", metrics)

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    output = {
        "checkpoint": str(args.ckpt_path),
        "data_dir": str(args.data_dir),
        "data_dirs": [str(directory) for directory in data_dirs],
        "model_config": str(args.model_config),
        "prediction_frame": prediction_frame,
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
        "model_config_values": model_config,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "num_samples": len(dataset),
        "predictions_dir": str(args.predictions_dir) if args.predictions_dir else None,
        "metrics": results,
    }
    with args.output_json.open("w", encoding="utf-8") as handle:
        json.dump(output, handle, indent=2, sort_keys=True)
    print(f"Saved metrics to {args.output_json}")


if __name__ == "__main__":
    main()
