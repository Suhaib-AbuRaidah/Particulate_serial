#!/usr/bin/env python3
"""Run Particulate inference directly on point clouds without mesh projection."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

# PyTorch 2.6+ defaults to weights_only=True; PartField checkpoints contain
# configuration objects.
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from omegaconf import OmegaConf
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from yacs.config import CfgNode

from particulate.articulation_utils import plucker_to_axis_point
from particulate.models import PAT_B, PAT_L, PAT_S, PAT_XL


torch.serialization.add_safe_globals([CfgNode])
torch.manual_seed(42)

MODEL_BUILDERS = {
    "S": PAT_S,
    "B": PAT_B,
    "L": PAT_L,
    "XL": PAT_XL,
}

PART_COLORS = np.asarray(
    [
        [31, 119, 180],
        [255, 127, 14],
        [44, 160, 44],
        [214, 39, 40],
        [148, 103, 189],
        [140, 86, 75],
        [227, 119, 194],
        [127, 127, 127],
        [188, 189, 34],
        [23, 190, 207],
        [174, 199, 232],
        [255, 187, 120],
        [152, 223, 138],
        [255, 152, 150],
        [197, 176, 213],
        [196, 156, 148],
    ],
    dtype=np.uint8,
)
REVOLUTE_COLOR = np.asarray([255, 0, 0], dtype=np.uint8)
PRISMATIC_COLOR = np.asarray([255, 255, 0], dtype=np.uint8)
ORIGIN_COLOR = np.asarray([255, 255, 255], dtype=np.uint8)
SUPPORTED_EXTENSIONS = {".npz", ".npy", ".ply", ".pcd", ".xyz", ".txt"}


def rotation_to_z_up(up_dir: str) -> np.ndarray:
    """Return the same up-direction transform used by the mesh inference script."""

    rotations = {
        "X": [[0, 0, -1], [0, 1, 0], [1, 0, 0]],
        "-X": [[0, 0, 1], [0, 1, 0], [-1, 0, 0]],
        "Y": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        "-Y": [[1, 0, 0], [0, 0, 1], [0, -1, 0]],
        "Z": np.eye(3),
        "-Z": [[1, 0, 0], [0, -1, 0], [0, 0, -1]],
    }
    return np.asarray(rotations[up_dir], dtype=np.float32)


def _load_npz(path: Path) -> tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    with np.load(path, allow_pickle=False) as archive:
        if "points" in archive:
            points = archive["points"]
        elif "xyz" in archive:
            points = archive["xyz"]
        else:
            raise KeyError(f"{path}: expected a 'points' or 'xyz' array")
        normals = archive["normals"] if "normals" in archive else None
        metadata = {
            "generator_normalized": (
                "normalization_center" in archive
                and "normalization_scale" in archive
            ),
            "source_normalization_center": (
                archive["normalization_center"].tolist()
                if "normalization_center" in archive
                else None
            ),
            "source_normalization_scale": (
                float(archive["normalization_scale"])
                if "normalization_scale" in archive
                else None
            ),
            "object_path": (
                str(archive["object_path"])
                if "object_path" in archive
                else ""
            ),
        }
        if "link_axes_plucker" in archive:
            metadata["gt_link_axes_plucker"] = np.asarray(
                archive["link_axes_plucker"],
                dtype=np.float32,
            )
        if "part_ids" in archive:
            metadata["gt_part_ids"] = np.asarray(
                archive["part_ids"],
                dtype=np.int64,
            )
        elif "point_to_bone" in archive:
            metadata["gt_part_ids"] = np.asarray(
                archive["point_to_bone"],
                dtype=np.int64,
            )
    return points, normals, metadata


def _load_npy(path: Path) -> tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    array = np.load(path, allow_pickle=False)
    if array.ndim != 2 or array.shape[1] not in (3, 6):
        raise ValueError(f"{path}: expected an (N,3) or (N,6) array")
    normals = array[:, 3:6] if array.shape[1] == 6 else None
    return array[:, :3], normals, {}


def _load_text(path: Path) -> tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    array = np.loadtxt(path, dtype=np.float32)
    if array.ndim != 2 or array.shape[1] not in (3, 6):
        raise ValueError(f"{path}: expected 3 or 6 whitespace-separated columns")
    normals = array[:, 3:6] if array.shape[1] == 6 else None
    return array[:, :3], normals, {}


def _load_open3d(
    path: Path,
) -> tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    import open3d as o3d

    cloud = o3d.io.read_point_cloud(str(path))
    points = np.asarray(cloud.points)
    if len(points) == 0:
        raise ValueError(f"{path}: point cloud is empty or could not be read")
    normals = np.asarray(cloud.normals) if cloud.has_normals() else None
    return points, normals, {}


def load_point_cloud(
    path: Path,
) -> tuple[np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Load points without sampling or changing their order."""

    extension = path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"Unsupported point-cloud format '{extension}'; use {supported}")
    if extension == ".npz":
        points, normals, metadata = _load_npz(path)
    elif extension == ".npy":
        points, normals, metadata = _load_npy(path)
    elif extension in {".xyz", ".txt"}:
        points, normals, metadata = _load_text(path)
    else:
        points, normals, metadata = _load_open3d(path)

    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"{path}: points must have shape (N,3)")
    if len(points) < 2:
        raise ValueError(f"{path}: at least two points are required")
    if not np.isfinite(points).all():
        raise ValueError(f"{path}: points contain non-finite values")

    if normals is not None:
        normals = np.asarray(normals, dtype=np.float32)
        if normals.shape != points.shape:
            raise ValueError(f"{path}: normals must have shape {points.shape}")
        if not np.isfinite(normals).all():
            raise ValueError(f"{path}: normals contain non-finite values")
    return points, normals, metadata


def estimate_normals(points: np.ndarray, neighbors: int) -> np.ndarray:
    """Estimate normals only when the input cloud does not provide them."""

    import open3d as o3d

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    cloud.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamKNN(
            knn=min(max(neighbors, 3), len(points))
        )
    )
    normals = np.asarray(cloud.normals, dtype=np.float32)
    if not np.isfinite(normals).all():
        raise ValueError("Normal estimation produced non-finite values")
    return normals


def normalize_normals(normals: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(normals, axis=1, keepdims=True)
    return normals / np.maximum(lengths, 1e-8)


def prepare_point_cloud(
    points: np.ndarray,
    normals: Optional[np.ndarray],
    metadata: Mapping[str, Any],
    up_dir: str,
    normalization: str,
    normal_neighbors: int,
) -> tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Rotate and normalize an existing cloud while preserving all points."""

    rotation = rotation_to_z_up(up_dir)
    transformed_points = points @ rotation.T

    if normals is None:
        print("Input has no normals; estimating them from neighboring points.")
        transformed_normals = estimate_normals(
            transformed_points,
            normal_neighbors,
        )
    else:
        transformed_normals = normals @ rotation.T
    transformed_normals = normalize_normals(transformed_normals)

    already_normalized = bool(metadata.get("generator_normalized", False))
    should_normalize = (
        normalization == "normalize"
        or (normalization == "auto" and not already_normalized)
    )
    if should_normalize:
        bbox_min = transformed_points.min(axis=0)
        bbox_max = transformed_points.max(axis=0)
        center = (bbox_min + bbox_max) * 0.5
        longest_side = float((bbox_max - bbox_min).max())
        if longest_side <= 0:
            raise ValueError("Point cloud has a zero-size bounding box")
        scale = 1.0 / longest_side
        transformed_points = (transformed_points - center) * scale
    else:
        center = np.zeros(3, dtype=np.float32)
        scale = 1.0

    transform_metadata = {
        "up_dir": up_dir,
        "rotation_to_z_up": rotation.tolist(),
        "normalization_mode": normalization,
        "input_was_generator_normalized": already_normalized,
        "applied_normalization_center": np.asarray(center).tolist(),
        "applied_normalization_scale": float(scale),
    }
    return (
        transformed_points.astype(np.float32),
        transformed_normals.astype(np.float32),
        transform_metadata,
    )


def build_model(config_path: Path) -> torch.nn.Module:
    config = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
    if not isinstance(config, dict):
        raise ValueError(f"{config_path}: model config must be a mapping")
    config = dict(config)
    model_size = str(config.pop("model_size", "B")).upper()
    if model_size not in MODEL_BUILDERS:
        raise ValueError(f"Unsupported model size '{model_size}'")
    return MODEL_BUILDERS[model_size](**config)


def load_model_weights(model: torch.nn.Module, checkpoint_path: Path) -> None:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    state_dict = (
        checkpoint["model"]
        if isinstance(checkpoint, dict) and "model" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)


def resolve_model_checkpoint(checkpoint_path: Optional[Path]) -> Path:
    if checkpoint_path is not None:
        return checkpoint_path.expanduser().resolve()
    downloaded = hf_hub_download(
        repo_id="rayli/Particulate",
        filename="model.pt",
    )
    return Path(downloaded)


def ensure_partfield_checkpoint() -> None:
    checkpoint = REPOSITORY_ROOT / "PartField/model/model_objaverse.ckpt"
    if checkpoint.exists():
        return
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    hf_hub_download(
        repo_id="mikaelaangel/partfield-ckpt",
        filename="model_objaverse.ckpt",
        local_dir=checkpoint.parent,
    )


@torch.inference_mode()
def predict_point_cloud(
    model: torch.nn.Module,
    partfield_model: torch.nn.Module,
    points: np.ndarray,
    normals: np.ndarray,
    device: torch.device,
    min_part_confidence: float,
) -> list[Dict[str, Any]]:
    """Infer directly on every supplied point."""

    from partfield_utils import obtain_partfield_feats

    points_tensor = torch.from_numpy(points).to(device).unsqueeze(0)
    normals_tensor = torch.from_numpy(normals).to(device).unsqueeze(0)
    features = obtain_partfield_feats(
        partfield_model,
        points_tensor,
        points_tensor,
    )
    return model.infer(
        xyz=points_tensor,
        feats=features,
        normals=normals_tensor,
        output_all_hyps=True,
        min_part_confidence=min_part_confidence,
    )


def rotation_from_z(direction: np.ndarray) -> np.ndarray:
    """Return a rotation matrix that maps +Z onto ``direction``."""

    direction = np.asarray(direction, dtype=np.float64)
    direction /= np.linalg.norm(direction)
    z_axis = np.asarray([0.0, 0.0, 1.0])
    cosine = float(np.clip(z_axis @ direction, -1.0, 1.0))
    if cosine > 1.0 - 1e-8:
        return np.eye(3)
    if cosine < -1.0 + 1e-8:
        return np.asarray(
            [
                [1.0, 0.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, -1.0],
            ]
        )

    axis = np.cross(z_axis, direction)
    axis /= np.linalg.norm(axis)
    angle = np.arccos(cosine)
    skew = np.asarray(
        [
            [0.0, -axis[2], axis[1]],
            [axis[2], 0.0, -axis[0]],
            [-axis[1], axis[0], 0.0],
        ]
    )
    return (
        np.eye(3)
        + np.sin(angle) * skew
        + (1.0 - np.cos(angle)) * (skew @ skew)
    )


def create_arrow_mesh(
    start: np.ndarray,
    end: np.ndarray,
    color: np.ndarray,
    cylinder_radius: float,
    cone_radius: float,
):
    import open3d as o3d

    direction = np.asarray(end) - np.asarray(start)
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        raise ValueError("Axis arrow must have non-zero length")
    cone_height = min(length * 0.15, 0.04)
    cylinder_height = max(length - cone_height, length * 0.5)
    cone_height = length - cylinder_height
    arrow = o3d.geometry.TriangleMesh.create_arrow(
        cylinder_radius=cylinder_radius,
        cone_radius=cone_radius,
        cylinder_height=cylinder_height,
        cone_height=cone_height,
    )
    arrow.rotate(rotation_from_z(direction), center=(0.0, 0.0, 0.0))
    arrow.translate(np.asarray(start, dtype=np.float64))
    arrow.paint_uniform_color(np.asarray(color, dtype=np.float64) / 255.0)
    arrow.compute_vertex_normals()
    return arrow


def create_cylinder_mesh(
    start: np.ndarray,
    end: np.ndarray,
    color: np.ndarray,
    radius: float,
):
    import open3d as o3d

    start = np.asarray(start, dtype=np.float64)
    end = np.asarray(end, dtype=np.float64)
    direction = end - start
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        raise ValueError("Axis cylinder must have non-zero length")
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(
        radius=radius,
        height=length,
    )
    cylinder.rotate(rotation_from_z(direction), center=(0.0, 0.0, 0.0))
    cylinder.translate((start + end) * 0.5)
    cylinder.paint_uniform_color(np.asarray(color, dtype=np.float64) / 255.0)
    cylinder.compute_vertex_normals()
    return cylinder


def create_dashed_axis_meshes(
    start: np.ndarray,
    end: np.ndarray,
    color: np.ndarray,
    radius: float,
    dash_count: int = 9,
    dash_fraction: float = 0.55,
) -> list[Any]:
    direction = np.asarray(end, dtype=np.float64) - np.asarray(
        start,
        dtype=np.float64,
    )
    length = float(np.linalg.norm(direction))
    if length < 1e-8:
        return []
    dash_count = max(int(dash_count), 1)
    dash_fraction = float(np.clip(dash_fraction, 0.05, 1.0))
    unit = direction / length
    step = length / dash_count
    dash_length = step * dash_fraction
    meshes = []
    for dash_index in range(dash_count):
        dash_start = np.asarray(start, dtype=np.float64) + unit * (
            dash_index * step
        )
        dash_end = dash_start + unit * dash_length
        meshes.append(create_cylinder_mesh(dash_start, dash_end, color, radius))
    return meshes


def create_ring_mesh(
    center: np.ndarray,
    normal: np.ndarray,
    color: np.ndarray,
    ring_radius: float,
    tube_radius: float,
):
    import open3d as o3d

    ring = o3d.geometry.TriangleMesh.create_torus(
        torus_radius=ring_radius,
        tube_radius=tube_radius,
    )
    ring.rotate(rotation_from_z(normal), center=(0.0, 0.0, 0.0))
    ring.translate(np.asarray(center, dtype=np.float64))
    ring.paint_uniform_color(np.asarray(color, dtype=np.float64) / 255.0)
    ring.compute_vertex_normals()
    return ring


def create_origin_mesh(center: np.ndarray, radius: float):
    import open3d as o3d

    origin = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
    origin.translate(np.asarray(center, dtype=np.float64))
    origin.paint_uniform_color(ORIGIN_COLOR.astype(np.float64) / 255.0)
    origin.compute_vertex_normals()
    return origin


def lightened_color(color: np.ndarray, amount: float = 0.55) -> np.ndarray:
    color = np.asarray(color, dtype=np.float64)
    return np.clip(color + (255.0 - color) * amount, 0, 255).astype(np.uint8)


def jsonable_source_metadata(metadata: Mapping[str, Any]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for key, value in metadata.items():
        if key in {"gt_link_axes_plucker", "gt_part_ids"}:
            continue
        if isinstance(value, np.ndarray):
            summary[key] = value.tolist()
        else:
            summary[key] = value
    summary["has_ground_truth_axes"] = "gt_link_axes_plucker" in metadata
    return summary


def transform_point_to_visualization(
    point: np.ndarray,
    transform_metadata: Mapping[str, Any],
) -> np.ndarray:
    rotation = np.asarray(transform_metadata["rotation_to_z_up"], dtype=np.float64)
    center = np.asarray(
        transform_metadata["applied_normalization_center"],
        dtype=np.float64,
    )
    scale = float(transform_metadata["applied_normalization_scale"])
    return (np.asarray(point, dtype=np.float64) @ rotation.T - center) * scale


def transform_direction_to_visualization(
    direction: np.ndarray,
    transform_metadata: Mapping[str, Any],
) -> np.ndarray:
    rotation = np.asarray(transform_metadata["rotation_to_z_up"], dtype=np.float64)
    return np.asarray(direction, dtype=np.float64) @ rotation.T


def ground_truth_axis_for_part(
    part_id: int,
    source_metadata: Mapping[str, Any],
    transform_metadata: Mapping[str, Any],
) -> Optional[tuple[str, np.ndarray, np.ndarray]]:
    link_axes_plucker = source_metadata.get("gt_link_axes_plucker")
    if link_axes_plucker is None or part_id >= len(link_axes_plucker):
        return None

    axes = np.asarray(link_axes_plucker[part_id], dtype=np.float64)
    revolute_axis = axes[:3]
    prismatic_axis = axes[6:9]
    if np.linalg.norm(revolute_axis) > 1e-8:
        axis, origin = plucker_to_axis_point(axes[:6])
        return (
            "revolute",
            transform_direction_to_visualization(axis, transform_metadata),
            transform_point_to_visualization(origin, transform_metadata),
        )
    if np.linalg.norm(prismatic_axis) > 1e-8:
        return (
            "prismatic",
            transform_direction_to_visualization(
                prismatic_axis,
                transform_metadata,
            ),
            np.zeros(3, dtype=np.float64),
        )
    return None


def match_predicted_parts_to_gt_parts(
    pred_part_ids: np.ndarray,
    gt_part_ids: np.ndarray,
) -> Dict[int, int]:
    pred_ids = np.unique(pred_part_ids)
    gt_ids = np.unique(gt_part_ids)
    if len(pred_ids) == 0 or len(gt_ids) == 0:
        return {}

    iou = np.zeros((len(pred_ids), len(gt_ids)), dtype=np.float64)
    for pred_index, pred_id in enumerate(pred_ids):
        pred_mask = pred_part_ids == pred_id
        for gt_index, gt_id in enumerate(gt_ids):
            gt_mask = gt_part_ids == gt_id
            intersection = np.logical_and(pred_mask, gt_mask).sum()
            union = np.logical_or(pred_mask, gt_mask).sum()
            iou[pred_index, gt_index] = intersection / max(float(union), 1.0)

    row_indices, col_indices = linear_sum_assignment(-iou)
    return {
        int(pred_ids[row_index]): int(gt_ids[col_index])
        for row_index, col_index in zip(row_indices, col_indices)
        if iou[row_index, col_index] > 0.0
    }


def apply_pca_sign_convention(frame: np.ndarray) -> np.ndarray:
    axis0 = frame[:, 0]
    axis1 = frame[:, 1]

    def orient_axis(axis: np.ndarray) -> np.ndarray:
        dominant = int(np.argmax(np.abs(axis)))
        return -axis if axis[dominant] < 0 else axis

    axis0 = orient_axis(axis0)
    axis1 = orient_axis(axis1)
    axis2 = np.cross(axis0, axis1)
    axis2 = axis2 / max(float(np.linalg.norm(axis2)), 1e-8)
    return np.stack((axis0, axis1, axis2), axis=-1)


def pca_frames_from_predicted_parts(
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


def transform_vector_from_local_frame(
    vector: np.ndarray,
    frame: np.ndarray,
) -> np.ndarray:
    return frame @ vector


def transform_point_from_local_frame(
    point: np.ndarray,
    frame: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    return frame @ point + center


def transform_plucker_from_local_frame(
    plucker: np.ndarray,
    frame: np.ndarray,
    center: np.ndarray,
) -> np.ndarray:
    direction = transform_vector_from_local_frame(plucker[:3], frame)
    moment = transform_vector_from_local_frame(plucker[3:], frame)
    moment = moment + np.cross(direction, center)
    return np.concatenate((direction, moment), axis=0)


def transform_canonical_prediction_to_global(
    prediction: Mapping[str, Any],
    points: np.ndarray,
) -> Dict[str, Any]:
    transformed = dict(prediction)
    part_ids = np.asarray(prediction["part_ids"], dtype=np.int64)
    num_parts = len(prediction["is_part_revolute"])
    centers, frames = pca_frames_from_predicted_parts(
        points,
        part_ids,
        num_parts,
    )

    if prediction.get("revolute_plucker") is not None:
        revolute_plucker = np.asarray(prediction["revolute_plucker"]).copy()
        for part_id in range(len(revolute_plucker)):
            revolute_plucker[part_id] = transform_plucker_from_local_frame(
                revolute_plucker[part_id],
                frames[part_id],
                centers[part_id],
            )
        transformed["revolute_plucker"] = revolute_plucker

    if prediction.get("prismatic_axis") is not None:
        prismatic_axis = np.asarray(prediction["prismatic_axis"]).copy()
        for part_id in range(len(prismatic_axis)):
            prismatic_axis[part_id] = transform_vector_from_local_frame(
                prismatic_axis[part_id],
                frames[part_id],
            )
        transformed["prismatic_axis"] = prismatic_axis

    if prediction.get("closest_point_on_axis") is not None:
        closest_point_on_axis = np.asarray(
            prediction["closest_point_on_axis"]
        ).copy()
        for point_index, part_id in enumerate(part_ids):
            closest_point_on_axis[point_index] = transform_point_from_local_frame(
                closest_point_on_axis[point_index],
                frames[part_id],
                centers[part_id],
            )
        transformed["closest_point_on_axis"] = closest_point_on_axis

    return transformed


def create_visualization_geometries(
    points: np.ndarray,
    normals: np.ndarray,
    prediction: Mapping[str, Any],
    source_metadata: Mapping[str, Any],
    transform_metadata: Mapping[str, Any],
    axis_radius: float,
    axis_tip_radius: float,
    ring_radius: float,
    ring_tube_radius: float,
    origin_radius: float,
) -> list[Any]:
    """Build a colored point cloud with mesh overlays for predicted joints."""

    import open3d as o3d

    part_ids = np.asarray(prediction["part_ids"])
    point_cloud = o3d.geometry.PointCloud()
    point_cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    point_cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
    point_cloud.colors = o3d.utility.Vector3dVector(
        PART_COLORS[part_ids % len(PART_COLORS)].astype(np.float64) / 255.0
    )
    geometries: list[Any] = [point_cloud]
    gt_part_ids = source_metadata.get("gt_part_ids")
    pred_to_gt_part_ids: Dict[int, int] = {}
    if gt_part_ids is not None:
        gt_part_ids = np.asarray(gt_part_ids)
        if len(gt_part_ids) == len(part_ids):
            pred_to_gt_part_ids = match_predicted_parts_to_gt_parts(
                part_ids,
                gt_part_ids,
            )

    unique_part_ids = np.unique(part_ids)
    for part_id in unique_part_ids:
        part_points = points[part_ids == part_id]
        child_color = PART_COLORS[part_id % len(PART_COLORS)]
        if bool(prediction["is_part_revolute"][part_id]):
            axis, origin = plucker_to_axis_point(
                prediction["revolute_plucker"][part_id]
            )
            color = child_color
        elif bool(prediction["is_part_prismatic"][part_id]):
            axis = prediction["prismatic_axis"][part_id]
            origin = part_points.mean(axis=0)
            color = child_color
        else:
            continue

        axis_norm = np.linalg.norm(axis)
        if not np.isfinite(axis_norm) or axis_norm < 1e-8:
            continue
        axis = axis / axis_norm
        projected = (part_points - origin) @ axis
        extent = max(float(np.ptp(projected)) * 0.2, 0.1)
        start = origin + (float(projected.min()) - extent) * axis
        end = origin + (float(projected.max()) + extent) * axis
        geometries.append(
            create_arrow_mesh(
                start,
                end,
                color,
                axis_radius,
                axis_tip_radius,
            )
        )
        geometries.append(create_origin_mesh(origin, origin_radius))
        if bool(prediction["is_part_revolute"][part_id]):
            geometries.extend(
                [
                    create_ring_mesh(
                        start,
                        axis,
                        color,
                        ring_radius,
                        ring_tube_radius,
                    ),
                    create_ring_mesh(
                        end,
                        axis,
                        color,
                        ring_radius,
                        ring_tube_radius,
                    ),
                ]
            )

        gt_part_id = pred_to_gt_part_ids.get(int(part_id))
        if gt_part_id is None:
            continue
        gt_axis = ground_truth_axis_for_part(
            gt_part_id,
            source_metadata,
            transform_metadata,
        )
        if gt_axis is None:
            continue
        _, gt_direction, gt_origin = gt_axis
        gt_axis_norm = np.linalg.norm(gt_direction)
        if not np.isfinite(gt_axis_norm) or gt_axis_norm < 1e-8:
            continue
        gt_axis_direction = gt_direction / gt_axis_norm
        gt_part_points = part_points
        if gt_part_ids is not None and len(gt_part_ids) == len(points):
            gt_mask = gt_part_ids == gt_part_id
            if np.any(gt_mask):
                gt_part_points = points[gt_mask]
        if gt_axis[0] == "prismatic":
            gt_origin = gt_part_points.mean(axis=0)
        gt_projected = (gt_part_points - gt_origin) @ gt_axis_direction
        gt_start = gt_origin + (float(gt_projected.min()) - extent) * (
            gt_axis_direction
        )
        gt_end = gt_origin + (float(gt_projected.max()) + extent) * (
            gt_axis_direction
        )
        geometries.extend(
            create_dashed_axis_meshes(
                gt_start,
                gt_end,
                lightened_color(color),
                axis_radius * 0.7,
            )
        )

    return geometries


def show_prediction(
    points: np.ndarray,
    normals: np.ndarray,
    prediction: Mapping[str, Any],
    source_metadata: Mapping[str, Any],
    transform_metadata: Mapping[str, Any],
    window_name: str,
    axis_radius: float,
    axis_tip_radius: float,
    ring_radius: float,
    ring_tube_radius: float,
    origin_radius: float,
) -> None:
    import open3d as o3d

    geometries = create_visualization_geometries(
        points,
        normals,
        prediction,
        source_metadata,
        transform_metadata,
        axis_radius,
        axis_tip_radius,
        ring_radius,
        ring_tube_radius,
        origin_radius,
    )
    o3d.visualization.draw_geometries(
        geometries,
        window_name=window_name,
        width=1280,
        height=720,
        mesh_show_back_face=True,
    )


def hierarchy_array(prediction: Mapping[str, Any]) -> np.ndarray:
    hierarchy = np.asarray(prediction["motion_hierarchy"], dtype=np.int16)
    return hierarchy.reshape(-1, 2)


def save_prediction(
    output_dir: Path,
    original_points: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    prediction: Mapping[str, Any],
    source_path: Path,
    source_metadata: Mapping[str, Any],
    transform_metadata: Mapping[str, Any],
    canonical: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    part_ids = np.asarray(prediction["part_ids"], dtype=np.int16)

    np.savez_compressed(
        output_dir / "prediction.npz",
        source_points=original_points.astype(np.float32),
        points=points,
        normals=normals,
        part_ids=part_ids,
        motion_hierarchy=hierarchy_array(prediction),
        is_part_revolute=prediction["is_part_revolute"],
        is_part_prismatic=prediction["is_part_prismatic"],
        revolute_plucker=prediction["revolute_plucker"],
        revolute_range=prediction["revolute_range"],
        prismatic_axis=prediction["prismatic_axis"],
        prismatic_range=prediction["prismatic_range"],
        closest_point_on_axis=prediction["closest_point_on_axis"],
        rotation_to_z_up=np.asarray(
            transform_metadata["rotation_to_z_up"],
            dtype=np.float32,
        ),
        applied_normalization_center=np.asarray(
            transform_metadata["applied_normalization_center"],
            dtype=np.float32,
        ),
        applied_normalization_scale=np.float32(
            transform_metadata["applied_normalization_scale"]
        ),
    )

    unique_parts = np.unique(part_ids)
    summary = {
        "source": str(source_path),
        "source_point_count": int(len(original_points)),
        "prediction_point_count": int(len(part_ids)),
        "num_predicted_parts": int(len(unique_parts)),
        "predicted_part_ids": unique_parts.tolist(),
        "motion_hierarchy": hierarchy_array(prediction).tolist(),
        "revolute_part_ids": [
            int(part_id)
            for part_id in unique_parts
            if prediction["is_part_revolute"][part_id]
        ],
        "prismatic_part_ids": [
            int(part_id)
            for part_id in unique_parts
            if prediction["is_part_prismatic"][part_id]
        ],
        "source_metadata": jsonable_source_metadata(source_metadata),
        "transform": dict(transform_metadata),
        "canonical_postprocess": bool(canonical),
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as output:
        json.dump(summary, output, indent=2)


def infer_single_point_cloud(
    input_path: Path,
    output_dir: Path,
    model: torch.nn.Module,
    partfield_model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    print(f"Loading point cloud from {input_path}")
    original_points, normals, source_metadata = load_point_cloud(input_path)
    points, normals, transform_metadata = prepare_point_cloud(
        original_points,
        normals,
        source_metadata,
        args.up_dir,
        args.normalization,
        args.normal_neighbors,
    )
    print(f"Running inference directly on {len(points)} points")
    predictions = predict_point_cloud(
        model,
        partfield_model,
        points,
        normals,
        device,
        args.min_part_confidence,
    )

    for hypothesis_index, prediction in enumerate(predictions):
        if args.canonical:
            prediction = transform_canonical_prediction_to_global(
                prediction,
                points,
            )
        hypothesis_dir = (
            output_dir
            if len(predictions) == 1
            else output_dir / f"hypothesis_{hypothesis_index:02d}"
        )
        save_prediction(
            hypothesis_dir,
            original_points,
            points,
            normals,
            prediction,
            input_path,
            source_metadata,
            transform_metadata,
            args.canonical,
        )
        show_prediction(
            points,
            normals,
            prediction,
            source_metadata,
            transform_metadata,
            window_name=f"Particulate: {input_path.name}",
            axis_radius=args.axis_radius,
            axis_tip_radius=args.axis_tip_radius,
            ring_radius=args.ring_radius,
            ring_tube_radius=args.ring_tube_radius,
            origin_radius=args.origin_radius,
        )
    print(f"Saved numeric prediction to {output_dir}")


def expand_inputs(pattern: str) -> list[Path]:
    matches = sorted(Path(path).resolve() for path in glob.glob(pattern))
    if not matches:
        path = Path(pattern).expanduser().resolve()
        if path.exists():
            matches = [path]
    if not matches:
        raise FileNotFoundError(f"No point clouds matched '{pattern}'")
    return matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_pointcloud",
        required=True,
        help="Input .npz/.npy/.ply/.pcd/.xyz/.txt path or glob",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=REPOSITORY_ROOT / "inference_outputs/pointcloud",
    )
    parser.add_argument(
        "--model_config",
        type=Path,
        default=REPOSITORY_ROOT / "configs/particulate-B.yaml",
    )
    parser.add_argument(
        "--ckpt_path",
        type=Path,
        default=None,
        help="Raw model weights or a resumable training checkpoint",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="Torch device, for example cuda, cuda:1, or cpu",
    )
    parser.add_argument(
        "--up_dir",
        default="Z",
        choices=("X", "Y", "Z", "-X", "-Y", "-Z"),
        help="Up direction of the supplied point cloud",
    )
    parser.add_argument(
        "--normalization",
        choices=("auto", "normalize", "none"),
        default="auto",
        help=(
            "auto keeps generated NPZ points unchanged and normalizes other "
            "clouds to a unit longest side"
        ),
    )
    parser.add_argument("--normal_neighbors", type=int, default=30)
    parser.add_argument("--min_part_confidence", type=float, default=0.0)
    parser.add_argument("--axis_radius", type=float, default=0.01)
    parser.add_argument("--axis_tip_radius", type=float, default=0.018)
    parser.add_argument("--ring_radius", type=float, default=0.03)
    parser.add_argument("--ring_tube_radius", type=float, default=0.006)
    parser.add_argument("--origin_radius", type=float, default=0.008)
    parser.add_argument(
        "--canonical",
        action="store_true",
        help=(
            "Use for checkpoints trained with train_canonical.py; transforms "
            "local PCA-frame motion predictions to global coordinates."
        ),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.normal_neighbors < 3:
        raise ValueError("--normal_neighbors must be at least 3")
    size_arguments = {
        "--axis_radius": args.axis_radius,
        "--axis_tip_radius": args.axis_tip_radius,
        "--ring_radius": args.ring_radius,
        "--ring_tube_radius": args.ring_tube_radius,
        "--origin_radius": args.origin_radius,
    }
    for name, value in size_arguments.items():
        if value <= 0:
            raise ValueError(f"{name} must be positive")

    device = torch.device(args.device)
    if device.type != "cuda":
        raise RuntimeError("PartField point-cloud inference currently requires CUDA")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    args.model_config = args.model_config.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    checkpoint_path = resolve_model_checkpoint(args.ckpt_path)

    print(f"Loading model config from {args.model_config}")
    model = build_model(args.model_config)
    print(f"Loading model weights from {checkpoint_path}")
    load_model_weights(model, checkpoint_path)
    model.to(device).eval()

    ensure_partfield_checkpoint()
    from partfield_utils import get_partfield_model

    partfield_model = get_partfield_model(device=str(device))
    partfield_model.requires_grad_(False)
    partfield_model.eval()

    input_paths = expand_inputs(args.input_pointcloud)
    multiple_inputs = len(input_paths) > 1
    for input_path in tqdm(input_paths, desc="Processing point clouds"):
        output_dir = (
            args.output_dir / input_path.stem
            if multiple_inputs
            else args.output_dir
        )
        infer_single_point_cloud(
            input_path,
            output_dir,
            model,
            partfield_model,
            device,
            args,
        )


if __name__ == "__main__":
    main()
