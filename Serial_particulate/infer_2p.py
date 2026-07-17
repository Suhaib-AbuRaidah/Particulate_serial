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
from scipy.spatial import cKDTree
from tqdm import tqdm
from yacs.config import CfgNode

from particulate.articulation_utils import plucker_to_axis_point
from particulate.models_2p import PAT_B, PAT_L, PAT_S, PAT_XL


torch.serialization.add_safe_globals([CfgNode])
torch.manual_seed(42)

MODEL_BUILDERS = {
    "S": PAT_S,
    "B": PAT_B,
    "L": PAT_L,
    "XL": PAT_XL,
}

# Bold, saturated, high-contrast qualitative palette. The first entries are the
# most widely separated in hue so objects with few parts read clearly; all are
# kept vivid (no pastel tints) for strong contrast on the point cloud.
PART_COLORS = np.asarray(
    [
        [255, 120, 0],    # red
        [0, 255, 0],    # blue
        [0, 0, 255],    # green
        [255, 255, 0],   # orange
        [255, 0, 255],   # purple
        [0, 255, 255],   # cyan
        [240, 50, 180],   # magenta
        [235, 200, 20],   # gold
        [0, 110, 110],    # teal
        [150, 85, 40],    # brown
        [20, 40, 140],    # navy
        [140, 20, 40],    # maroon
        [110, 120, 20],   # olive
        [60, 200, 120],   # spring green
        [255, 0, 0],    # indigo
        [110, 110, 120],  # slate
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


def apply_prepared_transform(
    points: np.ndarray,
    normals: Optional[np.ndarray],
    transform_metadata: Mapping[str, Any],
    normal_neighbors: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply an already-computed pose-1 transform to the second pose.

    Reuses pose 1's rotation and normalization center/scale so both poses land
    in a single consistent frame (the cross-pose attention compares them
    directly, so their scale must match).
    """
    rotation = np.asarray(transform_metadata["rotation_to_z_up"], dtype=np.float32)
    transformed_points = points @ rotation.T
    if normals is None:
        print("Second pose has no normals; estimating them from neighbors.")
        transformed_normals = estimate_normals(transformed_points, normal_neighbors)
    else:
        transformed_normals = normals @ rotation.T
    transformed_normals = normalize_normals(transformed_normals)

    center = np.asarray(
        transform_metadata["applied_normalization_center"],
        dtype=np.float32,
    )
    scale = float(transform_metadata["applied_normalization_scale"])
    transformed_points = (transformed_points - center) * scale
    return (
        transformed_points.astype(np.float32),
        transformed_normals.astype(np.float32),
    )


def load_two_pose_npz(
    path: Path,
    pose_keys: tuple[str, str],
) -> tuple[np.ndarray, Optional[np.ndarray], np.ndarray, Optional[np.ndarray], Dict[str, Any]]:
    """Load both poses from a single two-pose ``.npz`` (dataset format).

    Returns ``(points1, normals1, points2, normals2, metadata)`` where pose 1
    (``pose_keys[0]``) is the reference pose that carries the ground-truth
    metadata used for visualization overlays.
    """
    ref, ctx = str(pose_keys[0]), str(pose_keys[1])
    with np.load(path, allow_pickle=False) as archive:
        def load_pose(suffix: str) -> tuple[np.ndarray, Optional[np.ndarray]]:
            points_key = f"points_{suffix}"
            if points_key not in archive:
                raise KeyError(
                    f"{path}: expected '{points_key}' for two-pose inference. "
                    "Provide --input_pointcloud2 to supply the second pose "
                    "from a separate file."
                )
            pose_points = np.asarray(archive[points_key], dtype=np.float32)
            normals_key = f"normals_{suffix}"
            pose_normals = (
                np.asarray(archive[normals_key], dtype=np.float32)
                if normals_key in archive
                else None
            )
            return pose_points, pose_normals

        points1, normals1 = load_pose(ref)
        points2, normals2 = load_pose(ctx)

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
                str(archive["object_path"]) if "object_path" in archive else ""
            ),
        }
        # Ground truth is defined in the reference pose only.
        if f"link_axes_plucker_{ref}" in archive:
            metadata["gt_link_axes_plucker"] = np.asarray(
                archive[f"link_axes_plucker_{ref}"], dtype=np.float32
            )
        if f"part_ids_{ref}" in archive:
            metadata["gt_part_ids"] = np.asarray(
                archive[f"part_ids_{ref}"], dtype=np.int64
            )
        elif f"point_to_bone_{ref}" in archive:
            metadata["gt_part_ids"] = np.asarray(
                archive[f"point_to_bone_{ref}"], dtype=np.int64
            )

        # Per-point GT labels for the context pose, so the second pose can be
        # colored by the same part segmentation when overlaid on pose 1.
        if f"part_ids_{ctx}" in archive:
            metadata["gt_part_ids_ctx"] = np.asarray(
                archive[f"part_ids_{ctx}"], dtype=np.int64
            )
        elif f"point_to_bone_{ctx}" in archive:
            metadata["gt_part_ids_ctx"] = np.asarray(
                archive[f"point_to_bone_{ctx}"], dtype=np.int64
            )

        # Posed visual meshes for both poses (used by --geometry mesh). Only the
        # per-visual transform is pose-specific; the geometry definitions are
        # shared, so pose 2 reuses them with ``mesh_visual_transform_{ctx}``.
        for tag, suffix in (("mesh_visuals", ref), ("mesh_visuals_ctx", ctx)):
            transform_key = f"mesh_visual_transform_{suffix}"
            if "mesh_visual_part" in archive and transform_key in archive:
                metadata[tag] = {
                    "transform": np.asarray(archive[transform_key], dtype=np.float64),
                    "part": np.asarray(archive["mesh_visual_part"], dtype=np.int64),
                    "geom_type": np.asarray(archive["mesh_visual_geom_type"], dtype=np.int64),
                    "is_mesh": np.asarray(archive["mesh_visual_is_mesh"], dtype=np.bool_),
                    "scale": np.asarray(archive["mesh_visual_scale"], dtype=np.float64),
                    "dims": np.asarray(archive["mesh_visual_dims"], dtype=np.float64),
                    "file": [str(f) for f in archive["mesh_visual_file"]],
                    "normalization_center": (
                        np.asarray(archive["normalization_center"], dtype=np.float64)
                        if "normalization_center" in archive
                        else np.zeros(3, dtype=np.float64)
                    ),
                    "normalization_scale": (
                        float(archive["normalization_scale"])
                        if "normalization_scale" in archive
                        else 1.0
                    ),
                    "sample_path": str(path),
                }
    return points1, normals1, points2, normals2, metadata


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
    points2: np.ndarray,
    normals2: np.ndarray,
    device: torch.device,
    min_part_confidence: float,
) -> list[Dict[str, Any]]:
    """Infer directly on every supplied point, fusing the two poses.

    Pose 1 (``points``/``normals``) is the reference; predictions are returned
    in its frame. Pose 2 (``points2``/``normals2``) supplies cross-pose context.
    """

    from partfield_utils import obtain_partfield_feats

    points_tensor = torch.from_numpy(points).to(device).unsqueeze(0)
    normals_tensor = torch.from_numpy(normals).to(device).unsqueeze(0)
    points2_tensor = torch.from_numpy(points2).to(device).unsqueeze(0)
    normals2_tensor = torch.from_numpy(normals2).to(device).unsqueeze(0)

    features = obtain_partfield_feats(
        partfield_model,
        points_tensor,
        points_tensor,
    )
    features2 = obtain_partfield_feats(
        partfield_model,
        points2_tensor,
        points2_tensor,
    )
    return model.infer(
        xyz=points_tensor,
        feats=features,
        xyz2=points2_tensor,
        feats2=features2,
        normals=normals_tensor,
        normals2=normals2_tensor,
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
        if key in {"gt_link_axes_plucker", "gt_part_ids", "mesh_visuals"}:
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


UNMATCHED_COLOR = np.asarray([130, 130, 130], dtype=np.uint8)


def matched_prediction_color_lut(
    pred_part_ids: np.ndarray,
    gt_part_ids: np.ndarray,
) -> np.ndarray:
    """LUT mapping each predicted part id -> color, aligned to GT colors by IoU.

    A predicted part matched to GT part ``g`` gets ``PART_COLORS[g]`` so the same
    physical part shares a color across the two views. Unmatched predicted parts
    (no GT overlap / extra parts) get distinct spare palette colors, falling back
    to a neutral gray once the palette is exhausted, so they read as "no match".
    """
    pred_ids = np.unique(pred_part_ids)
    max_id = int(pred_ids.max()) + 1 if len(pred_ids) else 1
    lut = np.tile(UNMATCHED_COLOR, (max_id, 1))

    mapping = match_predicted_parts_to_gt_parts(pred_part_ids, gt_part_ids)
    used_palette = {mapping[p] % len(PART_COLORS) for p in mapping}
    spare = iter(i for i in range(len(PART_COLORS)) if i not in used_palette)

    for pred_id in pred_ids:
        pid = int(pred_id)
        if pid in mapping:
            lut[pid] = PART_COLORS[mapping[pid] % len(PART_COLORS)]
        else:
            spare_index = next(spare, None)
            lut[pid] = (
                PART_COLORS[spare_index]
                if spare_index is not None
                else UNMATCHED_COLOR
            )
    return lut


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


def resolve_mesh_path(raw_path: str, sample_path: Path) -> Optional[Path]:
    """Resolve a stored (possibly stale absolute) mesh path to a local file.

    Falls back to remapping the original path into the dataset's local
    ``staging/`` tree next to the sample when the absolute path is missing.
    """
    if not raw_path:
        return None
    candidate = Path(raw_path)
    if candidate.exists():
        return candidate
    parts = candidate.parts
    if "staging" in parts:
        idx = parts.index("staging")
        tail = Path(*parts[idx + 1:])
        local = sample_path.parent.parent / "staging" / tail
        if local.exists():
            return local
    return None


def load_visual_geometry(
    geom_type: int,
    is_mesh: bool,
    dims: np.ndarray,
    scale: np.ndarray,
    mesh_file: str,
    sample_path: Path,
) -> tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Return (vertices, faces) of one visual in its local (pre-pose) frame.

    Mirrors the generator's PyBullet ``getVisualShapeData`` reconstruction:
    box (dims = full side lengths, centered), cylinder (radius=dims[1],
    height=dims[0], axis Z), sphere (radius=dims[0]), and mesh (.obj scaled
    by ``scale``).
    """
    import open3d as o3d

    dims = np.abs(np.asarray(dims, dtype=np.float64))
    scale = np.asarray(scale, dtype=np.float64)

    if is_mesh and mesh_file:
        path = resolve_mesh_path(mesh_file, sample_path)
        if path is None:
            print(f"  mesh file not found, skipping visual: {mesh_file}")
            return None, None
        mesh = o3d.io.read_triangle_mesh(str(path))
        vertices = np.asarray(mesh.vertices, dtype=np.float64) * scale
        faces = np.asarray(mesh.triangles, dtype=np.int64)
        return vertices, faces

    if geom_type == 3:  # GEOM_BOX (full extents, centered on origin)
        mesh = o3d.geometry.TriangleMesh.create_box(
            width=max(dims[0], 1e-9),
            height=max(dims[1], 1e-9),
            depth=max(dims[2], 1e-9),
        )
        vertices = np.asarray(mesh.vertices, dtype=np.float64) - 0.5 * dims
        return vertices, np.asarray(mesh.triangles, dtype=np.int64)
    if geom_type == 4:  # GEOM_CYLINDER (radius=dims[1], height=dims[0], axis Z)
        mesh = o3d.geometry.TriangleMesh.create_cylinder(
            radius=max(dims[1], 1e-9), height=max(dims[0], 1e-9)
        )
        return (
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.triangles, dtype=np.int64),
        )
    if geom_type == 2:  # GEOM_SPHERE
        mesh = o3d.geometry.TriangleMesh.create_sphere(radius=max(dims[0], 1e-9))
        return (
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.triangles, dtype=np.int64),
        )

    # Fallback: treat unknown primitives as a box from the reported dimensions.
    mesh = o3d.geometry.TriangleMesh.create_box(
        width=max(dims[0], 1e-9),
        height=max(dims[1], 1e-9),
        depth=max(dims[2], 1e-9),
    )
    return (
        np.asarray(mesh.vertices, dtype=np.float64) - 0.5 * dims,
        np.asarray(mesh.triangles, dtype=np.int64),
    )


def assemble_posed_mesh(
    mesh_visuals: Mapping[str, Any],
    transform_metadata: Mapping[str, Any],
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Reconstruct every visual into one mesh in the visualization frame.

    Each visual is posed by its 4x4 transform, mapped to the normalized frame
    via the sample's ``normalization_center``/``scale``, then through the same
    prepare transform as the point cloud. Returns
    ``(vertices, faces, vertex_part_ids)`` or None if nothing could be loaded.
    """
    transforms = mesh_visuals["transform"]
    parts = mesh_visuals["part"]
    geom_types = mesh_visuals["geom_type"]
    is_mesh = mesh_visuals["is_mesh"]
    scales = mesh_visuals["scale"]
    dims = mesh_visuals["dims"]
    files = mesh_visuals["file"]
    center = np.asarray(mesh_visuals["normalization_center"], dtype=np.float64)
    norm_scale = float(mesh_visuals["normalization_scale"])
    sample_path = Path(mesh_visuals["sample_path"])

    all_vertices: list[np.ndarray] = []
    all_faces: list[np.ndarray] = []
    all_parts: list[np.ndarray] = []
    offset = 0
    for i in range(len(parts)):
        vertices, faces = load_visual_geometry(
            int(geom_types[i]),
            bool(is_mesh[i]),
            dims[i],
            scales[i],
            files[i],
            sample_path,
        )
        if vertices is None or faces is None or len(vertices) == 0 or len(faces) == 0:
            continue
        transform = np.asarray(transforms[i], dtype=np.float64)
        vertices = vertices @ transform[:3, :3].T + transform[:3, 3]  # -> world
        vertices = (vertices - center) * norm_scale                   # -> normalized
        vertices = transform_point_to_visualization(vertices, transform_metadata)
        all_vertices.append(vertices)
        all_faces.append(faces + offset)
        all_parts.append(np.full(len(vertices), int(parts[i]), dtype=np.int64))
        offset += len(vertices)

    if not all_vertices:
        return None
    return (
        np.concatenate(all_vertices, axis=0),
        np.concatenate(all_faces, axis=0),
        np.concatenate(all_parts, axis=0),
    )


def make_colored_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    vertex_colors: np.ndarray,
) -> Any:
    """Build an Open3D mesh with per-vertex colors."""
    import open3d as o3d

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices.astype(np.float64))
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.vertex_colors = o3d.utility.Vector3dVector(
        np.clip(vertex_colors, 0.0, 1.0).astype(np.float64)
    )
    mesh.compute_vertex_normals()
    return mesh


def create_prediction_geometries(
    points: np.ndarray,
    normals: np.ndarray,
    prediction: Mapping[str, Any],
    axis_radius: float,
    axis_tip_radius: float,
    ring_radius: float,
    ring_tube_radius: float,
    origin_radius: float,
    posed_mesh: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    part_color_lut: Optional[np.ndarray] = None,
) -> list[Any]:
    """Cloud/mesh colored by PREDICTED segmentation, with solid predicted axes.

    ``part_color_lut`` (predicted-id -> RGB) overrides the default palette so
    colors can be matched to the ground truth; when None, each part uses its
    own palette color.
    """

    import open3d as o3d

    def color_for(pid: int) -> np.ndarray:
        if part_color_lut is not None and pid < len(part_color_lut):
            return part_color_lut[pid]
        return PART_COLORS[pid % len(PART_COLORS)]

    part_ids = np.asarray(prediction["part_ids"])
    if posed_mesh is not None:
        # Project per-point predictions onto mesh vertices (nearest point).
        vertices, faces, _ = posed_mesh
        _, nearest = cKDTree(points).query(vertices)
        vertex_part = part_ids[nearest]
        if part_color_lut is not None:
            colors = part_color_lut[vertex_part].astype(np.float64) / 255.0
        else:
            colors = PART_COLORS[vertex_part % len(PART_COLORS)].astype(np.float64) / 255.0
        geometries: list[Any] = [make_colored_mesh(vertices, faces, colors)]
    else:
        if part_color_lut is not None:
            point_colors = part_color_lut[part_ids].astype(np.float64) / 255.0
        else:
            point_colors = PART_COLORS[part_ids % len(PART_COLORS)].astype(np.float64) / 255.0
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        point_cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
        point_cloud.colors = o3d.utility.Vector3dVector(point_colors)
        geometries = [point_cloud]

    for part_id in np.unique(part_ids):
        part_points = points[part_ids == part_id]
        color = color_for(int(part_id))
        is_revolute = bool(prediction["is_part_revolute"][part_id])
        if is_revolute:
            axis, origin = plucker_to_axis_point(
                prediction["revolute_plucker"][part_id]
            )
        elif bool(prediction["is_part_prismatic"][part_id]):
            axis = prediction["prismatic_axis"][part_id]
            origin = part_points.mean(axis=0)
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
        # Solid arrow marks the predicted axis.
        geometries.append(
            create_arrow_mesh(start, end, color, axis_radius, axis_tip_radius)
        )
        geometries.append(create_origin_mesh(origin, origin_radius))
        if is_revolute:
            geometries.extend(
                [
                    create_ring_mesh(start, axis, color, ring_radius, ring_tube_radius),
                    create_ring_mesh(end, axis, color, ring_radius, ring_tube_radius),
                ]
            )

    return geometries


def create_ground_truth_geometries(
    points: np.ndarray,
    normals: np.ndarray,
    source_metadata: Mapping[str, Any],
    transform_metadata: Mapping[str, Any],
    axis_radius: float,
    ring_radius: float,
    ring_tube_radius: float,
    origin_radius: float,
    posed_mesh: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> list[Any]:
    """Cloud/mesh colored by GROUND-TRUTH segmentation, with dashed GT axes."""

    import open3d as o3d

    raw_gt = source_metadata.get("gt_part_ids")
    gt_part_ids = (
        np.asarray(raw_gt)
        if raw_gt is not None and len(raw_gt) == len(points)
        else None
    )

    if posed_mesh is not None:
        # Meshes carry their exact GT part id per visual -> exact coloring.
        vertices, faces, vertex_part = posed_mesh
        colors = PART_COLORS[vertex_part % len(PART_COLORS)].astype(np.float64) / 255.0
        geometries: list[Any] = [make_colored_mesh(vertices, faces, colors)]
    else:
        point_cloud = o3d.geometry.PointCloud()
        point_cloud.points = o3d.utility.Vector3dVector(points.astype(np.float64))
        point_cloud.normals = o3d.utility.Vector3dVector(normals.astype(np.float64))
        if gt_part_ids is not None:
            gt_colors = PART_COLORS[gt_part_ids % len(PART_COLORS)].astype(np.float64) / 255.0
        else:
            gt_colors = np.tile(np.asarray([0.6, 0.6, 0.6]), (len(points), 1))
        point_cloud.colors = o3d.utility.Vector3dVector(gt_colors)
        geometries = [point_cloud]

    if gt_part_ids is None:
        return geometries

    for part_id in np.unique(gt_part_ids):
        gt_axis = ground_truth_axis_for_part(
            int(part_id),
            source_metadata,
            transform_metadata,
        )
        if gt_axis is None:
            continue
        kind, direction, origin = gt_axis
        axis_norm = np.linalg.norm(direction)
        if not np.isfinite(axis_norm) or axis_norm < 1e-8:
            continue
        direction = direction / axis_norm
        part_points = points[gt_part_ids == part_id]
        if len(part_points) == 0:
            continue
        if kind == "prismatic":
            origin = part_points.mean(axis=0)
        projected = (part_points - origin) @ direction
        extent = max(float(np.ptp(projected)) * 0.2, 0.1)
        start = origin + (float(projected.min()) - extent) * direction
        end = origin + (float(projected.max()) + extent) * direction
        color = PART_COLORS[part_id % len(PART_COLORS)]
        # Dashed axis marks the ground-truth joint.
        geometries.extend(
            create_dashed_axis_meshes(start, end, color, axis_radius * 0.7)
        )
        geometries.append(create_origin_mesh(origin, origin_radius))
        if kind == "revolute":
            geometries.extend(
                [
                    create_ring_mesh(start, direction, color, ring_radius, ring_tube_radius),
                    create_ring_mesh(end, direction, color, ring_radius, ring_tube_radius),
                ]
            )

    return geometries


def create_second_pose_geometries(
    points2: np.ndarray,
    normals2: np.ndarray,
    gt_part_ids_ctx: Optional[np.ndarray],
    posed_mesh_ctx: Optional[tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    lighten: float = 0.55,
) -> list[Any]:
    """Overlay geometry for the second pose, drawn as a pale "ghost".

    Rendered in lightened part colors so it reads as a faint copy of pose 2 laid
    over the solid pose 1, exposing how each part swept between the two poses
    relative to the ground-truth axis. Uses a posed mesh when available (to match
    ``--geometry mesh``), otherwise a point cloud (``--geometry points``). Colors
    follow the same GT part segmentation so a part keeps its hue across poses.
    """
    import open3d as o3d

    if posed_mesh_ctx is not None:
        vertices, faces, vertex_part = posed_mesh_ctx
        base = PART_COLORS[vertex_part % len(PART_COLORS)].astype(np.float64)
        colors = np.clip(base + (255.0 - base) * lighten, 0.0, 255.0) / 255.0
        return [make_colored_mesh(vertices, faces, colors)]

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(points2.astype(np.float64))
    cloud.normals = o3d.utility.Vector3dVector(normals2.astype(np.float64))
    if gt_part_ids_ctx is not None and len(gt_part_ids_ctx) == len(points2):
        base = PART_COLORS[np.asarray(gt_part_ids_ctx) % len(PART_COLORS)].astype(np.float64)
        colors = np.clip(base + (255.0 - base) * lighten, 0.0, 255.0) / 255.0
    else:
        colors = np.tile(np.asarray([0.72, 0.72, 0.72]), (len(points2), 1))
    cloud.colors = o3d.utility.Vector3dVector(colors)
    return [cloud]


def translate_geometries(geometries: list[Any], offset: np.ndarray) -> list[Any]:
    """Translate every Open3D geometry in-place by ``offset``."""
    offset = np.asarray(offset, dtype=np.float64)
    for geometry in geometries:
        geometry.translate(offset)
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
    geometry: str = "points",
    match_colors: bool = True,
    points2: Optional[np.ndarray] = None,
    normals2: Optional[np.ndarray] = None,
    show_second_pose: bool = True,
) -> None:
    import open3d as o3d

    # Optionally reconstruct the object's actual meshes (shared by both sides).
    posed_mesh = None
    posed_mesh_ctx = None
    if geometry == "mesh":
        mesh_visuals = source_metadata.get("mesh_visuals")
        if mesh_visuals is None:
            print("No mesh visuals for this input; falling back to point clouds.")
        else:
            posed_mesh = assemble_posed_mesh(mesh_visuals, transform_metadata)
            if posed_mesh is None:
                print("Mesh reconstruction empty; falling back to point clouds.")
        # Reconstruct the second pose's meshes so the overlay matches pose 1.
        mesh_visuals_ctx = source_metadata.get("mesh_visuals_ctx")
        if mesh_visuals_ctx is not None:
            posed_mesh_ctx = assemble_posed_mesh(mesh_visuals_ctx, transform_metadata)

    # Match predicted colors to the GT colors (per matched physical part) so the
    # two views are directly comparable. Needs per-point GT labels on the cloud.
    raw_gt = source_metadata.get("gt_part_ids")
    gt_part_ids_aligned = (
        np.asarray(raw_gt)
        if raw_gt is not None and len(raw_gt) == len(points)
        else None
    )
    part_color_lut = None
    if match_colors and gt_part_ids_aligned is not None:
        part_color_lut = matched_prediction_color_lut(
            np.asarray(prediction["part_ids"]), gt_part_ids_aligned
        )

    prediction_geometries = create_prediction_geometries(
        points,
        normals,
        prediction,
        axis_radius,
        axis_tip_radius,
        ring_radius,
        ring_tube_radius,
        origin_radius,
        posed_mesh=posed_mesh,
        part_color_lut=part_color_lut,
    )

    has_ground_truth = (
        source_metadata.get("gt_part_ids") is not None
        or source_metadata.get("gt_link_axes_plucker") is not None
    )
    if not has_ground_truth:
        # Nothing to compare against; show the prediction alone.
        o3d.visualization.draw_geometries(
            prediction_geometries,
            window_name=window_name,
            width=1280,
            height=720,
            mesh_show_back_face=True,
        )
        return

    # Optional middle panel: ground-truth pose 1 with the second pose overlaid as
    # a pale ghost, so the motion between the two poses makes the GT axes clearer.
    motion_geometries = None
    if show_second_pose and points2 is not None and normals2 is not None:
        motion_geometries = create_ground_truth_geometries(
            points,
            normals,
            source_metadata,
            transform_metadata,
            axis_radius,
            ring_radius,
            ring_tube_radius,
            origin_radius,
            posed_mesh=posed_mesh,
        )
        motion_geometries.extend(
            create_second_pose_geometries(
                points2,
                normals2,
                source_metadata.get("gt_part_ids_ctx"),
                posed_mesh_ctx=posed_mesh_ctx,
            )
        )
    else:
        ground_truth_geometries = create_ground_truth_geometries(
        points,
        normals,
        source_metadata,
        transform_metadata,
        axis_radius,
        ring_radius,
        ring_tube_radius,
        origin_radius,
        posed_mesh=posed_mesh,
    )
        
    # Place the panels side by side along X.
    bbox_min = points.min(axis=0)
    bbox_max = points.max(axis=0)
    shift = max(float(bbox_max[0] - bbox_min[0]), 1e-3) * 0.7
    if motion_geometries is None:
        translate_geometries(ground_truth_geometries, (-shift, 0.0, 0.0))
        translate_geometries(prediction_geometries, (shift, 0.0, 0.0))
        o3d.visualization.draw_geometries(
            ground_truth_geometries + prediction_geometries,
            window_name=f"{window_name}  [left: ground truth (dashed) | right: prediction (solid)]",
            width=1600,
            height=800,
            mesh_show_back_face=True,
        )
        translate_geometries(ground_truth_geometries, (shift, 0.0, 0.0))
        translate_geometries(prediction_geometries, (-shift, 0.0, 0.0))
        o3d.visualization.draw_geometries(
            prediction_geometries,
            window_name=f"{window_name}  [left: ground truth (dashed) | right: prediction (solid)]",
            width=1600,
            height=800,
            mesh_show_back_face=True,
        )
        o3d.visualization.draw_geometries(
            ground_truth_geometries,
            window_name=f"{window_name}  [left: ground truth (dashed) | right: prediction (solid)]",
            width=1600,
            height=800,
            mesh_show_back_face=True,
        )
        return

    translate_geometries(prediction_geometries, (3.5 * shift, 0.0, 0.0))
    o3d.visualization.draw_geometries( motion_geometries + prediction_geometries,
        window_name=(
            f"{window_name}  [left: GT pose 1 (dashed) | "
            "center: GT + pose 2 (pale ghost) | right: prediction (solid)]"
        ),
        width=1920,
        height=800,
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
    input_path2: Optional[Path],
    output_dir: Path,
    model: torch.nn.Module,
    partfield_model: torch.nn.Module,
    device: torch.device,
    args: argparse.Namespace,
) -> None:
    if input_path2 is not None:
        # Two separate files: pose 1 and pose 2 supplied independently.
        print(f"Loading pose 1 from {input_path}")
        original_points, normals, source_metadata = load_point_cloud(input_path)
        print(f"Loading pose 2 from {input_path2}")
        original_points2, normals2, _ = load_point_cloud(input_path2)
    else:
        # Single two-pose .npz containing both poses (dataset format).
        print(f"Loading two poses from {input_path}")
        (
            original_points,
            normals,
            original_points2,
            normals2,
            source_metadata,
        ) = load_two_pose_npz(input_path, tuple(args.pose_keys))

    points, normals, transform_metadata = prepare_point_cloud(
        original_points,
        normals,
        source_metadata,
        args.up_dir,
        args.normalization,
        args.normal_neighbors,
    )
    # Pose 2 must share pose 1's frame for the cross-pose attention.
    points2, normals2 = apply_prepared_transform(
        original_points2,
        normals2,
        transform_metadata,
        args.normal_neighbors,
    )
    print(
        f"Running inference on {len(points)} (pose 1) + "
        f"{len(points2)} (pose 2) points"
    )
    predictions = predict_point_cloud(
        model,
        partfield_model,
        points,
        normals,
        points2,
        normals2,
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
        # save_prediction(
        #     hypothesis_dir,
        #     original_points,
        #     points,
        #     normals,
        #     prediction,
        #     input_path,
        #     source_metadata,
        #     transform_metadata,
        #     args.canonical,
        # )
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
            geometry=args.geometry,
            match_colors=args.match_colors,
            points2=points2,
            normals2=normals2,
            show_second_pose=args.show_second_pose,
        )
    print(f"Saved numeric prediction to {output_dir}")


def expand_inputs(pattern: str) -> list[Path]:
    matches = sorted(Path(path).resolve() for path in glob.glob(pattern))
    if not matches:
        path = Path(pattern).expanduser().resolve()
        if path.exists():
            matches = [path]

    # Expand any matched directory into the point-cloud files it contains
    # (checking a nested "samples/" subfolder first, as in the dataset layout).
    expanded: list[Path] = []
    for match in matches:
        if match.is_dir():
            search_root = match / "samples" if (match / "samples").is_dir() else match
            files = sorted(
                child
                for child in search_root.iterdir()
                if child.is_file() and child.suffix.lower() in SUPPORTED_EXTENSIONS
            )
            if not files:
                raise FileNotFoundError(
                    f"No supported point clouds found in directory '{match}'"
                )
            expanded.extend(files)
        else:
            expanded.append(match)

    if not expanded:
        raise FileNotFoundError(f"No point clouds matched '{pattern}'")
    return expanded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input_pointcloud",
        required=True,
        default="data/dataset2_4k_points/test/samples",
        help=(
            "Pose 1 (reference) input. A two-pose .npz containing both poses, "
            "or a single-pose file when --input_pointcloud2 is given. Accepts a "
            ".npz/.npy/.ply/.pcd/.xyz/.txt path or glob."
        ),
    )
    parser.add_argument(
        "--input_pointcloud2",
        default=None,
        help=(
            "Optional pose 2 (context) file. When set, pose 1 and pose 2 are "
            "read from separate files; otherwise both poses are read from the "
            "single two-pose .npz given by --input_pointcloud."
        ),
    )
    parser.add_argument(
        "--pose-keys",
        nargs=2,
        default=("start", "end"),
        metavar=("REF", "CTX"),
        help="Array suffixes for the reference and context poses in a "
        "two-pose .npz (default: start end).",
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
        "--geometry",
        choices=("points", "mesh"),
        default="points",
        help=(
            "Visualize the segmented point cloud (default) or reconstruct and "
            "color the object's actual meshes (loaded from the .npz visual "
            "paths + per-pose transforms)."
        ),
    )
    parser.add_argument(
        "--match-colors",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Recolor predicted parts to match their IoU-matched ground-truth "
            "part color, so the same physical part shares a color across both "
            "views. Unmatched predicted parts get distinct spare colors."
        ),
    )
    parser.add_argument(
        "--show-second-pose",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Add a middle panel overlaying pose 2 (as a pale 'ghost' aligned to "
            "pose 1) on the ground-truth axes, so the motion between the two "
            "poses makes the axes easier to read. Works for both --geometry "
            "points and --geometry mesh."
        ),
    )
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
    input_path2 = (
        Path(args.input_pointcloud2).expanduser().resolve()
        if args.input_pointcloud2 is not None
        else None
    )
    if input_path2 is not None and len(input_paths) > 1:
        raise ValueError(
            "--input_pointcloud2 supplies a single pose-2 file, so "
            "--input_pointcloud must resolve to exactly one pose-1 file"
        )
    multiple_inputs = len(input_paths) > 1
    for input_path in tqdm(input_paths, desc="Processing point clouds"):
        output_dir = (
            args.output_dir / input_path.stem
            if multiple_inputs
            else args.output_dir
        )
        infer_single_point_cloud(
            input_path,
            input_path2,
            output_dir,
            model,
            partfield_model,
            device,
            args,
        )


if __name__ == "__main__":
    main()
