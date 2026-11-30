"""Dataset utilities for serial-kinematics Particulate training samples."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset
from torch.utils.data._utils.collate import default_collate


POINT_KEYS = {
    "points",
    "normals",
    "part_ids",
    "gt_closest_point_on_axis",
}

PART_TARGET_DIMS = {
    "gt_part_motion_class": (),
    "gt_revolute_plucker": (6,),
    "gt_revolute_range": (2,),
    "gt_prismatic_axis": (3,),
    "gt_prismatic_range": (2,),
}


def discover_sample_paths(root: Path | str) -> List[Path]:
    """Find generated ``.npz`` samples under a split directory."""

    root = Path(root).expanduser().resolve()
    manifest = root / "manifest.txt"
    if manifest.exists():
        paths = [
            (root / line.strip()).resolve()
            for line in manifest.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif (root / "samples").is_dir():
        paths = sorted((root / "samples").glob("*.npz"))
    else:
        paths = sorted(root.glob("*.npz"))

    missing = [path for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Manifest references missing sample: {missing[0]}")
    if not paths:
        raise FileNotFoundError(f"No .npz samples found under {root}")
    return paths


def _sample_indices(
    size: int,
    count: int,
    rng: np.random.Generator,
) -> np.ndarray:
    if count <= 0:
        return np.arange(size, dtype=np.int64)
    if count == size:
        return np.arange(size, dtype=np.int64)
    return rng.choice(
        size,
        size=count,
        replace=count > size,
    ).astype(np.int64)


def _stratified_point_indices(
    part_ids: np.ndarray,
    count: int,
    num_parts: int,
    min_points_per_part: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Sample a fixed-size point subset while retaining every visible part."""

    if count <= 0:
        return np.arange(len(part_ids), dtype=np.int64)
    if count < num_parts:
        raise ValueError(
            f"decoder_points={count} is smaller than num_parts={num_parts}"
        )

    guaranteed = min(min_points_per_part, count // num_parts)
    selected: List[np.ndarray] = []
    for part_id in range(num_parts):
        candidates = np.flatnonzero(part_ids == part_id)
        if len(candidates) == 0:
            raise ValueError(f"Part {part_id} owns no points")
        selected.append(
            rng.choice(
                candidates,
                size=guaranteed,
                replace=len(candidates) < guaranteed,
            )
        )

    selected_indices = np.concatenate(selected).astype(np.int64)
    remaining = count - len(selected_indices)
    if remaining > 0:
        all_indices = np.arange(len(part_ids), dtype=np.int64)
        extra = rng.choice(
            all_indices,
            size=remaining,
            replace=len(all_indices) < remaining,
        )
        selected_indices = np.concatenate([selected_indices, extra])

    rng.shuffle(selected_indices)
    return selected_indices


def _derive_motion_targets(
    link_axes_plucker: np.ndarray,
    link_range: np.ndarray,
) -> Dict[str, np.ndarray]:
    motion_class = (
        np.any(link_axes_plucker[:, 6:9] != 0, axis=-1).astype(np.int8) * 2
        + np.any(link_axes_plucker[:, :3] != 0, axis=-1).astype(np.int8)
    )
    return {
        "gt_part_motion_class": motion_class,
        "gt_revolute_plucker": link_axes_plucker[:, :6],
        "gt_revolute_range": link_range[:, :2],
        "gt_prismatic_axis": link_axes_plucker[:, 6:9],
        "gt_prismatic_range": link_range[:, 2:],
    }


def _closest_points_on_revolute_axes(
    points: np.ndarray,
    part_ids: np.ndarray,
    revolute_plucker: np.ndarray,
    motion_class: np.ndarray,
) -> np.ndarray:
    targets = np.zeros_like(points, dtype=np.float32)
    for part_id in range(len(motion_class)):
        if motion_class[part_id] not in (1, 3):
            continue
        mask = part_ids == part_id
        if not np.any(mask):
            continue
        axis = revolute_plucker[part_id, :3].astype(np.float64)
        axis /= max(np.linalg.norm(axis), 1e-8)
        moment = revolute_plucker[part_id, 3:6]
        origin = np.cross(moment, axis)
        offsets = points[mask] - origin
        targets[mask] = origin + np.outer(offsets @ axis, axis)
    return targets


def _pad_part_array(
    value: np.ndarray,
    max_parts: int,
    trailing_shape: Sequence[int],
) -> np.ndarray:
    output = np.zeros(
        (max_parts, *trailing_shape),
        dtype=value.dtype,
    )
    output[: len(value)] = value
    return output


class ParticulateDataset(Dataset):
    """Load generated point clouds and construct fixed-shape PAT targets."""

    def __init__(
        self,
        root: Path | str,
        encoder_points: int = 10_000,
        decoder_points: int = 2_048,
        max_parts: int = 16,
        min_decoder_points_per_part: int = 64,
        training: bool = False,
        seed: int = 42,
        validate_samples: bool = True,
        feature_key: str = "partfield_features",
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.paths = discover_sample_paths(self.root)
        self.encoder_points = encoder_points
        self.decoder_points = decoder_points
        self.max_parts = max_parts
        self.min_decoder_points_per_part = min_decoder_points_per_part
        self.training = training
        self.seed = seed
        self.validate_samples = validate_samples
        self.feature_key = feature_key

    def __len__(self) -> int:
        return len(self.paths)

    def _rng(self, index: int) -> np.random.Generator:
        if self.training:
            # DataLoader seeds NumPy independently in each worker.
            return np.random.default_rng(np.random.randint(0, 2**32 - 1))
        return np.random.default_rng(self.seed + index)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path = self.paths[index]
        rng = self._rng(index)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}

        points = np.asarray(arrays["points"], dtype=np.float32)
        normals = np.asarray(arrays["normals"], dtype=np.float32)
        part_ids = np.asarray(
            arrays.get("part_ids", arrays.get("point_to_bone")),
            dtype=np.int64,
        )
        num_parts = int(
            arrays.get(
                "num_valid_parts",
                np.asarray(part_ids.max() + 1),
            )
        )

        link_axes_plucker = np.asarray(
            arrays["link_axes_plucker"],
            dtype=np.float32,
        )
        link_range = np.asarray(arrays["link_range"], dtype=np.float32)
        derived_targets = _derive_motion_targets(
            link_axes_plucker,
            link_range,
        )
        targets = {
            key: np.asarray(arrays.get(key, derived), dtype=derived.dtype)
            for key, derived in derived_targets.items()
        }

        if "part_structure_matrix" in arrays:
            structure = np.asarray(
                arrays["part_structure_matrix"],
                dtype=np.bool_,
            )
        else:
            structure = np.zeros((num_parts, num_parts), dtype=np.bool_)
            hierarchy = np.asarray(arrays["bone_structure"], dtype=np.int64)
            if len(hierarchy):
                structure[hierarchy[:, 0], hierarchy[:, 1]] = True

        closest_points = np.asarray(
            arrays.get(
                "gt_closest_point_on_axis",
                _closest_points_on_revolute_axes(
                    points,
                    part_ids,
                    targets["gt_revolute_plucker"],
                    targets["gt_part_motion_class"],
                ),
            ),
            dtype=np.float32,
        )

        if self.validate_samples:
            self._validate(
                path,
                points,
                normals,
                part_ids,
                num_parts,
                structure,
                targets,
                closest_points,
            )

        encoder_indices = _sample_indices(
            len(points),
            self.encoder_points,
            rng,
        )
        decoder_indices = _stratified_point_indices(
            part_ids,
            self.decoder_points,
            num_parts,
            self.min_decoder_points_per_part,
            rng,
        )

        padded_structure = np.zeros(
            (self.max_parts, self.max_parts),
            dtype=np.bool_,
        )
        padded_structure[:num_parts, :num_parts] = structure

        sample: Dict[str, Any] = {
            "encoder_points": torch.from_numpy(points[encoder_indices]),
            "xyz": torch.from_numpy(points[decoder_indices]),
            "normals": torch.from_numpy(normals[decoder_indices]),
            "part_ids": torch.from_numpy(part_ids[decoder_indices]),
            "num_valid_parts": torch.tensor(num_parts, dtype=torch.long),
            "part_structure_matrix": torch.from_numpy(padded_structure),
            "gt_closest_point_on_axis": torch.from_numpy(
                closest_points[decoder_indices]
            ),
            "sample_path": str(path),
            "object_path": str(arrays.get("object_path", "")),
        }

        for key, trailing_shape in PART_TARGET_DIMS.items():
            padded = _pad_part_array(
                targets[key],
                self.max_parts,
                trailing_shape,
            )
            tensor = torch.from_numpy(padded)
            if key == "gt_part_motion_class":
                tensor = tensor.long()
            sample[key] = tensor

        if self.feature_key in arrays:
            features = np.asarray(arrays[self.feature_key], dtype=np.float32)
            if len(features) != len(points):
                raise ValueError(
                    f"{path}: {self.feature_key} has {len(features)} entries "
                    f"for {len(points)} points"
                )
            sample["feats"] = torch.from_numpy(features[decoder_indices])

        return sample

    def _validate(
        self,
        path: Path,
        points: np.ndarray,
        normals: np.ndarray,
        part_ids: np.ndarray,
        num_parts: int,
        structure: np.ndarray,
        targets: Mapping[str, np.ndarray],
        closest_points: np.ndarray,
    ) -> None:
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"{path}: points must have shape (N, 3)")
        if normals.shape != points.shape:
            raise ValueError(f"{path}: normals must match points")
        if part_ids.shape != (len(points),):
            raise ValueError(f"{path}: part_ids must have shape (N,)")
        if closest_points.shape != points.shape:
            raise ValueError(
                f"{path}: gt_closest_point_on_axis must match points"
            )
        if not np.isfinite(points).all() or not np.isfinite(normals).all():
            raise ValueError(f"{path}: points or normals contain non-finite values")
        if not 1 < num_parts <= self.max_parts:
            raise ValueError(
                f"{path}: num_valid_parts={num_parts} exceeds valid range"
            )
        if not np.array_equal(np.unique(part_ids), np.arange(num_parts)):
            raise ValueError(f"{path}: part IDs must be contiguous from zero")
        if structure.shape != (num_parts, num_parts):
            raise ValueError(
                f"{path}: part_structure_matrix has shape {structure.shape}, "
                f"expected {(num_parts, num_parts)}"
            )
        for key, trailing_shape in PART_TARGET_DIMS.items():
            expected_shape = (num_parts, *trailing_shape)
            if targets[key].shape != expected_shape:
                raise ValueError(
                    f"{path}: {key} has shape {targets[key].shape}, "
                    f"expected {expected_shape}"
                )


class ParticulateDataset_2p(Dataset):
    """Two-pose variant of :class:`ParticulateDataset`.

    Loads a serial-kinematics sample that stores two articulation poses in a
    single ``.npz`` (arrays suffixed ``_start`` / ``_end``) and produces point
    clouds for both. The first entry of ``pose_keys`` is the reference/anchor
    pose (pose 1): all labels and motion targets — ``part_ids``,
    ``part_structure_matrix``, plucker axes, ranges and closest points — are
    taken from pose 1 only. The second pose (pose 2) contributes geometry
    (``xyz2`` / ``normals2`` / ``encoder_points2``) that the model fuses in via
    cross-pose attention; it carries no labels of its own.
    """

    def __init__(
        self,
        root: Path | str,
        encoder_points: int = 10_000,
        decoder_points: int = 2_048,
        max_parts: int = 16,
        min_decoder_points_per_part: int = 64,
        training: bool = False,
        seed: int = 42,
        validate_samples: bool = True,
        feature_key: str = "partfield_features",
        pose_keys: Sequence[str] = ("start", "end"),
        include_sample_indices: bool = False,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.paths = discover_sample_paths(self.root)
        self.encoder_points = encoder_points
        self.decoder_points = decoder_points
        self.max_parts = max_parts
        self.min_decoder_points_per_part = min_decoder_points_per_part
        self.training = training
        self.seed = seed
        self.validate_samples = validate_samples
        self.feature_key = feature_key
        self.pose_keys = tuple(pose_keys)
        self.include_sample_indices = include_sample_indices

    def __len__(self) -> int:
        return len(self.paths)

    def _rng(self, index: int) -> np.random.Generator:
        if self.training:
            # DataLoader seeds NumPy independently in each worker.
            return np.random.default_rng(np.random.randint(0, 2**32 - 1))
        return np.random.default_rng(self.seed + index)

    def _load_pose_geometry(
        self,
        arrays: Mapping[str, np.ndarray],
        suffix: str,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        points = np.asarray(arrays[f"points_{suffix}"], dtype=np.float32)
        normals = np.asarray(arrays[f"normals_{suffix}"], dtype=np.float32)
        part_ids = np.asarray(
            arrays.get(
                f"part_ids_{suffix}",
                arrays.get(f"point_to_bone_{suffix}"),
            ),
            dtype=np.int64,
        )
        return points, normals, part_ids

    def _load_reference_targets(
        self,
        arrays: Mapping[str, np.ndarray],
        suffix: str,
    ) -> Dict[str, np.ndarray]:
        derived = _derive_motion_targets(
            np.asarray(arrays[f"link_axes_plucker_{suffix}"], dtype=np.float32),
            np.asarray(arrays[f"link_range_{suffix}"], dtype=np.float32),
        )
        targets = {
            key: np.asarray(arrays.get(f"{key}_{suffix}", value), dtype=value.dtype)
            for key, value in derived.items()
        }

        # Supervise the motion-range heads against the joint's absolute limits
        # rather than the pose-relative range (link_range). `joint_limits` is a
        # single (num_parts, 2) pair per part; route it into the revolute or
        # prismatic slot according to the part's motion type (mirrors how
        # link_range keeps revolute in cols 0-1 and prismatic in cols 2-3).
        limits_key = f"joint_limits_{suffix}"
        if limits_key in arrays:
            joint_limits = np.asarray(arrays[limits_key], dtype=np.float32)
            motion_class = targets["gt_part_motion_class"]
            is_revolute = (motion_class == 1) | (motion_class == 3)
            is_prismatic = (motion_class == 2) | (motion_class == 3)

            revolute_limits = np.zeros_like(joint_limits)
            prismatic_limits = np.zeros_like(joint_limits)
            revolute_limits[is_revolute] = joint_limits[is_revolute]
            prismatic_limits[is_prismatic] = joint_limits[is_prismatic]

            # Prismatic limits are translations (meters); express them in the
            # normalized frame used by the points/axes by scaling with the same
            # per-sample normalization_scale the generator applied to geometry.
            # Revolute limits are angles (radians) -> scale-invariant, unscaled.
            if "normalization_scale" in arrays:
                prismatic_limits = prismatic_limits * np.float32(
                    arrays["normalization_scale"]
                )

            targets["gt_revolute_range"] = revolute_limits
            targets["gt_prismatic_range"] = prismatic_limits

        return targets

    def __getitem__(self, index: int) -> Dict[str, Any]:
        path = self.paths[index]
        rng = self._rng(index)
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}

        pose_keys = arrays.get("pose_keys", np.asarray(self.pose_keys))
        ref = str(pose_keys[0])  # pose 1: reference / anchor pose
        ctx = str(pose_keys[1])  # pose 2: context-only pose

        # Reference pose (pose 1): geometry + all labels and motion targets.
        points, normals, part_ids = self._load_pose_geometry(arrays, ref)
        num_parts = int(
            arrays.get(
                "num_valid_parts",
                np.asarray(part_ids.max() + 1),
            )
        )
        targets = self._load_reference_targets(arrays, ref)

        if "part_structure_matrix" in arrays:
            structure = np.asarray(
                arrays["part_structure_matrix"],
                dtype=np.bool_,
            )
        else:
            structure = np.zeros((num_parts, num_parts), dtype=np.bool_)
            hierarchy = np.asarray(arrays["bone_structure"], dtype=np.int64)
            if len(hierarchy):
                structure[hierarchy[:, 0], hierarchy[:, 1]] = True

        closest_points = np.asarray(
            arrays.get(
                f"gt_closest_point_on_axis_{ref}",
                _closest_points_on_revolute_axes(
                    points,
                    part_ids,
                    targets["gt_revolute_plucker"],
                    targets["gt_part_motion_class"],
                ),
            ),
            dtype=np.float32,
        )

        # Context pose (pose 2): geometry only.
        points2, normals2, part_ids2 = self._load_pose_geometry(arrays, ctx)

        if self.validate_samples:
            self._validate_reference(
                path,
                points,
                normals,
                part_ids,
                num_parts,
                structure,
                targets,
                closest_points,
            )
            self._validate_context(path, points2, normals2, part_ids2, num_parts)

        # Sample both poses independently (no cross-pose point correspondence).
        encoder_indices = _sample_indices(len(points), self.encoder_points, rng)
        encoder_indices2 = _sample_indices(len(points2), self.encoder_points, rng)
        decoder_indices = _stratified_point_indices(
            part_ids,
            self.decoder_points,
            num_parts,
            self.min_decoder_points_per_part,
            rng,
        )
        decoder_indices2 = _stratified_point_indices(
            part_ids2,
            self.decoder_points,
            num_parts,
            self.min_decoder_points_per_part,
            rng,
        )

        padded_structure = np.zeros(
            (self.max_parts, self.max_parts),
            dtype=np.bool_,
        )
        padded_structure[:num_parts, :num_parts] = structure

        sample: Dict[str, Any] = {
            "encoder_points": torch.from_numpy(points[encoder_indices]),
            "encoder_points2": torch.from_numpy(points2[encoder_indices2]),
            "xyz": torch.from_numpy(points[decoder_indices]),
            "xyz2": torch.from_numpy(points2[decoder_indices2]),
            "normals": torch.from_numpy(normals[decoder_indices]),
            "normals2": torch.from_numpy(normals2[decoder_indices2]),
            "part_ids": torch.from_numpy(part_ids[decoder_indices]),
            "num_valid_parts": torch.tensor(num_parts, dtype=torch.long),
            "part_structure_matrix": torch.from_numpy(padded_structure),
            "gt_closest_point_on_axis": torch.from_numpy(
                closest_points[decoder_indices]
            ),
            "sample_path": str(path),
            "object_path": str(arrays.get("object_path", "")),
        }

        if self.include_sample_indices:
            sample.update({
                "encoder_indices": torch.from_numpy(encoder_indices),
                "encoder_indices2": torch.from_numpy(encoder_indices2),
                "decoder_indices": torch.from_numpy(decoder_indices),
                "decoder_indices2": torch.from_numpy(decoder_indices2),
            })

        for key, trailing_shape in PART_TARGET_DIMS.items():
            padded = _pad_part_array(
                targets[key],
                self.max_parts,
                trailing_shape,
            )
            tensor = torch.from_numpy(padded)
            if key == "gt_part_motion_class":
                tensor = tensor.long()
            sample[key] = tensor

        # Optional cached PartField features, one set per pose.
        for out_key, suffix, source_len, indices in (
            ("feats", ref, len(points), decoder_indices),
            ("feats2", ctx, len(points2), decoder_indices2),
        ):
            feature_name = f"{self.feature_key}_{suffix}"
            if feature_name in arrays:
                features = np.asarray(arrays[feature_name], dtype=np.float32)
                if len(features) != source_len:
                    raise ValueError(
                        f"{path}: {feature_name} has {len(features)} entries "
                        f"for {source_len} points"
                    )
                sample[out_key] = torch.from_numpy(features[indices])

        return sample

    def _validate_reference(
        self,
        path: Path,
        points: np.ndarray,
        normals: np.ndarray,
        part_ids: np.ndarray,
        num_parts: int,
        structure: np.ndarray,
        targets: Mapping[str, np.ndarray],
        closest_points: np.ndarray,
    ) -> None:
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"{path}: reference points must have shape (N, 3)")
        if normals.shape != points.shape:
            raise ValueError(f"{path}: reference normals must match points")
        if part_ids.shape != (len(points),):
            raise ValueError(f"{path}: reference part_ids must have shape (N,)")
        if closest_points.shape != points.shape:
            raise ValueError(
                f"{path}: gt_closest_point_on_axis must match reference points"
            )
        if not np.isfinite(points).all() or not np.isfinite(normals).all():
            raise ValueError(
                f"{path}: reference points or normals contain non-finite values"
            )
        if not 1 < num_parts <= self.max_parts:
            raise ValueError(
                f"{path}: num_valid_parts={num_parts} exceeds valid range"
            )
        if not np.array_equal(np.unique(part_ids), np.arange(num_parts)):
            raise ValueError(
                f"{path}: reference part IDs must be contiguous from zero"
            )
        if structure.shape != (num_parts, num_parts):
            raise ValueError(
                f"{path}: part_structure_matrix has shape {structure.shape}, "
                f"expected {(num_parts, num_parts)}"
            )
        for key, trailing_shape in PART_TARGET_DIMS.items():
            expected_shape = (num_parts, *trailing_shape)
            if targets[key].shape != expected_shape:
                raise ValueError(
                    f"{path}: {key} has shape {targets[key].shape}, "
                    f"expected {expected_shape}"
                )

    def _validate_context(
        self,
        path: Path,
        points: np.ndarray,
        normals: np.ndarray,
        part_ids: np.ndarray,
        num_parts: int,
    ) -> None:
        if points.ndim != 2 or points.shape[1] != 3:
            raise ValueError(f"{path}: context points must have shape (N, 3)")
        if normals.shape != points.shape:
            raise ValueError(f"{path}: context normals must match points")
        if part_ids.shape != (len(points),):
            raise ValueError(f"{path}: context part_ids must have shape (N,)")
        if not np.isfinite(points).all() or not np.isfinite(normals).all():
            raise ValueError(
                f"{path}: context points or normals contain non-finite values"
            )
        if not np.array_equal(np.unique(part_ids), np.arange(num_parts)):
            raise ValueError(
                f"{path}: context part IDs must be contiguous from zero"
            )


def collate_particulate_batch(
    samples: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    """Stack tensor fields while retaining path metadata as Python lists."""

    tensor_samples = [
        {
            key: value
            for key, value in sample.items()
            if key not in {"sample_path", "object_path"}
        }
        for sample in samples
    ]
    batch = default_collate(tensor_samples)
    batch["sample_path"] = [sample["sample_path"] for sample in samples]
    batch["object_path"] = [sample["object_path"] for sample in samples]
    return batch
