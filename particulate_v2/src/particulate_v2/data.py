import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .files import point_digest
from .projection import pool_patch_features, select_four_views

SPLITS = ("train", "val", "test")
JOINT_TYPES = ("revolute", "prismatic")
PARTFIELD_DIM = 448
IMAGE_CACHE_VERSION = 1
POINT_FIELDS = ("xyz", "normals", "partfield", "image", "visible")


def scene_paths(root: Path, split: str) -> list[Path]:
    paths = sorted(root.glob(f"*/{split}/scenes/*.npz"))
    if not paths:
        raise FileNotFoundError(f"No {split} scenes under {root} (expected category/{split}/scenes/*.npz)")
    return paths


def cache_path(scene: Path, root: Path, suffix: str) -> Path:
    if scene.parent.name != "scenes" or scene.parent.parent.name not in SPLITS:
        raise ValueError(f"Expected a scene path under category/<split>/scenes: {scene}")
    return root / scene.parts[-4] / scene.parts[-3] / f"{scene.stem}{suffix}"


def scene_metadata(scene):
    if scene["schema_version"].item() != 3:
        raise ValueError("Expected joint_seg_multiview schema version 3")
    return json.loads(scene["metadata_json"].item())


def selected_views(scene, metadata) -> np.ndarray:
    camera = metadata["camera"]
    if camera["extrinsic_convention"] != "T_camera_world (world coordinates to camera coordinates)":
        raise ValueError("Expected world-to-camera extrinsics")
    azimuths = np.asarray([view["azimuth_deg"] for view in camera["views"]])
    return select_four_views(scene["object_mask"], azimuths)


def articulation_targets(scene, metadata):
    """Contract fixed edges and map each movable joint mask to its child part."""
    link_indices = scene["link_indices"].tolist()
    link_node = {link: index for index, link in enumerate(link_indices)}
    groups = list(range(len(link_indices)))

    def representative(node):
        while groups[node] != node:
            groups[node] = groups[groups[node]]
            node = groups[node]
        return node

    joints = list(zip(
        scene["joint_indices"].tolist(), scene["joint_types"].tolist(),
        scene["joint_parent_link_indices"].tolist(), scene["joint_child_link_indices"].tolist(),
    ))
    for _, kind, parent, child in joints:
        if kind == 4:
            left = representative(link_node[parent])
            right = representative(link_node[child])
            groups[max(left, right)] = min(left, right)

    roots = [representative(node) for node in range(len(link_indices))]
    group_ids = {group: index for index, group in enumerate(dict.fromkeys(roots))}
    link_part = {link: group_ids[roots[node]] for link, node in link_node.items()}
    count = len(group_ids)
    parents = np.full(count, -1, dtype=np.int64)
    types = np.full(count, -1, dtype=np.int64)
    joint_child = {}
    for joint, kind, parent, child in joints:
        if kind == 4:
            continue
        source, target = link_part[parent], link_part[child]
        if not (0 <= kind < len(JOINT_TYPES)) or source == target or parents[target] != -1:
            raise ValueError(f"Unsupported or inconsistent movable joint {joint}")
        if joint in joint_child:
            raise ValueError(f"Duplicate joint index {joint}")
        parents[target] = source
        types[target] = kind
        joint_child[joint] = target

    if np.count_nonzero(parents == -1) != 1:
        raise ValueError("Expected a single root after fixed links are merged")
    for part in range(count):
        for _ in range(count):
            part = parents[part]
            if part == -1:
                break
        else:
            raise ValueError("The merged articulation graph contains a cycle")

    link_labels = scene["mesh_point_link_labels"]
    parts = np.full(link_labels.shape, -1, dtype=np.int64)
    for link, part in link_part.items():
        parts[link_labels == link] = part
    if np.any(parts < 0) or np.unique(parts).size != count:
        raise ValueError("Mesh labels must cover every rigid part")

    annotations = metadata["joint_segmentation"]
    labels = scene["mesh_point_joint_labels"]
    joint_parts = np.full(labels.shape, -1, dtype=np.int64)
    known = labels == annotations["non_joint_label"]
    annotated = np.zeros(count, dtype=bool)
    for instance in annotations["instances"]:
        joint = instance["joint_index"]
        if joint not in joint_child:
            raise ValueError(f"Joint annotation {joint} has no movable edge")
        child = joint_child[joint]
        mask = labels == instance["label"]
        if np.any(known & mask):
            raise ValueError(f"Duplicate or reserved joint instance label {instance['label']}")
        joint_parts[mask] = child
        annotated[child] |= bool(mask.any())
        known |= mask
    if not known.all():
        raise ValueError("Unrecognized joint label on sampled mesh points")

    return {"parts": parts, "joints": joint_parts, "parents": parents, "types": types, "annotated": annotated}


def sample_indices(target, count: int | None, *, rng=None, edge_scores=None, edge_fraction=0.0) -> np.ndarray:
    parts, joints = target["parts"], target["joints"]
    if count is None or count >= len(parts):
        return np.arange(len(parts), dtype=np.int64)
    if rng is None:
        rng = np.random
    # The few positive points of a small joint should survive subsampling.
    required = [rng.choice(np.flatnonzero(parts == value)) for value in np.unique(parts)]
    required.extend(rng.choice(np.flatnonzero(joints == value)) for value in np.unique(joints))
    required = np.unique(required)
    if len(required) > count:
        raise ValueError(f"{count} sampled points cannot cover all part and joint masks")
    remaining = np.setdiff1d(np.arange(len(parts)), required, assume_unique=True)
    if edge_fraction and edge_scores is not None:
        sharp = remaining[edge_scores[remaining] > 1 - np.cos(np.pi / 6)]
        edge_count = min(int(count * edge_fraction), len(sharp), count - len(required))
        edges = rng.choice(sharp, size=edge_count, replace=False)
        required = np.concatenate([required, edges])
        remaining = np.setdiff1d(remaining, edges, assume_unique=True)
    rest = rng.choice(remaining, size=count - len(required), replace=False)
    return np.sort(np.concatenate([required, rest]))


def image_manifest(root: Path) -> dict:
    with (root / "manifest.json").open() as handle:
        manifest = json.load(handle)
    if manifest["version"] != IMAGE_CACHE_VERSION:
        raise ValueError(f"Unsupported image cache version in {root}")
    return manifest


class SceneDataset(Dataset):
    def __init__(self, paths, partfield_root, image_root, num_points=None, *, supervised=True, include_export_data=False):
        self.paths = list(paths)
        self.partfield_root = partfield_root
        self.image_root = image_root
        self.image_manifest = image_manifest(image_root)
        self.num_points = num_points
        self.supervised = supervised
        self.include_export_data = include_export_data
        for root, suffix in [(partfield_root, ".npy"), (image_root, ".npz")]:
            missing = [path for path in self.paths if not cache_path(path, root, suffix).is_file()]
            if missing:
                first = cache_path(missing[0], root, suffix)
                raise FileNotFoundError(f"{len(missing)} missing feature files under {root}. First missing file: {first}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            return self._load(path)
        except (TypeError, KeyError, OSError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error

    def _load(self, path):
        with np.load(path, allow_pickle=False) as scene:
            points = np.asarray(scene["mesh_points"], dtype=np.float32)
            normals = np.asarray(scene["mesh_normals"], dtype=np.float32)
            metadata = scene_metadata(scene)
            target = articulation_targets(scene, metadata) if self.supervised else None
        if points.ndim != 2 or points.shape[1] != 3 or points.shape != normals.shape:
            raise ValueError("Expected aligned mesh_points and mesh_normals with shape [N, 3]")
        if not np.isfinite(points).all() or not np.isfinite(normals).all():
            raise ValueError("Mesh points and normals must be finite")
        indices = sample_indices(target, self.num_points) if self.supervised else np.arange(len(points))
        low, high = points.min(axis=0), points.max(axis=0)
        extent = (high - low).max()
        if extent <= 0:
            raise ValueError("The sampled points have a degenerate bounding box")
        xyz = (points[indices] - (low + high) * 0.5) / extent

        partfield = np.load(cache_path(path, self.partfield_root, ".npy"), mmap_mode="r", allow_pickle=False)
        if partfield.shape != (len(points), PARTFIELD_DIM) or partfield.dtype.kind != "f":
            raise ValueError(f"Expected PartField features [N, {PARTFIELD_DIM}] in scene point order")
        partfield = np.asarray(partfield[indices], dtype=np.float32)
        with np.load(cache_path(path, self.image_root, ".npz"), allow_pickle=False) as image:
            if image["point_digest"].item() != point_digest(points):
                raise ValueError("The image cache was built for a different point order or scene")
            grids, uv, visibility = image["patch_grids"], image["coordinates"], image["visible"]
            view_indices = image["view_indices"]
        grid_size = self.image_manifest["image_size"] // self.image_manifest["patch_size"]
        channels = self.image_manifest["feature_dim"]
        if grids.shape != (4, grid_size, grid_size, channels):
            raise ValueError("Image patch grids do not match the cache manifest")
        if uv.shape != (4, len(points), 2) or visibility.shape != (4, len(points)):
            raise ValueError("Image projection entries do not match the scene point count")
        if (
            visibility.dtype != bool or view_indices.shape != (4,) or view_indices.dtype.kind not in "iu"
            or np.unique(view_indices).size != 4 or view_indices.min() < 0
            or view_indices.max() >= len(metadata["camera"]["views"])
        ):
            raise ValueError("Invalid four-view cache")
        projected, visible = pool_patch_features(grids, uv[:, indices], visibility[:, indices])
        if not np.isfinite(partfield).all() or not np.isfinite(projected).all():
            raise ValueError("Cached features must be finite")
        sample = {
            "xyz": xyz, "normals": normals[indices], "partfield": partfield,
            "image": projected, "visible": visible, "view_indices": view_indices,
        }
        if target is not None:
            for field in ("parts", "joints"):
                target[field] = target[field][indices]
            sample["target"] = {key: torch.from_numpy(value) for key, value in target.items()}
        if self.include_export_data:
            sample["scene_path"] = path
            sample["mesh_points"] = points[indices]
        elif not self.supervised:
            sample["mesh_points"] = points
        return sample


def collate_scenes(samples):
    batch = {key: torch.from_numpy(np.stack([sample[key] for sample in samples])) for key in POINT_FIELDS}
    if "target" in samples[0]:
        batch["targets"] = [sample["target"] for sample in samples]
    if "scene_path" in samples[0]:
        fields = ("scene_path", "mesh_points", "view_indices", "visible")
        batch["export_data"] = [{field: sample[field] for field in fields} for sample in samples]
    return batch
