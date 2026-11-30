import numpy as np


def select_four_views(object_masks: np.ndarray, azimuths: np.ndarray) -> np.ndarray:
    azimuths = np.asarray(azimuths)
    if object_masks.ndim != 3 or azimuths.shape != (len(object_masks),) or len(azimuths) < 4:
        raise ValueError("View selection requires at least four aligned masks and azimuths")
    azimuths = np.mod(azimuths, 360)
    mask_areas = np.count_nonzero(object_masks, axis=(1, 2))
    selected = [int(np.argmax(mask_areas))]
    nearest_distances = np.full(len(azimuths), np.inf)
    for _ in range(1, 4):
        delta = np.abs(azimuths - azimuths[selected[-1]])
        nearest_distances = np.minimum(nearest_distances, np.minimum(delta, 360 - delta))
        nearest_distances[selected] = -1
        selected.append(int(np.argmax(nearest_distances)))
    return np.asarray(selected, dtype=np.int64)


def project_points(points, intrinsics, world_to_camera, depth, valid, tolerance_m):
    """Return pixel coordinates in [0, 1] and a visibility mask for each view."""
    height, width = depth.shape[1:]
    coordinates = np.zeros((len(depth), len(points), 2), dtype=np.float32)
    visible = np.zeros((len(depth), len(points)), dtype=bool)
    for view, (extrinsic, depth_image, valid_image) in enumerate(zip(world_to_camera, depth, valid)):
        camera = points @ extrinsic[:3, :3].T + extrinsic[:3, 3]
        matrix = intrinsics if intrinsics.ndim == 2 else intrinsics[view]
        homogeneous = camera @ matrix.T
        z = camera[:, 2]
        front = np.isfinite(camera).all(axis=1) & (z > 0)
        pixels = np.zeros((len(points), 2), dtype=np.float32)
        pixels[front] = homogeneous[front, :2] / homogeneous[front, 2:3]
        in_bounds = (
            front & (pixels[:, 0] >= -0.5) & (pixels[:, 0] < width - 0.5)
            & (pixels[:, 1] >= -0.5) & (pixels[:, 1] < height - 0.5)
        )
        indices = np.flatnonzero(in_bounds)
        x, y = np.floor(pixels[indices] + 0.5).astype(np.int64).T
        measured = depth_image[y, x]
        agrees = valid_image[y, x] & np.isfinite(measured) & (measured > 0)
        agrees &= np.abs(measured - z[indices]) <= tolerance_m
        indices = indices[agrees]
        coordinates[view, indices] = (pixels[indices] + 0.5) / [width, height]
        visible[view, indices] = True
    return coordinates, visible


def pool_patch_features(grids, coordinates, visible):
    """Bilinearly interpolate the patch grids and average the visible views."""
    _, height, width, channels = grids.shape
    features = np.zeros((visible.shape[1], channels), dtype=np.float32)
    view_count = visible.sum(axis=0)
    for grid, uv, mask in zip(grids, coordinates, visible):
        if not mask.any():
            continue
        x, y = (uv[mask] * np.array([width, height], dtype=np.float32) - 0.5).T
        x = np.clip(x, 0, width - 1)
        y = np.clip(y, 0, height - 1)
        x0 = x.astype(np.int64)
        y0 = y.astype(np.int64)
        x1 = np.minimum(x0 + 1, width - 1)
        y1 = np.minimum(y0 + 1, height - 1)
        wx = (x - x0).astype(np.float32)[:, None]
        wy = (y - y0).astype(np.float32)[:, None]
        top = grid[y0, x0] * (1 - wx) + grid[y0, x1] * wx
        bottom = grid[y1, x0] * (1 - wx) + grid[y1, x1] * wx
        features[mask] += top * (1 - wy) + bottom * wy
    features /= view_count.clip(min=1)[:, None]
    return features, view_count > 0
