from pathlib import Path

import numpy as np
import torch
from torch.nn.functional import interpolate

from .data import IMAGE_CACHE_VERSION, cache_path, scene_metadata, selected_views
from .files import atomic_output, ensure_manifest, file_digest, point_digest
from .projection import project_points


class DinoPatchEncoder:
    def __init__(self, checkpoint, revision, image_size, device, precision, allow_download):
        from transformers import AutoModel

        self.device = device
        self.dtype = torch.float16 if precision == "fp16" else torch.float32
        self.model = AutoModel.from_pretrained(
            checkpoint, revision=revision, local_files_only=not allow_download, use_safetensors=True,
        ).eval()
        config = self.model.config
        if config.model_type != "dinov3_vit":
            raise ValueError(f"Expected a DINOv3 ViT checkpoint, got {config.model_type}")
        self.patch_size = int(config.patch_size)
        self.register_tokens = int(config.num_register_tokens)
        self.image_size = image_size
        if image_size <= 0 or image_size % self.patch_size:
            raise ValueError(f"Image size must be a positive multiple of patch size {self.patch_size}")
        self.grid_size = image_size // self.patch_size
        self.width = int(config.hidden_size)
        self.model.to(device=device, dtype=self.dtype)
        self.checkpoint = checkpoint
        self.revision = getattr(config, "_commit_hash", None) or revision
        self.precision = precision
        self.checkpoint_files = None
        path = Path(checkpoint)
        if path.is_dir():
            files = [path / "config.json", *sorted(path.glob("*.safetensors"))]
            self.checkpoint_files = {file.name: file_digest(file) for file in files}

    def manifest(self, depth_tolerance_m):
        return {
            "version": IMAGE_CACHE_VERSION,
            "checkpoint": self.checkpoint,
            "checkpoint_files": self.checkpoint_files,
            "revision": self.revision,
            "feature_dim": self.width,
            "patch_size": self.patch_size,
            "image_size": self.image_size,
            "encoder_precision": self.precision,
            "depth_tolerance_m": depth_tolerance_m,
        }

    @torch.inference_mode()
    def __call__(self, rgb, batch_size):
        result = []
        mean = torch.tensor([0.485, 0.456, 0.406], device=self.device)[None, :, None, None]
        std = torch.tensor([0.229, 0.224, 0.225], device=self.device)[None, :, None, None]
        for start in range(0, len(rgb), batch_size):
            images = torch.from_numpy(rgb[start:start + batch_size]).to(self.device, dtype=torch.float32)
            images = images.permute(0, 3, 1, 2) / 255.0
            images = interpolate(
                images, size=(self.image_size, self.image_size), mode="bilinear", align_corners=False, antialias=True,
            )
            tokens = self.model(pixel_values=((images - mean) / std).to(self.dtype)).last_hidden_state
            patches = tokens[:, 1 + self.register_tokens:]
            patches = patches.reshape(len(images), self.grid_size, self.grid_size, self.width)
            if not torch.isfinite(patches).all():
                raise ValueError("DINOv3 produced non-finite patch features")
            result.append(patches.to(device="cpu", dtype=torch.float16).numpy())
        return np.concatenate(result)


def build_image_cache(paths, root, encoder, depth_tolerance_m, batch_size, overwrite):
    ensure_manifest(root / "manifest.json", encoder.manifest(depth_tolerance_m))
    for number, path in enumerate(paths, start=1):
        destination = cache_path(path, root, ".npz")
        digest = file_digest(path)
        if destination.is_file() and not overwrite:
            try:
                with np.load(destination, allow_pickle=False) as existing:
                    if existing["scene_digest"].item() == digest:
                        continue
            except (OSError, KeyError, ValueError):
                pass
        try:
            with np.load(path, allow_pickle=False) as scene:
                views = selected_views(scene, scene_metadata(scene))
                points = scene["mesh_points"]
                calibration = scene["camera_intrinsic"]
                if calibration.ndim == 3:
                    calibration = calibration[views]
                coordinates, visible = project_points(
                    points, calibration, scene["camera_extrinsic"][views], scene["depth"][views],
                    scene["depth_valid_mask"][views], depth_tolerance_m,
                )
                patches = encoder(np.ascontiguousarray(scene["rgb"][views]), batch_size)
            with atomic_output(destination) as handle:
                np.savez(
                    handle, patch_grids=patches, coordinates=coordinates, visible=visible,
                    view_indices=views, point_digest=point_digest(points), scene_digest=digest,
                )
        except (KeyError, OSError, ValueError) as error:
            raise ValueError(f"{path}: {error}") from error
        if number % 50 == 0 or number == len(paths):
            print(f"Image cache {number}/{len(paths)}", flush=True)
