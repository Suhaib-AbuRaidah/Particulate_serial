import argparse
import sys

import numpy as np
import torch

from .data import PARTFIELD_DIM, cache_path
from .files import atomic_output, ensure_manifest, file_digest


def build_partfield_cache(paths, root, source, checkpoint, config, device, overwrite):
    """Use an explicitly supplied upstream PartField checkout for preprocessing."""
    if device.type != "cuda":
        raise ValueError("The upstream PartField encoder requires CUDA")
    if not (source / "partfield" / "model_trainer_pvcnn_only_demo.py").is_file():
        raise FileNotFoundError(f"PartField model code not found under {source}")
    manifest = {
        "version": 1, "feature_dim": PARTFIELD_DIM,
        "checkpoint_digest": file_digest(checkpoint), "config_digest": file_digest(config),
        "encoder_precision": "bf16" if torch.cuda.is_bf16_supported() else "fp32",
    }
    sys.path.insert(0, str(source.resolve()))
    try:
        from partfield.config import setup
        from partfield.model.PVCNN.encoder_pc import sample_triplane_feat
        from partfield.model_trainer_pvcnn_only_demo import Model
    finally:
        sys.path.pop(0)

    cfg = setup(argparse.Namespace(config_file=str(config), opts=[]), freeze=False)
    model = Model(cfg)
    # The original Lightning checkpoint also contains YACS configuration objects.
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["state_dict"])
    del payload
    model.eval().to(device)
    ensure_manifest(root / "manifest.json", manifest)

    for number, path in enumerate(paths, start=1):
        destination = cache_path(path, root, ".npy")
        with np.load(path, allow_pickle=False) as scene:
            points = scene["mesh_points"]
        if destination.is_file() and not overwrite:
            try:
                existing = np.load(destination, allow_pickle=False, mmap_mode="r")
                if existing.shape == (len(points), PARTFIELD_DIM) and existing.dtype.kind == "f":
                    continue
            except (OSError, ValueError):
                pass
        xyz = torch.as_tensor(points, device=device, dtype=torch.float32)[None]
        low, high = xyz.amin(dim=1, keepdim=True), xyz.amax(dim=1, keepdim=True)
        extent = (high - low).max()
        if not torch.isfinite(extent) or extent <= 0:
            raise ValueError(f"Invalid point cloud in {path}")
        xyz = (xyz - (low + high) * 0.5) * (1.8 / extent)
        with torch.inference_mode(), torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_bf16_supported(),
        ):
            planes = model.triplane_transformer(model.pvcnn(xyz, xyz))
            features = sample_triplane_feat(planes[:, :, 64:], xyz)[0].to(dtype=torch.float16, device="cpu").numpy()
        if features.shape != (len(points), PARTFIELD_DIM) or not np.isfinite(features).all():
            raise ValueError(f"Unexpected PartField output for {path}")
        with atomic_output(destination) as handle:
            np.save(handle, features, allow_pickle=False)
        if number % 50 == 0 or number == len(paths):
            print(f"PartField cache {number}/{len(paths)}", flush=True)
