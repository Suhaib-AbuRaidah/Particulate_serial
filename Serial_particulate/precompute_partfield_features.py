#!/usr/bin/env python3
"""Precompute PartField features for the two-pose serial-kinematics dataset.

Walks a source dataset directory, computes *per-point* PartField features for
both poses (``start`` / ``end``) of every ``.npz`` sample, and writes an
augmented copy of each file to a mirrored directory tree (default:
``dataset`` -> ``dataset_partfield``). The added arrays are

    partfield_features_start : (N_start, D) features aligned to points_start
    partfield_features_end   : (N_end,   D) features aligned to points_end

so that ``ParticulateDataset_2p`` (with ``feature_key="partfield_features"`` and
``--feature-source cached``) can simply index ``features[decoder_indices]`` at
load time. Non-``.npz`` files (e.g. ``manifest.txt``) are copied verbatim so
that ``discover_sample_paths`` still resolves against the mirrored tree.

Run this ONCE, offline, then train with ``--feature-source cached`` and point
``--train-dir`` / ``--val-dir`` at the ``dataset_partfield`` tree.

Example
-------
    python Serial_particulate/precompute_partfield_features.py \
        --src dataset --dst dataset_partfield --device cuda:1
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from partfield_utils import get_partfield_model, obtain_partfield_feats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--src",
        type=Path,
        default=REPOSITORY_ROOT / "dataset",
        help="Source dataset root (contains train/ val/ test/ .../*.npz).",
    )
    parser.add_argument(
        "--dst",
        type=Path,
        default=None,
        help="Output root. Defaults to '<src>_partfield' alongside the source.",
    )
    parser.add_argument(
        "--device",
        default="cuda",
        help="CUDA device for PartField, e.g. 'cuda:0' or 'cuda:1'.",
    )
    parser.add_argument(
        "--pose-keys",
        nargs="+",
        default=None,
        help="Pose suffixes to process. Default: read each file's 'pose_keys', "
        "falling back to ['start', 'end'].",
    )
    parser.add_argument(
        "--encoder-points",
        type=int,
        default=0,
        help="Points used to build the PartField field. 0 = use ALL points of "
        "the pose (best quality). >0 deterministically subsamples the encoder.",
    )
    parser.add_argument(
        "--decoder-chunk",
        type=int,
        default=0,
        help="Query points per forward when sampling features. 0 = all at once. "
        "Lower this (e.g. 8192) if you hit out-of-memory.",
    )
    parser.add_argument(
        "--feature-dtype",
        choices=("float16", "float32"),
        default="float16",
        help="On-disk dtype for the features. float16 halves disk use and "
        "matches PartField's bf16 compute precision (default).",
    )
    parser.add_argument(
        "--compress",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use np.savez_compressed (smaller, slower) vs np.savez.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute even if the destination file already exists.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Process at most this many .npz files (0 = no limit). For testing.",
    )
    return parser.parse_args()


@torch.no_grad()
def compute_pose_features(
    model,
    points: np.ndarray,
    encoder_points: int,
    decoder_chunk: int,
    device: torch.device,
) -> np.ndarray:
    """Return (N, D) PartField features, one per input point.

    ``points`` are the raw stored coordinates of a single pose; PartField
    normalises internally, so no pre-scaling is applied here (mirrors what the
    training-time extractor feeds the model).
    """
    pts = torch.from_numpy(np.ascontiguousarray(points, dtype=np.float32)).to(device)
    num_points = pts.shape[0]

    # Encoder cloud that builds the feature field (fixed for all query chunks).
    if 0 < encoder_points < num_points:
        # Deterministic, evenly spaced subsample keeps the cache reproducible.
        enc_idx = np.linspace(0, num_points - 1, encoder_points).astype(np.int64)
        enc = pts[torch.from_numpy(enc_idx).to(device)]
    else:
        enc = pts
    enc = enc.unsqueeze(0)  # (1, E, 3)

    step = decoder_chunk if decoder_chunk > 0 else num_points
    feats = []
    for start in range(0, num_points, step):
        dec = pts[start : start + step].unsqueeze(0)  # (1, c, 3)
        out = obtain_partfield_feats(model, enc, dec)  # (1, c, D), bf16
        feats.append(out.squeeze(0).float().cpu())
    return torch.cat(feats, dim=0).numpy()  # (N, D) float32


def process_file(
    model,
    src_path: Path,
    dst_path: Path,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[int, tuple[int, ...] | None]:
    """Augment one .npz with per-pose features. Returns (num_poses, feat_shape)."""
    with np.load(src_path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}

    if args.pose_keys is not None:
        pose_keys = list(args.pose_keys)
    elif "pose_keys" in arrays:
        pose_keys = [str(k) for k in arrays["pose_keys"]]
    else:
        pose_keys = ["start", "end"]

    save_dtype = np.float16 if args.feature_dtype == "float16" else np.float32
    feat_shape: tuple[int, ...] | None = None

    for suffix in pose_keys:
        points_key = f"points_{suffix}"
        if points_key not in arrays:
            raise KeyError(f"{src_path}: missing '{points_key}'")
        features = compute_pose_features(
            model,
            np.asarray(arrays[points_key]),
            args.encoder_points,
            args.decoder_chunk,
            device,
        )
        arrays[f"partfield_features_{suffix}"] = features.astype(save_dtype)
        feat_shape = features.shape

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    saver = np.savez_compressed if args.compress else np.savez
    saver(dst_path, **arrays)
    return len(pose_keys), feat_shape


def main() -> None:
    args = parse_args()
    src_root = args.src.expanduser().resolve()
    if not src_root.is_dir():
        raise NotADirectoryError(f"Source dataset root not found: {src_root}")
    dst_root = (
        args.dst.expanduser().resolve()
        if args.dst is not None
        else src_root.parent / f"{src_root.name}_partfield"
    )
    if dst_root == src_root:
        raise ValueError("Destination must differ from source to avoid overwrite")

    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("PartField feature extraction requires a CUDA device")

    print(f"Loading PartField model on {device} ...", flush=True)
    model = get_partfield_model(device=str(device))
    model.requires_grad_(False)
    model.eval()

    all_paths = sorted(src_root.rglob("*"))
    npz_paths = [p for p in all_paths if p.is_file() and p.suffix == ".npz"]
    other_files = [p for p in all_paths if p.is_file() and p.suffix != ".npz"]
    if args.limit > 0:
        npz_paths = npz_paths[: args.limit]

    print(
        f"Source: {src_root}\nOutput: {dst_root}\n"
        f"{len(npz_paths)} .npz samples, {len(other_files)} other files to copy.",
        flush=True,
    )

    # Mirror non-.npz files verbatim (manifests, metadata, etc.).
    for path in other_files:
        out_path = dst_root / path.relative_to(src_root)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, out_path)

    processed = 0
    skipped = 0
    failed = 0
    started = time.time()
    for index, src_path in enumerate(npz_paths):
        out_path = dst_root / src_path.relative_to(src_root)
        if out_path.exists() and not args.overwrite:
            skipped += 1
            continue
        try:
            num_poses, feat_shape = process_file(model, src_path, out_path, args, device)
        except Exception as error:  # noqa: BLE001 - report and continue
            failed += 1
            print(f"  [FAIL] {src_path.name}: {error}", flush=True)
            continue
        processed += 1
        if processed == 1 or (index + 1) % 25 == 0:
            elapsed = time.time() - started
            rate = processed / max(elapsed, 1e-6)
            print(
                f"  [{index + 1:05d}/{len(npz_paths)}] {src_path.name} "
                f"poses={num_poses} feat={feat_shape} "
                f"({rate:.2f} files/s)",
                flush=True,
            )

    print(
        f"\nDone. processed={processed} skipped={skipped} failed={failed} "
        f"in {time.time() - started:.1f}s\nOutput tree: {dst_root}",
        flush=True,
    )


if __name__ == "__main__":
    main()
