import argparse
import math
from pathlib import Path

from .data import SPLITS, scene_paths
from .engine import evaluate, predict, resolve_device, train


def positive_int(value):
    result = int(value)
    if result <= 0:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return result


def nonnegative_int(value):
    result = int(value)
    if result < 0:
        raise argparse.ArgumentTypeError("expected a nonnegative integer")
    return result


def positive_float(value):
    result = float(value)
    if not math.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError("expected a positive, finite number")
    return result


def probability(value):
    result = float(value)
    if not 0 <= result <= 1:
        raise argparse.ArgumentTypeError("expected a value between 0 and 1")
    return result


def cache_options(parser):
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--split", choices=(*SPLITS, "all"), default="all")
    parser.add_argument("--limit", type=positive_int, help="Maximum number of scenes per split")
    parser.add_argument("--overwrite", action="store_true", help="Recompute existing scene caches")


def cache_paths(args):
    splits = SPLITS if args.split == "all" else (args.split,)
    return [path for split in splits for path in scene_paths(args.data_root, split)[:args.limit]]


def cache_dino(args, device):
    from .image_cache import DinoPatchEncoder, build_image_cache

    paths = cache_paths(args)
    precision = args.encoder_precision
    if precision == "auto":
        precision = "fp16" if device.type == "cuda" else "fp32"
    encoder = DinoPatchEncoder(
        args.dino_model, args.revision, args.image_size, device, precision, args.allow_download,
    )
    build_image_cache(paths, args.output_dir, encoder, args.depth_tolerance, args.view_batch_size, args.overwrite)


def cache_partfield(args, device):
    from .partfield_cache import build_partfield_cache

    paths = cache_paths(args)
    config = args.config or args.source / "configs" / "final" / "demo.yaml"
    build_partfield_cache(paths, args.output_dir, args.source, args.checkpoint, config, device, args.overwrite)


def pack_train(args, device):
    from .packed import build_packed_training

    build_packed_training(args)


def model_options(parser, *, with_dataset=True, with_checkpoint=True):
    parser.add_argument("--partfield-cache", type=Path, required=True)
    parser.add_argument("--image-cache", type=Path, required=True)
    parser.add_argument("--precision", choices=("auto", "fp32", "bf16"), default="auto")
    parser.add_argument("--presence-threshold", type=probability, default=0.5)
    if with_dataset:
        parser.add_argument("--data-root", type=Path, required=True)
        parser.add_argument("--workers", type=nonnegative_int, default=2)
        parser.add_argument("--limit", type=positive_int, help="Maximum number of scenes in the selected split")
    if with_checkpoint:
        parser.add_argument("--checkpoint", type=Path, required=True)


def main(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:<index>")
    parser = argparse.ArgumentParser(description="Multiview articulation on sampled 3D points")
    commands = parser.add_subparsers(required=True)

    dino = commands.add_parser("cache-dino", parents=[common], help="Cache patch grids for the selected four views")
    cache_options(dino)
    dino.add_argument("--dino-model", required=True, help="Local Transformers checkpoint directory or Hugging Face ID")
    dino.add_argument("--revision", help="Hugging Face model revision")
    dino.add_argument("--allow-download", action="store_true", help="Allow fetching model files from the Hub")
    dino.add_argument("--image-size", type=positive_int, default=256)
    dino.add_argument("--depth-tolerance", type=positive_float, default=0.005, help="Visibility depth tolerance in meters")
    dino.add_argument("--view-batch-size", type=positive_int, default=2)
    dino.add_argument("--encoder-precision", choices=("auto", "fp32", "fp16"), default="auto")
    dino.set_defaults(run=cache_dino)

    partfield = commands.add_parser("cache-partfield", parents=[common], help="Precompute PartField features using upstream PartField")
    cache_options(partfield)
    partfield.add_argument("--source", required=True, type=Path, help="Upstream PartField checkout")
    partfield.add_argument("--checkpoint", required=True, type=Path, help="Trusted PartField Lightning checkpoint")
    partfield.add_argument("--config", type=Path, help="Defaults to configs/final/demo.yaml in the checkout")
    partfield.set_defaults(run=cache_partfield)

    packed = commands.add_parser("pack-train", parents=[common], help="Pack the existing training caches into sequential shards")
    packed.add_argument("--data-root", type=Path, required=True)
    packed.add_argument("--partfield-cache", type=Path, required=True)
    packed.add_argument("--image-cache", type=Path, required=True)
    packed.add_argument("--output-dir", type=Path, required=True)
    packed.add_argument("--chunk-size", type=positive_int, default=128)
    packed.add_argument("--workers", type=positive_int, default=4)
    packed.add_argument("--max-chunks", type=positive_int, help="Stop at this many completed chunks")
    packed.add_argument("--prune-source", action="store_true", help="Remove training-only cache files after preserving and verifying their contents")
    packed.set_defaults(run=pack_train)

    trainer = commands.add_parser("train", parents=[common], help="Train the four articulation heads")
    model_options(trainer, with_checkpoint=False)
    trainer.add_argument("--output-dir", type=Path, required=True)
    trainer.add_argument("--epochs", type=positive_int, default=30)
    trainer.add_argument(
        "--batch-size", type=positive_int,
        help="Training scenes per GPU per step (default: 1 on a single GPU, 4 with torchrun)",
    )
    trainer.add_argument("--points", type=nonnegative_int, default=4096, help="Training points per scene, or 0 for all")
    trainer.add_argument("--packed-train", type=Path, help="Use the packed training shards")
    trainer.add_argument(
        "--edge-fraction", type=probability, default=0.25, help="Fraction reserved for sharp regions in packed training",
    )
    trainer.add_argument("--layers", type=positive_int, default=6)
    trainer.add_argument("--queries", type=positive_int, default=16)
    trainer.add_argument("--learning-rate", type=positive_float, default=0.0001)
    trainer.add_argument("--weight-decay", type=positive_float, default=0.01)
    trainer.add_argument("--seed", type=nonnegative_int, default=42)
    trainer.add_argument("--resume", type=Path, help="Restore the model and optimizer from last.pt")
    trainer.add_argument("--log-every", type=positive_int, default=25)
    trainer.add_argument(
        "--val-limit", type=nonnegative_int, default=250,
        help="Number of scenes in the fixed validation subset (default: 250), or 0 for the full split",
    )
    trainer.set_defaults(run=train)

    evaluation = commands.add_parser("evaluate", parents=[common], help="Score predictions against a dataset split")
    model_options(evaluation)
    evaluation.add_argument("--split", choices=("val", "test"), default="test")
    evaluation.add_argument("--output", type=Path, help="Optional JSON report")
    evaluation.add_argument("--predictions-dir", type=Path, help="Save one prediction and metrics .npz per scene")
    evaluation.set_defaults(run=evaluate)

    prediction = commands.add_parser("predict", parents=[common], help="Export 3D point masks and the articulated graph")
    model_options(prediction, with_dataset=False)
    selection = prediction.add_mutually_exclusive_group(required=True)
    selection.add_argument("--scene", type=Path, help="An existing dataset scene .npz")
    selection.add_argument("--index", type=nonnegative_int, help="Zero-based scene index in the sorted split")
    prediction.add_argument("--split", choices=SPLITS, default="test", help="Split for --index (default: test)")
    prediction.add_argument(
        "--data-root", type=Path, default=Path("../data/joint_seg_multiview"),
        help="Dataset root for --index (default: %(default)s)",
    )
    prediction.add_argument("--output", type=Path, help="Optional prediction and metrics .npz")
    prediction.add_argument("--visualize", action="store_true", help="Open interactive Open3D views in sequence")
    prediction.add_argument("--compare-gt", action="store_true", help="Include separate ground-truth views")
    prediction.set_defaults(run=predict)

    args = parser.parse_args(argv)
    try:
        args.run(args, resolve_device(args.device))
    except (ValueError, FileNotFoundError, FloatingPointError, ImportError) as error:
        parser.exit(1, f"Error: {error}\n")
