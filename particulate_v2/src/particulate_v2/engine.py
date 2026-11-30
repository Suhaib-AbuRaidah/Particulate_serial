import json
import os
from dataclasses import asdict
from random import Random

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from tqdm import tqdm

from .data import (
    JOINT_TYPES, POINT_FIELDS, SceneDataset, articulation_targets, collate_scenes, scene_metadata, scene_paths,
)
from .files import atomic_output
from .model import ArticulationModel, ModelConfig
from .objectives import Metrics, compute_losses, decode

CHECKPOINT_VERSION = 1


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable")
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("Choose a CPU or CUDA device")
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    return device


def autocast(device, precision):
    supported = device.type == "cuda" and torch.cuda.is_bf16_supported()
    if precision == "bf16" and not supported:
        raise ValueError("BF16 requires a CUDA device with BF16 support")
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=supported and precision != "fp32")


def make_dataset(args, split, limit, num_points=None, *, include_export_data=False):
    paths = scene_paths(args.data_root, split)
    return SceneDataset(
        paths[:limit], args.partfield_cache, args.image_cache, num_points, include_export_data=include_export_data,
    )


def make_loader(dataset, device, workers, *, batch_size=1, shuffle=False, sampler=None, distributed=False):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=device.type == "cuda", collate_fn=collate_scenes, sampler=sampler,
        multiprocessing_context="spawn" if distributed and workers else None,
    )


def forward(model, batch, device, precision):
    inputs = [batch[key].to(device, non_blocking=True) for key in POINT_FIELDS]
    with autocast(device, precision):
        return model(*inputs)


def load_checkpoint(path, image_manifest):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["version"] != CHECKPOINT_VERSION:
        raise ValueError(f"Unsupported pipeline checkpoint: {path}")
    if checkpoint["image_manifest"] != image_manifest:
        raise ValueError("The model checkpoint and image features use different cache settings")
    return checkpoint


def restore_model(path, dataset, device):
    checkpoint = load_checkpoint(path, dataset.image_manifest)
    model = ArticulationModel(ModelConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model"])
    return model.to(device).eval()


def save_checkpoint(path, checkpoint):
    with atomic_output(path) as handle:
        torch.save(checkpoint, handle)


def save_prediction(path, scene_path, sample, prediction, metrics):
    with atomic_output(path) as handle:
        np.savez_compressed(
            handle, **prediction, mesh_points=sample["mesh_points"],
            view_indices=sample["view_indices"], rgb_visible=sample["visible"],
            joint_type_names=np.asarray(JOINT_TYPES), scene_path=str(scene_path),
            metrics_json=json.dumps(metrics, sort_keys=True),
        )


def evaluate_model(
    model, loader, device, precision, presence_threshold, *, distributed=False, description=None, predictions_dir=None,
):
    model.eval()
    metrics = Metrics()
    show_progress = description is not None and (not distributed or dist.get_rank() == 0)
    with torch.inference_mode(), tqdm(
        loader, desc=description, unit="scene", dynamic_ncols=True, disable=None if show_progress else True,
    ) as progress:
        for batch in progress:
            predictions = forward(model, batch, device, precision)
            for index, truth in enumerate(batch["targets"]):
                prediction = decode(predictions, index, presence_threshold)
                scene_totals = metrics.update(prediction, truth)
                if predictions_dir is not None:
                    sample = batch["export_data"][index]
                    scene_path = sample["scene_path"]
                    category, split = scene_path.parts[-4:-2]
                    path = predictions_dir / f"{split}--{category}--{scene_path.name}"
                    save_prediction(path, scene_path, sample, prediction, Metrics.summarize(scene_totals))
    if distributed:
        shard_totals = [None] * dist.get_world_size()
        dist.all_gather_object(shard_totals, metrics.totals)
        metrics.totals.clear()
        for totals in shard_totals:
            metrics.totals.update(totals)
    return metrics.summary()


def train(args, device):
    if int(os.environ.get("WORLD_SIZE", "1")) == 1:
        return train_epochs(args, device, rank=0, world_size=1)
    if device.type != "cuda" or device.index is not None:
        raise ValueError("Use --device cuda with torchrun so each process can select its own GPU")

    device = resolve_device(f"cuda:{os.environ['LOCAL_RANK']}")
    dist.init_process_group(backend="nccl")
    try:
        return train_epochs(args, device, rank=dist.get_rank(), world_size=dist.get_world_size())
    finally:
        dist.destroy_process_group()


def train_epochs(args, device, *, rank, world_size):
    distributed = world_size > 1
    batch_size = args.batch_size or (4 if distributed else 1)
    torch.manual_seed(args.seed)
    packed_loader = None
    if args.packed_train is not None:
        from .packed import PackedTrainingLoader

        packed_loader = PackedTrainingLoader(
            args.packed_train, limit=args.limit, num_points=args.points or None,
            edge_fraction=args.edge_fraction, seed=args.seed, workers=args.workers,
            batch_size=batch_size, rank=rank, world_size=world_size,
        )
        train_scene_count = packed_loader.scene_count
        train_image_manifest = packed_loader.image_manifest
    else:
        train_data = make_dataset(args, "train", args.limit, args.points or None)
        train_scene_count = len(train_data)
        train_image_manifest = train_data.image_manifest
    val_paths = scene_paths(args.data_root, "val")
    val_scene_count = len(val_paths)
    if args.val_limit and args.val_limit < val_scene_count:
        val_paths = sorted(Random(args.seed).sample(val_paths, args.val_limit))
    val_data = SceneDataset(val_paths[rank::world_size], args.partfield_cache, args.image_cache)
    if val_data.image_manifest != train_image_manifest:
        raise ValueError("Training and validation use different DINOv3 cache settings")
    if rank == 0:
        print(
            f"Training on {train_scene_count} scenes and validating on {len(val_paths)} of {val_scene_count} scenes.",
            flush=True,
        )
        if distributed:
            print(f"Using {world_size} GPUs with a batch size of {batch_size} per GPU.", flush=True)
    config = ModelConfig(image_dim=train_image_manifest["feature_dim"], layers=args.layers, queries=args.queries)
    saved = load_checkpoint(args.resume, train_image_manifest) if args.resume else None
    if saved is not None:
        if "optimizer" not in saved:
            raise ValueError("Resume from last.pt, which includes the optimizer state")
        config = ModelConfig(**saved["model_config"])
        if args.seed != saved["seed"] or args.points != saved["points"]:
            raise ValueError("Use the original --seed and --points when resuming")
    model = ArticulationModel(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    start_epoch, best_score = 1, -1.0
    if saved is not None:
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        start_epoch, best_score = saved["epoch"] + 1, saved["best_score"]
        del saved
    if args.epochs < start_epoch:
        raise ValueError(f"--epochs must reach at least epoch {start_epoch}")

    sampler = None
    training_model = model
    if distributed:
        training_model = DistributedDataParallel(
            model, device_ids=[device.index], broadcast_buffers=False, gradient_as_bucket_view=True,
        )
    if packed_loader is None:
        if distributed:
            sampler = DistributedSampler(train_data, num_replicas=world_size, rank=rank, seed=args.seed)
        train_loader = make_loader(
            train_data, device, args.workers, batch_size=batch_size, shuffle=not distributed, sampler=sampler,
            distributed=distributed,
        )
    else:
        train_loader = packed_loader
    val_loader = make_loader(val_data, device, args.workers, distributed=distributed)
    steps = len(train_loader)
    for epoch in range(start_epoch, args.epochs + 1):
        if sampler is not None:
            sampler.set_epoch(epoch)
        epoch_seed = args.seed + epoch * world_size + rank
        torch.manual_seed(epoch_seed)
        np.random.seed(epoch_seed % 2**32)
        training_model.train()
        totals = {}
        scenes_seen = 0
        batches = packed_loader.batches(epoch) if packed_loader is not None else train_loader
        epoch_label = f"Epoch {epoch}/{args.epochs}"
        with tqdm(
            total=steps, desc=f"{epoch_label} train", unit="step",
            dynamic_ncols=True, disable=None if rank == 0 else True,
        ) as progress:
            for step, batch in enumerate(batches, start=1):
                optimizer.zero_grad(set_to_none=True)
                targets = [
                    {key: value.to(device, non_blocking=True) for key, value in target.items()}
                    for target in batch["targets"]
                ]
                losses = compute_losses(forward(training_model, batch, device, args.precision), targets)
                total_loss = sum(losses.values())
                if not torch.isfinite(total_loss):
                    values = {key: value.detach().item() for key, value in losses.items()}
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}, step {step}: {values}")
                total_loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                scenes_seen += len(targets) * world_size
                for key, value in losses.items():
                    totals[key] = totals.get(key, 0.0) + value.detach() * len(targets)
                if step % args.log_every == 0 or step == steps:
                    progress_loss = total_loss.detach()
                    if distributed:
                        dist.reduce(progress_loss, dst=0)
                    if rank == 0:
                        loss = progress_loss.item() / world_size
                        if progress.disable:
                            print(f"Epoch {epoch} step {step}/{steps} loss {loss:.4f}", flush=True)
                        else:
                            progress.set_postfix_str(f"loss={loss:.4f}", refresh=False)
                progress.update()
        optimizer.zero_grad(set_to_none=True)
        validation_label = f"{epoch_label} validation"
        if distributed:
            validation_label += " (rank 0)"
        metrics = evaluate_model(
            model, val_loader, device, args.precision, args.presence_threshold, distributed=distributed,
            description=validation_label,
        )
        train_totals = torch.stack(list(totals.values()))
        if distributed:
            dist.reduce(train_totals, dst=0)
        if rank != 0:
            continue
        train_metrics = dict(zip(totals, (train_totals / scenes_seen).tolist()))
        score = (metrics["part_miou"] + metrics["joint_miou"] + metrics["typed_edge_f1"]) / 3
        improved = score > best_score
        best_score = max(best_score, score)
        weights = {
            "version": CHECKPOINT_VERSION, "model": model.state_dict(), "model_config": asdict(config),
            "image_manifest": train_image_manifest, "epoch": epoch, "metrics": metrics,
        }
        if improved:
            save_checkpoint(args.output_dir / "best.pt", weights)
        save_checkpoint(args.output_dir / "last.pt", {
            **weights, "optimizer": optimizer.state_dict(), "best_score": best_score,
            "seed": args.seed, "points": args.points,
        })
        print(json.dumps({"epoch": epoch, "training_losses": train_metrics, "validation": metrics}), flush=True)


def evaluate(args, device):
    dataset = make_dataset(args, args.split, args.limit, include_export_data=args.predictions_dir is not None)
    model = restore_model(args.checkpoint, dataset, device)
    metrics = evaluate_model(
        model, make_loader(dataset, device, args.workers), device, args.precision, args.presence_threshold,
        description=f"{args.split.capitalize()} evaluation", predictions_dir=args.predictions_dir,
    )
    report = json.dumps(metrics, indent=2, sort_keys=True)
    print(report)
    if args.output:
        with atomic_output(args.output) as handle:
            handle.write((report + "\n").encode())


@torch.inference_mode()
def predict(args, device):
    if args.compare_gt and not args.visualize:
        raise ValueError("--compare-gt requires --visualize")

    scene_path = args.scene
    if scene_path is None:
        paths = scene_paths(args.data_root, args.split)
        if not 0 <= args.index < len(paths):
            raise ValueError(f"Index {args.index} is out of range for the {args.split} split. Choose 0 to {len(paths) - 1}.")
        scene_path = paths[args.index]
        print(f"Using {args.split} scene {args.index} at {scene_path}", flush=True)

    if args.output and args.output.resolve() == scene_path.resolve():
        raise ValueError("Choose a separate file for the prediction archive")

    with np.load(scene_path, allow_pickle=False) as scene:
        metadata = scene_metadata(scene)
        target = articulation_targets(scene, metadata) if "joint_segmentation" in metadata else None
    if args.compare_gt and target is None:
        raise ValueError("--compare-gt requires ground-truth annotations")

    dataset = SceneDataset([scene_path], args.partfield_cache, args.image_cache, supervised=False)
    model = restore_model(args.checkpoint, dataset, device)
    sample = dataset[0]
    batch = collate_scenes([sample])
    prediction = decode(forward(model, batch, device, args.precision), presence_threshold=args.presence_threshold)
    report = None
    if target is not None:
        metrics = Metrics()
        metrics.update(prediction, {key: torch.from_numpy(value) for key, value in target.items()})
        report = metrics.summary()
        print(json.dumps(report, indent=2, sort_keys=True), flush=True)
    else:
        print("Metrics require a scene with ground-truth annotations.", flush=True)
    if args.output:
        save_prediction(args.output, scene_path, sample, prediction, report)
        print(f"Saved {len(sample['xyz'])} point predictions and {len(prediction['edges'])} joints to {args.output}")
    if args.visualize:
        from .visualization import show_prediction

        show_prediction(sample["mesh_points"], sample["normals"], prediction, target if args.compare_gt else None)
