"""Build and read lossless training shards from the two feature caches."""

import fcntl
import json
import os
import zlib
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
from random import Random
from shutil import disk_usage
from struct import Struct
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
import torch.distributed as dist
from scipy.spatial import cKDTree

from .data import (
    PARTFIELD_DIM, articulation_targets, cache_path, collate_scenes, image_manifest,
    sample_indices, scene_metadata, scene_paths,
)
from .files import atomic_output, ensure_manifest, point_digest
from .projection import pool_patch_features

VERSION = 1
HEADER = Struct("<II")
CHECKSUMS = "checksums.json"
TARGET_FIELDS = ("parts", "joints", "parents", "types", "annotated")


def scene_id(path):
    return "/".join(path.parts[-4:])


def plan_chunks(paths, size):
    groups = defaultdict(list)
    for path in paths:
        groups[path.parts[-4]].append(path)
    interleaved = sorted(
        ((index + 0.5) / len(group), path)
        for group in groups.values()
        for index, path in enumerate(group)
    )
    paths = [path for _, path in interleaved]
    return [sorted(paths[index:index + size]) for index in range(0, len(paths), size)]


def signature(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def read_source(path):
    initial = signature(path)
    with path.open("rb") as handle:
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        raw = handle.read()
    if signature(path) != initial:
        raise ValueError(f"Source cache changed while packing {path}")
    return raw, initial


def edge_scores(points, normals):
    _, neighbors = cKDTree(points).query(points, k=min(len(points), 9))
    neighbors = neighbors.reshape(len(points), -1)
    directions = normals / np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-8)
    cosine = np.einsum("ni,nki->nk", directions, directions[neighbors])
    return (1.0 - np.abs(cosine).min(axis=1)).astype(np.float16)


def pack_record(path, partfield, image):
    with np.load(path, allow_pickle=False) as scene:
        points = scene["mesh_points"]
        normals = scene["mesh_normals"]
        truth = articulation_targets(scene, scene_metadata(scene))
    features = np.load(BytesIO(partfield), allow_pickle=False)
    if features.shape != (len(points), PARTFIELD_DIM) or features.dtype.kind != "f" or not np.isfinite(features).all():
        raise ValueError(f"Invalid PartField cache for {path}")
    with np.load(BytesIO(image), allow_pickle=False) as dino:
        if (
            dino["point_digest"].item() != point_digest(points)
            or dino["coordinates"].shape != (4, len(points), 2)
            or dino["visible"].shape != (4, len(points))
        ):
            raise ValueError(f"DINOv3 cache and points differ for {path}")
    low, high = points.min(axis=0), points.max(axis=0)
    extent = (high - low).max()
    if not np.isfinite(extent) or extent <= 0 or not np.isfinite(normals).all():
        raise ValueError(f"Invalid geometry in {path}")
    geometry = BytesIO()
    np.savez(
        geometry, xyz=(points - (low + high) * 0.5) / extent, normals=normals,
        edge_scores=edge_scores(points, normals), **truth,
    )
    raw = HEADER.pack(geometry.tell(), len(partfield)) + geometry.getvalue() + partfield + image
    return zlib.compress(raw, level=1), sha256(raw).hexdigest()


def split_record(raw):
    geometry_size, partfield_size = HEADER.unpack_from(raw)
    start = HEADER.size
    middle = start + geometry_size
    end = middle + partfield_size
    if not start < middle < end < len(raw):
        raise ValueError("Invalid packed training record")
    return raw[start:middle], raw[middle:end], raw[end:]


def check_archive(archive, names):
    checksums = json.loads(archive.read(CHECKSUMS))
    if set(checksums) != set(names) or sorted(archive.namelist()) != sorted([*names, CHECKSUMS]):
        raise ValueError(f"Packed archive scene list differs for {archive.filename}")
    return checksums


def checked_record(archive, name, digest):
    raw = zlib.decompress(archive.read(name))
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"Packed record checksum differs for {name}")
    return raw


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def make_chunk(destination, paths, partfields, images, pool):
    # Read each source tree in order and keep just one chunk's source bytes.
    partfield = list(map(read_source, partfields))
    image = list(map(read_source, images))
    checksums = {}
    with atomic_output(destination, replace=False) as handle:
        with ZipFile(handle, "w") as archive:
            records = pool.map(pack_record, paths, (item[0] for item in partfield), (item[0] for item in image))
            for path, (compressed, digest) in zip(paths, records):
                name = scene_id(path)
                archive.writestr(name, compressed)
                checksums[name] = digest
            archive.writestr(CHECKSUMS, json.dumps(checksums))
        handle.flush()
        os.fsync(handle.fileno())
        handle.seek(0)
        with ZipFile(handle) as archive:
            for name, digest in check_archive(archive, checksums).items():
                checked_record(archive, name, digest)
    sync_directory(destination.parent)
    return [item[1] for item in partfield], [item[1] for item in image]


def prune_chunk(destination, paths, partfields, images, signatures):
    if signatures is None:
        # A restart may find some originals left after the durable rename.
        # Check them against the shard before deleting any remaining copies.
        verified = []
        with ZipFile(destination) as archive:
            names = [scene_id(path) for path in paths]
            checksums = check_archive(archive, names)
            for name, pf_path, image_path in zip(names, partfields, images):
                existing = [(position, path) for position, path in ((1, pf_path), (2, image_path)) if path.exists()]
                if existing:
                    payload = split_record(checked_record(archive, name, checksums[name]))
                    for position, path in existing:
                        raw, stamp = read_source(path)
                        if raw != payload[position]:
                            raise ValueError(f"Source cache differs from the packed copy of {path}")
                        verified.append((path, stamp))
    else:
        verified = list(zip([*partfields, *images], [*signatures[0], *signatures[1]]))
    for path, stamp in verified:
        if signature(path) != stamp:
            raise ValueError(f"Source cache changed before removing {path}")
    for path, stamp in verified:
        if signature(path) != stamp:
            raise ValueError(f"Source cache changed before removing {path}")
        path.unlink()
    return len(verified)


def build_packed_training(args):
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".pack.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Packing is already in progress in {root}") from error
        paths = scene_paths(args.data_root, "train")
        chunks = plan_chunks(paths, args.chunk_size)
        manifest = {
            "version": VERSION,
            "image_manifest": image_manifest(args.image_cache),
            "shards": [
                {"file": f"chunk-{index:05d}.zip", "scenes": [scene_id(path) for path in chunk]}
                for index, chunk in enumerate(chunks)
            ],
        }
        ensure_manifest(root / "manifest.json", manifest)
        with (root / "manifest.json").open("rb") as handle:
            os.fsync(handle.fileno())
        sync_directory(root)
        stop = len(chunks) if args.max_chunks is None else min(args.max_chunks, len(chunks))
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            for index, chunk in enumerate(chunks[:stop]):
                entry = manifest["shards"][index]
                destination = root / entry["file"]
                partfields = [cache_path(path, args.partfield_cache, ".npy") for path in chunk]
                images = [cache_path(path, args.image_cache, ".npz") for path in chunk]
                signatures = None
                if not destination.exists():
                    signatures = make_chunk(destination, chunk, partfields, images, pool)
                if args.prune_source:
                    removed = prune_chunk(destination, chunk, partfields, images, signatures)
                else:
                    with ZipFile(destination) as archive:
                        check_archive(archive, entry["scenes"])
                    removed = 0
                print(
                    f"Packed {index + 1}/{len(chunks)} chunks. "
                    f"{len(chunk)} scenes, {destination.stat().st_size / 2**20:.1f} MiB, "
                    f"{removed} old cache files removed.",
                    flush=True,
                )


def unpack_sample(compressed, num_points, edge_fraction, rng):
    geometry, pf, image = split_record(zlib.decompress(compressed))
    with np.load(BytesIO(geometry), allow_pickle=False) as scene:
        target = {key: scene[key] for key in TARGET_FIELDS}
        indices = sample_indices(
            target, num_points, rng=rng, edge_scores=scene["edge_scores"], edge_fraction=edge_fraction,
        )
        xyz, normals = scene["xyz"][indices], scene["normals"][indices]
    features = np.load(BytesIO(pf), allow_pickle=False)[indices].astype(np.float32)
    with np.load(BytesIO(image), allow_pickle=False) as dino:
        appearance, visible = pool_patch_features(
            dino["patch_grids"], dino["coordinates"][:, indices], dino["visible"][:, indices],
        )
    for key in ("parts", "joints"):
        target[key] = target[key][indices]
    return {
        "xyz": xyz, "normals": normals, "partfield": features, "image": appearance, "visible": visible,
        "target": {key: torch.from_numpy(value) for key, value in target.items()},
    }


def stage_shard(path, slot):
    # Use the shared RAM copy after the file-system cache has been reclaimed.
    # Release disk pages behind the copy to avoid buffering them twice.
    with path.open("rb", buffering=0) as handle, open(slot, "wb") as output:
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_SEQUENTIAL)
        offset = 0
        while block := handle.read(8 * 2**20):
            output.write(block)
            os.posix_fadvise(handle.fileno(), offset, len(block), os.POSIX_FADV_DONTNEED)
            offset += len(block)


class PackedTrainingLoader:
    def __init__(self, root, *, limit, num_points, edge_fraction, seed, workers, batch_size, rank, world_size):
        with (root / "manifest.json").open() as handle:
            manifest = json.load(handle)
        if manifest["version"] != VERSION:
            raise ValueError(f"Unsupported packed training version in {root}")
        self.image_manifest = manifest["image_manifest"]
        self.shards = []
        remaining = limit
        for shard in manifest["shards"]:
            names = shard["scenes"][:remaining]
            path = root / shard["file"]
            if not path.is_file():
                raise FileNotFoundError(f"Missing {path}. Finish packing the training split.")
            self.shards.append((path, names))
            if remaining is not None:
                remaining -= len(names)
                if remaining <= 0:
                    break
        self.num_points = num_points
        self.edge_fraction = edge_fraction
        self.seed = seed
        self.workers = max(workers, 1)
        self.batch_size = batch_size
        self.rank = rank
        self.world_size = world_size
        self.scene_count = sum(len(names) for _, names in self.shards)
        if not self.scene_count:
            raise ValueError(f"No training scenes in {root}")

    def __len__(self):
        # The last per-rank batch in a shard may be short. Pad only by the
        # world size so that each rank always contributes the same weight.
        global_batch = self.batch_size * self.world_size
        return sum((len(names) + global_batch - 1) // global_batch for _, names in self.shards)

    def batches(self, epoch):
        rng = Random(self.seed + epoch)
        shards = self.shards.copy()
        rng.shuffle(shards)
        if int(os.environ.get("LOCAL_WORLD_SIZE", self.world_size)) != self.world_size:
            raise ValueError("Packed training requires all ranks on the same machine")
        slots = [None, None]
        with (
            ExitStack() as shared,
            ThreadPoolExecutor(max_workers=1) as reader,
            ThreadPoolExecutor(max_workers=self.workers) as decoders,
        ):
            if self.rank == 0:
                ramfs = "/dev/shm"
                largest = sorted((path.stat().st_size for path, _ in shards), reverse=True)[:len(slots)]
                if disk_usage(ramfs).free < sum(largest):
                    raise ValueError(f"Packed training needs {sum(largest) / 2**30:.2f} GiB free in {ramfs}")
                directory = shared.enter_context(TemporaryDirectory(prefix="particulate-shards-", dir=ramfs))
                slots = [os.path.join(directory, f"slot-{index}.zip") for index in range(len(slots))]
            if self.world_size > 1:
                dist.broadcast_object_list(slots, src=0)
            if self.rank == 0:
                pending = reader.submit(stage_shard, shards[0][0], slots[0])

            def prepare(archive, names, seeds):
                # Read the shared ZIP handle on the coordinator thread. Each
                # decoder gets its own bytes and never seeks the archive.
                records = [archive.read(name) for name in names]
                samples = decoders.map(
                    lambda item: unpack_sample(
                        item[0], self.num_points, self.edge_fraction, np.random.default_rng(item[1]),
                    ),
                    zip(records, seeds),
                )
                return collate_scenes(list(samples))

            # A separate coordinator can assemble the next batch while the
            # main thread submits GPU work without occupying a decoder.
            with ThreadPoolExecutor(max_workers=1) as batches:
                for index, (_, members) in enumerate(shards):
                    current_slot = index % len(slots)
                    if self.rank == 0:
                        pending.result()
                    if self.world_size > 1:
                        # Both ranks have closed the previous slot before it
                        # can be overwritten by the next prefetch.
                        dist.barrier()
                    if self.rank == 0 and index + 1 < len(shards):
                        next_slot = (index + 1) % len(slots)
                        pending = reader.submit(stage_shard, shards[index + 1][0], slots[next_slot])
                    names = members.copy()
                    rng.shuffle(names)
                    remainder = -len(names) % self.world_size
                    names.extend(names[i % len(members)] for i in range(remainder))
                    seeds = [rng.getrandbits(64) for _ in names]
                    names, seeds = names[self.rank::self.world_size], seeds[self.rank::self.world_size]
                    groups = [
                        (names[start:start + self.batch_size], seeds[start:start + self.batch_size])
                        for start in range(0, len(names), self.batch_size)
                    ]
                    with ZipFile(slots[current_slot]) as archive:
                        future = batches.submit(prepare, archive, *groups[0])
                        try:
                            for group in groups[1:]:
                                batch = future.result()
                                future = batches.submit(prepare, archive, *group)
                                yield batch
                            yield future.result()
                        finally:
                            wait((future,))
            if self.world_size > 1:
                dist.barrier()
