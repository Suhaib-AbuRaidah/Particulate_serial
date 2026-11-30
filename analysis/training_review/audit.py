"""Reproduce the local run and dataset audit; no training or data changes."""
import collections
import csv
import hashlib
import json
import math
import numbers
from pathlib import Path
import re
import zipfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
GROUPS = {
    "segmentation": ["dice_loss", "point_mask_loss"],
    "hierarchy": ["motion_hierarchy_loss", "part_motion_classification_loss"],
    "motion": ["part_motion_axis_loss_revolute", "part_motion_axis_loss_prismatic",
               "part_motion_range_loss_revolute", "part_motion_range_loss_prismatic",
               "point_closest_point_on_axis_loss"],
}


def mean_records(records):
    values = collections.defaultdict(list)
    for record in records:
        for k, v in record.items():
            if isinstance(v, numbers.Real) and math.isfinite(v):
                values[k].append(v)
    return {k: float(np.mean(v)) for k, v in values.items()}


def header(z, key):
    with z.open(key + ".npy") as f:
        version = np.lib.format.read_magic(f)
        shape, _, dtype = np.lib.format._read_array_header(f, version)
    return {"shape": list(shape), "dtype": str(dtype)}


def main():
    result = {"runs": {}, "datasets": {}, "evaluations": {}}
    curves = {}
    for name in ["2poses", "2poses_all", "2poses_all2"]:
        directory = ROOT / "training_outputs" / name
        cfg = json.loads((directory / "run_config.json").read_text())
        h = [json.loads(line) for line in (directory / "history.jsonl").read_text().splitlines()]
        curves[name] = h
        best = min(h, key=lambda row: row["val"]["total_loss"])
        groups = {}
        for group, keys in GROUPS.items():
            row = min(h, key=lambda row: sum(row["val"][k] for k in keys))
            groups[group] = {"epoch": row["epoch"] + 1,
                             "loss": sum(row["val"][k] for k in keys)}
        result["runs"][name] = {
            "config": cfg, "completed_epochs": len(h),
            "best_epoch": best["epoch"] + 1, "best": best,
            "last": h[-1], "group_minima": groups,
            "logged_hours": sum(row["elapsed_seconds"] for row in h) / 3600,
            "best_equal_weight_sum": sum(v for k, v in best["val"].items() if k != "total_loss"),
        }

    object_sets = {}
    fingerprint_sets = {}
    rows = []
    for root in sorted((ROOT / "data").glob("*_4k_points_partfield")):
        for split in ["train", "val", "test"]:
            key = root.name + "/" + split
            paths = sorted((root / split / "samples").glob("*.npz"))
            counts, classes, categories = [collections.Counter() for _ in range(3)]
            objects, fingerprints, point_shapes, features = set(), set(), set(), set()
            point_min, point_max, point_sum = 10**9, 0, 0
            coord_min, coord_max, nonfinite, malformed_chain = float("inf"), -float("inf"), 0, 0
            rev_limits, prism_widths, scales = set(), [], []
            cached_bytes = 0
            missing_original_paths = missing_local_staging = 0
            for p in paths:
                cached_bytes += p.stat().st_size
                with np.load(p, allow_pickle=False) as z:
                    obj = Path(str(z["object_path"])).parent.name
                    objects.add(obj)
                    category = re.sub(r"_(?:[0-9a-f]{32}|[0-9]+)$", "", obj.removeprefix("fit__rec_"))
                    categories[category] += 1
                    missing_original_paths += not Path(str(z["object_path"])).exists()
                    missing_local_staging += not (root / split / "staging" / "articraft_fit" / obj / "model.urdf").exists()
                    n = int(z["num_valid_parts"])
                    counts[n] += 1
                    motion = z["gt_part_motion_class_start"]
                    classes.update(int(x) for x in motion)
                    edges = z["bone_structure"]
                    malformed_chain += not np.array_equal(edges, np.column_stack((np.arange(n-1), np.arange(1,n))))
                    scales.append(float(z["normalization_scale"]))
                    limits = z["joint_limits_start"]
                    rev_limits.update(tuple(float(v) for v in x) for x in limits[motion == 1])
                    prism_widths.extend((limits[motion == 2, 1] - limits[motion == 2, 0]).tolist())
                    digest = hashlib.sha256()
                    for pose in ["start", "end"]:
                        xyz = z["points_" + pose]
                        labels = z["part_ids_" + pose]
                        digest.update(xyz.tobytes())
                        point_shapes.add(tuple(xyz.shape))
                        nonfinite += int(not np.isfinite(xyz).all() or not np.isfinite(z["normals_" + pose]).all())
                        coord_min, coord_max = min(coord_min, float(xyz.min())), max(coord_max, float(xyz.max()))
                        part_counts = np.bincount(labels, minlength=n)
                        point_min, point_max = min(point_min, int(part_counts.min())), max(point_max, int(part_counts.max()))
                        point_sum += len(xyz)
                    fingerprints.add(digest.hexdigest())
                with zipfile.ZipFile(p) as z:
                    for pose in ["start", "end"]:
                        meta = header(z, "partfield_features_" + pose)
                        features.add((tuple(meta["shape"]), meta["dtype"]))
                rows.append({"dataset":root.name,"split":split,"sample":p.name,"object":obj,
                             "category":category,"parts":n,"revolute":int(sum(motion == 1)),
                             "prismatic":int(sum(motion == 2))})
            object_sets[key], fingerprint_sets[key] = objects, fingerprints
            result["datasets"][key] = {
                "samples":len(paths),"unique_objects":len(objects),"categories":dict(categories),
                "part_counts":dict(sorted(counts.items())),"mean_parts":sum(k*v for k,v in counts.items())/len(paths),
                "motion_classes_reference":dict(classes),"point_shapes":sorted(point_shapes),
                "feature_shapes_dtypes":sorted(features),"cached_sample_gib":cached_bytes/1024**3,
                "points_both_poses":point_sum,"points_per_part_min":point_min,"points_per_part_max":point_max,
                "coordinate_min":coord_min,"coordinate_max":coord_max,"nonfinite_geometry_poses":nonfinite,
                "non_sequential_chain_samples":malformed_chain,"revolute_limits_unique":sorted(rev_limits),
                "prismatic_limit_width_m_minmax": [min(prism_widths),max(prism_widths)] if prism_widths else None,
                "normalization_scale_minmax":[min(scales),max(scales)],
                "missing_stored_object_paths":missing_original_paths,"missing_local_staging_paths":missing_local_staging,
                "unique_geometry_pairs":len(fingerprints),
            }
            print(key, json.dumps(result["datasets"][key]), flush=True)
            (OUT / "partial_audit.json").write_text(json.dumps(result, indent=2))
    pairs = [(a,b) for i,a in enumerate(object_sets) for b in list(object_sets)[i+1:]]
    result["cross_split_object_overlaps"] = {a+" vs "+b:len(object_sets[a]&object_sets[b]) for a,b in pairs}
    result["cross_split_geometry_overlaps"] = {a+" vs "+b:len(fingerprint_sets[a]&fingerprint_sets[b]) for a,b in pairs}
    for filename in ["metrics_2poses_test.json", "metrics.json"]:
        j = json.loads((ROOT / "evaluation_outputs" / filename).read_text())
        samples = j["metrics"]["samples"]
        groups = {"all":samples}
        if filename == "metrics.json":
            for dataset in ["dataset1", "dataset2"]:
                groups[dataset] = [s for s in samples if "/"+dataset+"_" in s["sample_path"]]
        result["evaluations"][filename] = {
            "metadata": {k:v for k,v in j.items() if k != "metrics"},
            "saved_aggregate": {k:v for k,v in j["metrics"].items() if k != "samples"},
            "subsets": {k:{"samples":len(ss),
                "joint_metrics":mean_records([r for s in ss for r in s["joint_metrics"].values()]),
                "segmentation":mean_records([s.get("segmentation_metrics",{}) for s in ss])}
                for k,ss in groups.items()},
        }
    (OUT / "audit.json").write_text(json.dumps(result,indent=2))
    (OUT / "partial_audit.json").unlink(missing_ok=True)
    with (OUT / "samples.csv").open("w") as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2,2,figsize=(12,8))
        for ax, (group,keys) in zip(axes.flat, [("Equal-weight sum (all nine losses)",sum(GROUPS.values(),[])),*GROUPS.items()]):
            for name,h in curves.items():
                ax.plot([r["epoch"]+1 for r in h],[sum(r["val"][k] for k in keys) for r in h],label=name)
            ax.set(title=group,xlabel="Epoch (1-based)",ylabel="Validation loss; lower is better")
            ax.grid(alpha=.2);ax.legend()
        fig.suptitle("Saved validation histories — 2poses uses a smaller validation set")
        fig.tight_layout();fig.savefig(OUT / "validation_curves.png",dpi=160);plt.close(fig)
    except ImportError:
        pass
    print("Wrote",OUT / "audit.json",flush=True)


if __name__ == "__main__":
    main()
