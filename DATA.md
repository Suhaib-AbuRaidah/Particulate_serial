# Data Preprocessing

We provide scripts that preprocess raw data (i.e., 3D articulated assets) in `urdf` or `usd` format into training/evaluation formats.

## URDF

To preprocess a `urdf` asset, use the `process_urdf.py` script under `particulate/data`:

```bash
python -m particulate.data.process_urdf path/to/urdf/file.urdf path/to/output/folder
```

The script will save an OBJ file `original.obj` under the output folder, together with meta files `meta.npz`, `link_axes_plucker.npz`, and `link_range.npz` which store the part and articulation related metadata.

## USD

To preprocess a `usd` asset, use the `process_usd.py` script under `particulate/data`:

```bash
python -m particulate.data.process_usd path/to/usd/file.usd path/to/output/folder
```

The script will save files under the output folder in the same format as the one for `urdf` assets: an OBJ file `original.obj` under the output folder, together with meta files `meta.npz`, `link_axes_plucker.npz`, and `link_range.npz` which store the part and articulation related metadata.

## Training Data

For training, we cache points and relevant metadata for efficient data loading.
To do this for a preprocessed output folder, use the `cache_points.py` script under `particulate/data`:

```bash
python -m particulate.data.cache_points --root path/to/the/preprocessed/folder --output_path path/to/the/output/npz/file.npz --num_points 40000 --ratio_sharp 0.5
```

which caches a training datum containing the following attributes to the output path:

```
points
normals
point_to_bone
point_from_sharp
bone_structure
link_axes_plucker
link_range
```

The arg `--ratio_sharp` dictates the percentage of total points which are sampled from _sharp_ edges.

## Simulator Point-Cloud Data

To generate Particulate training samples directly from the S2U/PyBullet
simulator without exporting visual meshes:

```bash
python scripts/generate_particulate_pointcloud_data.py data/serial_train \
    --object-set robotic_arm \
    --num-scenes 1000 \
    --num-proc 4 \
    --num-points 40000 \
    --rand-state \
    --save-ply
```

Each file under `data/serial_train/samples` contains the standard cached
training fields plus padded-loader targets such as `part_structure_matrix`,
`gt_part_motion_class`, and `gt_closest_point_on_axis`. Fixed PyBullet links
are merged into rigid parts. Serial kinematics are required unless
`--allow-tree` is passed.

The optional files under `visualizations` are colored point clouds with
sampled joint-axis points; they contain no mesh geometry. The joint axis point
is recovered from S2U's screw moment before being converted to Particulate's
Plucker convention.

## Training

The generated split directories can be loaded with
`Serial_particulate.dataset.ParticulateDataset`. To train PAT while extracting
frozen PartField features online:

```bash
python Serial_particulate/train.py \
    --train-dir data/serial_kinematics/train \
    --val-dir data/serial_kinematics/val \
    --output-dir training_outputs/serial_kinematics \
    --batch-size 1 \
    --encoder-points 10000 \
    --decoder-points 2048 \
    --precision bf16
```

The encoder points provide PartField with global shape context. PAT receives
the smaller, part-balanced decoder subset and its corresponding labels.
Hungarian matching is enabled by default so predicted part slots need not
share a fixed numbering across objects; pass `--no-run-matching` to disable it.
Training checkpoints are written under `checkpoints`; `best_model.pt` and
`latest_model.pt` contain raw model weights compatible with `infer.py`.
To fine-tune the released checkpoint instead of starting randomly, pass
`--init-checkpoint /path/to/model.pt`. The official training loss weights were
not released, so this trainer uses equal weights by default; override them with
`--loss-weights name=value,...`.

## Point-Cloud Inference

Run inference directly on a generated NPZ sample without reconstructing or
projecting onto a mesh:

```bash
python Serial_particulate/infer.py \
    --input_pointcloud data/serial_kinematics/test/samples/00000000.npz \
    --ckpt_path training_outputs/serial_kinematics/best_model.pt \
    --output_dir inference_outputs/serial_pointcloud \
    --device cuda
```

Generated NPZ files use their stored `points` and `normals` arrays directly.
The point order and count are preserved. During inference, Open3D displays the
colored point cloud together with arrow, ring, and joint-origin mesh overlays
using `o3d.visualization.draw_geometries`. No PLY visualization is written.
`prediction.npz` stores the point labels and predicted kinematic parameters,
and `summary.json` stores a readable prediction summary. Generic NPY, PLY, PCD,
XYZ, and TXT point clouds are also supported; normals are estimated when
absent.

## Evaluation Data 

To convert [Training Data](#training-data) to [Evaluation Data](#evaluation-data), run:

```bash
python -m particulate.convert_train_to_eval --input_file /path/to/the/preprocessed/file --output_file path/to/the/output/npz/file.npz 
```

For evaluation, we cache points and relevant metadata for efficient data loading. In our evaluation, we cache 100k points uniformly sampled from the surface of each mesh. 
To do this for a preprocessed output folder, use the `cache_gt.py` script under `particulate/data`:

```bash
python -m particulate.data.cache_gt  --root_dir /path/to/directory/of/preprocessed/assets/ --output_dir /path/to/save/cached/ground/truths/
```
