# Particulate v2

Predict rigid parts, directed part connections, joint types, and 3D joint masks from the sampled point cloud and calibrated RGB-D views in a schema-v3 `joint_seg_multiview` scene.

## Install

From this directory, install the project in your PyTorch environment. Set up a PyTorch build appropriate for your GPU before installing the package.

```bash
python -m pip install -e .
```

Install the DINOv3 extra in the environment that will build the image cache. The extra requires PyTorch 2.5 or later. PartField can use its own environment.

```bash
python -m pip install -e '.[dino]'
```

The training, evaluation, and prediction commands use only scene files and feature caches. The optional PartField cache builder takes the upstream checkout and checkpoint as explicit inputs.

## Prepare features

These examples run from the `particulate_v2/` directory and read the existing `../data/joint_seg_multiview` tree. Each cache builder accepts `--split train|val|test|all` and `--limit` to process a subset. Files are saved as each scene completes, so the same command can resume a partial build.

### DINOv3

Supply a local DINOv3 ViT Transformers directory with its `config.json` and safetensors weights. A locally cached Hub ID is also supported, and `--allow-download` enables retrieving a Hub ID if you choose to use it.

```bash
particulate-v2 cache-dino \
  --data-root ../data/joint_seg_multiview \
  --dino-model /path/to/dinov3-checkpoint \
  --output-dir cache/dino
```

The selector starts with the view with the largest object mask and greedily adds views farthest from the selected azimuths on the circle until it has four. The image cache stores their original array indices, patch grids in FP16, and depth-checked correspondences to the original `mesh_points`. The default image size is 256 × 256, and the default depth tolerance is 5 mm. Use a separate cache directory for different encoder settings.

### PartField

If you already have features, store each array as `CACHE/<category>/<split>/<scene-id>.npy` with shape `[N, 448]`, in the exact row order of `mesh_points`. Otherwise, run the following in the CUDA environment that can run upstream PartField. This uses the scene’s sampled cloud both to encode the geometry and to sample the PartField feature field.

```bash
particulate-v2 cache-partfield \
  --data-root ../data/joint_seg_multiview \
  --source ../PartField \
  --checkpoint ../PartField/model/model_objaverse.ckpt \
  --output-dir cache/partfield
```

Rebuild the corresponding caches with `--overwrite` when regenerating scenes or changing sampled point order. Choose a new PartField cache directory if you switch checkpoints or encoder settings.

## Train and evaluate

```bash
particulate-v2 train \
  --data-root ../data/joint_seg_multiview \
  --partfield-cache cache/partfield --image-cache cache/dino \
  --output-dir runs/baseline

particulate-v2 evaluate \
  --data-root ../data/joint_seg_multiview --split test \
  --partfield-cache cache/partfield --image-cache cache/dino \
  --checkpoint runs/baseline/best.pt \
  --predictions-dir runs/baseline/test_predictions
```

Omit `--predictions-dir` to report only aggregate metrics. When set, evaluation writes one compressed `SPLIT--CATEGORY--SCENE_ID.npz` per scene. The archive contains the fields listed below for `predict`, the source path in `scene_path`, and the scene's metrics as a JSON string in `metrics_json`. Load the metrics with `json.loads(result["metrics_json"].item())` after opening the archive with NumPy. Use `--output report.json` to also save the aggregate report.

Training defaults to 4,096 points per scene and keeps representatives of each labeled part and joint during subsampling. Set `--points 0` to train on all stored points. Each epoch validates on the same seeded subset of 250 scenes by default. Set `--val-limit 0` to validate on the full split. Validation and test use all points in each selected scene. The model trains with BF16 on supported GPUs by default and uses activation checkpointing. Add `--resume runs/baseline/last.pt` and set `--epochs` to the new total to continue a run.

For two GPUs, replace `particulate-v2 train` with `PYTHONPATH=src torchrun --standalone --nproc-per-node=2 --module particulate_v2 train --device cuda` and keep the remaining training arguments. `--batch-size` and `--workers` are per GPU. The default batch size is 4 per GPU with `torchrun` and 1 on a single GPU. Both GPUs share training and validation, and the run writes one `best.pt` and one `last.pt`.

### Train from sequential shards

After building the feature caches, pack the training split with the following command.

```bash
particulate-v2 pack-train \
  --data-root ../data/joint_seg_multiview \
  --partfield-cache cache/partfield --image-cache cache/dino \
  --output-dir cache/packed_train
```

Each shard stores up to 128 scenes, retaining all cached points. The same command resumes an interrupted build. Add `--prune-source` to remove the original training feature files as their shard is saved and verified. Keep the scene files and validation and test feature caches for evaluation and feature regeneration.

Add `--packed-train cache/packed_train --points 8000` to the training command. On one Linux machine, both ranks read the active shard from a shared RAM buffer while the loader copies the next shard into a second buffer. Training shuffles shards and scenes and samples points in memory. By default, up to 25% of sampled points come from regions with high local normal variation, after ensuring part and joint labels are represented. Control that quota with `--edge-fraction`.

The model embeds XYZ, normals, and PartField features into 768 geometry channels. It averages the visible views’ DINOv3 features per point and projects them to 256 appearance channels. Unseen points receive 256 exact zeros. The resulting 1,024-channel point tokens interact with learned part queries through query self-attention and bidirectional cross-attention.

The dataset loader merges each fixed-connected group into one rigid part. Revolute and prismatic joints are remapped to the merged parent and child parts. The 3D annotations on individual points are retained through the merge. Evaluation aligns predicted and labeled parts by IoU and scores both 3D instance masks, directed connectivity, and joint types. `part_accuracy` and `joint_accuracy` are fractions of correctly labeled points after alignment. Joint accuracy includes background and uses matched directed edges for joint instances. The aggregate accuracies weight each point equally.

## Predict a scene

```bash
particulate-v2 predict \
  --index 0 \
  --partfield-cache cache/partfield --image-cache cache/dino \
  --checkpoint runs/baseline/best.pt --visualize --compare-gt
```

Scene indices start at 0 and follow the same sorted path order as evaluation. Prediction uses the test split and `../data/joint_seg_multiview` by default. Set `--split` or `--data-root` to select a different split or dataset root. To select a file directly, use `--scene path/to/scene.npz` in place of `--index`.

Predict prints metrics for labeled scenes. Add `--output runs/baseline/prediction.npz` if you want to save the prediction and metrics. The archive includes `mesh_points` in world coordinates. `part_labels` and `joint_labels` share its row order. `edges` lists directed parent and child part IDs, and `joint_types` indexes `joint_type_names` for each edge. Joint labels are edge row indices, with `-1` for non-joint points. The archive also includes the root part, per-part confidence scores, selected view indices, and per-point RGB visibility.

Install the optional viewer with `python -m pip install -e '.[visualization]'` if Open3D is missing. `--visualize` opens four interactive Open3D windows in sequence for the input point cloud, predicted part labels, predicted joint masks, and predicted joint connections and types. With `--compare-gt`, the input cloud shows ground-truth part labels, and each predicted joint view is followed by its own ground-truth window. Close each window or press `Q` to advance. Blue connections are revolute and orange connections are prismatic.
