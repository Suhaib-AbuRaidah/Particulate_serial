# Review of the three two-pose training runs

Reviewed November 3, 2026. Evidence: saved run configurations, every epoch in the three histories, checkpoint metadata, both relevant saved test evaluations, the current dataset loader/model/trainer, and all 1,900 cached dataset samples. No training or new model evaluation was run. Epoch numbers below are **1-based**; checkpoint/history `epoch` fields are 0-based.

## Main findings

- The progression was: **two-pose training on dataset 1 → add dataset 2 → emphasize motion losses and save task-specific best checkpoints**. Saved file dates put these runs on July 4–8, 2026.
- **There is no universal winner.** `2poses_all2` is the strongest evidenced candidate for motion geometry and broader motion coverage. `2poses_all` has better segmentation and hierarchy validation losses on the same combined validation set. `2poses` has the lowest recorded total validation loss, but used a different, much more revolute-dominated validation set.
- `2poses_all` completed only **18 of 30 configured epochs**. The saved history and full latest checkpoint agree. The files do not explain why it stopped.
- Both 50-epoch runs show overfitting in segmentation/hierarchy: training loss keeps dropping while validation loss rises after the early best epochs. The final checkpoint is not the best overall validation checkpoint.
- Dataset 2 materially changes the task: it raises prismatic training joints from **20 to 603** and prismatic validation joints from **1 to 139**.

## Runs and settings

| Setting | `2poses` | `2poses_all` | `2poses_all2` |
|---|---:|---:|---:|
| Saved run date | July 4 | July 7 | July 8 |
| Data | Dataset 1, inferred current location | Datasets 1 + 2 | Datasets 1 + 2 |
| Training / validation samples | 900 / 200 | 1,300 / 300 | 1,300 / 300 |
| Configured / completed epochs | 50 / 50 | 30 / 18 | 50 / 50 |
| Final optimizer steps | 15,000 | 7,812 | 21,700 |
| Precision | FP16 | BF16 | BF16 |
| TensorBoard | Not recorded/configured | Enabled | Enabled |
| Logged epoch time, summed | 3.09 h | 2.65 h | 7.03 h |
| Best total validation epoch | 12 | 11 | 15 |
| Best total validation loss | 1.134218 | 1.284417 | 1.152586 |
| Final training loss | 0.080566 | 0.290829 | 0.063967 |
| Final validation loss | 1.652309 | 1.426273 | 1.423550 |

Times are sums of `elapsed_seconds`, including epoch validation/checkpoint overhead, rather than precise GPU compute durations. Different precision, GPU workload and data sizes limit speed comparisons.

All runs use the same saved model configuration: PAT-B, 16 maximum parts, 448-dimensional PartField features, normals and raw coordinates, part ID embeddings, one mask hypothesis, dropout 0.1, and the `per_point_closest` motion representation. The current PAT-B builder has 6 layers, hidden width 768 and 12 attention heads. The later run configs report **152,505,619 trainable parameters**; the `2poses_all2` saved state dictionary contains that same number of tensor elements.

Shared optimization: AdamW, initial learning rate `1e-4`, weight decay `0.01`, 5% warmup followed by cosine decay, batch size 3, accumulation 1, gradient clipping 1.0, seed 42, four data workers, CUDA device 1, validation every epoch, and matching enabled. No run records an initialization checkpoint or resume checkpoint, so these are separate starts rather than a documented fine-tuning chain.

### Loss weighting changed

| Loss | `2poses` / `2poses_all` | `2poses_all2` |
|---|---:|---:|
| Point mask cross entropy | 1 | 0.5 |
| Dice | 1 | 1 |
| Motion hierarchy | 1 | 0.5 |
| Motion classification | 1 | 0.5 |
| Revolute axis | 1 | 2 |
| Prismatic axis | 1 | 2 |
| Revolute range | 1 | 1 |
| Prismatic range | 1 | 1 |
| Closest point on axis | 1 | 2 |

Consequently, comparing `1.2844` with `1.1526` as if they were the same metric would be misleading. At each run's selected best-total checkpoint, the **unweighted sum of all nine losses** is 1.284417 for `2poses_all` and 1.396185 for `2poses_all2`.

### Validation components at each best-total checkpoint

All entries below are unweighted component losses; lower is better. These are losses, not accuracy percentages or angular errors.

| Component | `2poses`, epoch 12 | `2poses_all`, epoch 11 | `2poses_all2`, epoch 15 |
|---|---:|---:|---:|
| Point mask | 0.465407 | 0.420309 | 0.533478 |
| Dice | 0.212102 | 0.201739 | 0.195273 |
| Hierarchy | 0.162092 | 0.294885 | 0.347663 |
| Motion classification | 0.036208 | 0.074836 | 0.059480 |
| Revolute axis | 0.168807 | 0.170793 | 0.163125 |
| Prismatic axis | 0.001349 | 0.013133 | 0.016282 |
| Revolute range | 0.028685 | 0.030946 | 0.014464 |
| Prismatic range | 0.001251 | 0.020105 | 0.019116 |
| Closest point on axis | 0.058316 | 0.057670 | 0.047304 |

For a broader comparison, use the minimum of each task group across the entire history. These minima occur at different epochs; no single checkpoint achieves all of them simultaneously.

| Unweighted group minimum | `2poses` | `2poses_all` | `2poses_all2` |
|---|---:|---:|---:|
| Segmentation: mask + Dice | 0.655580, epoch 15 | **0.622048, epoch 11** | 0.676245, epoch 10 |
| Hierarchy: hierarchy + motion classification | 0.159187, epoch 11 | **0.238815, epoch 8** | 0.291738, epoch 4 |
| Motion: both axes + both ranges + closest point | 0.160772, epoch 49 | 0.250871, epoch 18 | **0.208136, epoch 38** |

Bold identifies the better of the two runs using the same combined validation set. `2poses_all2` lowers the best motion-group sum by about 17% relative to `2poses_all`, while its best segmentation and hierarchy group sums are higher. These sums mix loss scales, so they are checkpoint-selection scores rather than a physical measure of articulation quality.

### Checkpoint inventory

- `2poses/best_model.pt`: best overall validation, epoch 12. `latest_model.pt`: epoch 50. Full resumable state also exists in `checkpoints/best.pt` and `checkpoints/latest.pt`; their metadata confirms the epochs above.
- `2poses_all/best_model.pt`: epoch 11. `latest_model.pt`: epoch 18. Full best/latest training states exist in `checkpoints/` as well.
- `2poses_all2/best_model.pt`: epoch 15; `best_model_segmentation.pt`: epoch 10; `best_model_hierarchy.pt`: epoch 4; `best_model_motion.pt`: epoch 38; `latest_model.pt`: epoch 50. Task-specific epochs are inferred from history minima and the checkpointing code. These files hold model weights; this run has no saved full optimizer/scheduler checkpoint directory.

Each model-only file is about 610 MB decimal. The current trainer writes model-only files and leaves full-state saving commented out, which explains why its current save behavior differs from the older two runs.

## Saved test metrics

`evaluation_outputs/metrics_2poses_test.json` evaluates **`2poses/latest_model.pt`**, on 200 samples at the historical dataset path. `evaluation_outputs/metrics.json` evaluates **`2poses_all2/latest_model.pt`**, on the combined 300-sample test set. Neither evaluates a `best_model*.pt`, and no saved test evaluation for `2poses_all` was found.

| Metric | `2poses`, old 200-sample test | `2poses_all2`, combined 300-sample test |
|---|---:|---:|
| Matched moving joints ↑ | 97.15% | 98.11% |
| Moving-joint motion classification ↑ | 94.48% | 95.47% |
| Revolute axis angular error ↓ | 10.459° | 8.036° |
| Revolute axis line distance ↓ | 0.04212 | 0.03622 |
| Revolute range L1 ↓ | 0.002856 rad | 0.004123 rad |
| Prismatic axis angular error ↓ | 18.858° | 3.145° |
| Prismatic range L1 ↓ | 0.08372 | 0.03096 |

The two columns use different test sets. To reduce that confound, the following recomputes averages from only the 200 dataset-1 sample records in the later evaluation:

| Metric | Old `2poses` evaluation | `2poses_all2`, dataset 1 only |
|---|---:|---:|
| Matched moving joints ↑ | 97.15% | **97.51%** |
| Motion classification ↑ | **94.48%** | 93.77% |
| Revolute axis angular error ↓ | 10.459° | **6.639°** |
| Revolute line distance ↓ | 0.04212 | **0.03603** |
| Revolute range L1 ↓ | **0.002856 rad** | 0.004297 rad |
| Prismatic axis angular error ↓ | 18.858° | **8.966°** |
| Prismatic range L1 ↓ | 0.08372 | **0.06432** |

This supports better axis geometry, with tradeoffs in classification and revolute range. The historical dataset root no longer exists, so identification with the current dataset 1 is inferred from matching counts, sample names, joint counts and project progression; historical byte equality cannot be established. The files also do not preserve every evaluation setting or a source-code snapshot, so this is a comparison of saved evidence rather than a freshly controlled benchmark.

Additional saved `2poses_all2` combined-test metrics: **75.89% segmentation mIoU**, **88.04% point accuracy**, **0.6675 bounding-box GIoU**, **94.14% hierarchy edge F1**, **96.997% hierarchy edge accuracy**, and **87.67% exact hierarchy match**. Dataset-1 / dataset-2 mIoU are 74.16% / 79.35%. Dataset 2 has 99.57% motion classification, but revolute angular error remains 17.13°, compared with 6.64° on dataset 1.

The evaluator matches parts by IoU. Unmatched moving joints count as classification failures, while axis/range errors are computed for matched joints; invalid angular values are excluded from their averages. Distances and prismatic ranges are in normalized object coordinates, not meters. Angular errors are degrees; revolute range L1 is radians. A reported average `count: 1.0` is an artifact of averaging per-joint count records, not the number of evaluated joints: there are 562 dataset-1 and 233 dataset-2 moving joints.

## Where the data is now

Training-ready cached data:

```text
/home/aburaidah/particulate/data/
  dataset1_4k_points_partfield/{train,val,test}/samples/*.npz
  dataset2_4k_points_partfield/{train,val,test}/samples/*.npz
```

The corresponding `dataset1_4k_points/` and `dataset2_4k_points/` directories hold the point-cloud datasets before feature caching. `data/dataset/` is another 900/200/200 dataset tree, but is not the path recorded by the later runs. `2poses` records `/home/aburaidah/particulate/dataset_4k_points_partfield/...`, which no longer exists; current dataset 1 is its likely relocated counterpart.

Each split also has `dataset_info.json`, `manifest.txt`, and `staging/articraft_fit/<object>/model.urdf` with mesh assets. All 1,900 NPZ `object_path` strings still point into the older `/home/aburaidah/Articulated_object_simulation-main/data/dataset/...` tree and are missing there. **Every corresponding staged URDF exists inside the current cached dataset tree.** The generator metadata names `/home/aburaidah/Articraft-10K` as the source collection and `mesh-sampling` as the point source. These are simulated/generated two-pose mesh samples, rather than the real scans implied by some generic schema descriptions.

### File and model input format

Each sample is one NumPy `.npz` archive containing two poses, `start` and `end`, with a shared normalization center and reciprocal-longest-side scale. Observed coordinates span [-0.5, 0.5]. Let P be the actual part count, including the fixed base:

| Stored field | Shape | Dtype / meaning |
|---|---|---|
| `pose_keys` | (2,) | Strings `start`, `end` |
| `points_start`, `points_end` | (4096, 3) each | float32 XYZ |
| `normals_start`, `normals_end` | (4096, 3) each | float32 surface normals |
| `partfield_features_start`, `_end` | (4096, 448) each | float16 cached descriptors |
| `part_ids_start`, `_end` | (4096,) each | int16 contiguous part labels |
| `num_valid_parts` | scalar | int16 |
| `bone_structure` | (P-1, 2) | int16 directed parent-child edges |
| `part_structure_matrix` | (P, P) | Boolean adjacency |
| `gt_part_motion_class_start`, `_end` | (P,) | int8: 0 fixed, 1 revolute, 2 prismatic |
| `gt_revolute_plucker_*` | (P, 6) | float32 axis representation |
| `gt_prismatic_axis_*` | (P, 3) | float32 translation direction |
| `gt_revolute_range_*`, `gt_prismatic_range_*` | (P, 2) | float32 pose-relative cached ranges |
| `joint_limits_*` | (P, 2) | float32 absolute limits |
| `gt_closest_point_on_axis_*` | (4096, 3) | float32 per-point motion target |

Other fields retain joint states, world-space axes/origins, mesh transforms and source metadata. The current loader **overrides the cached pose-relative range targets with `joint_limits_start`**: revolute limits remain radians and prismatic limits are multiplied by `normalization_scale` to match normalized geometry.

For each training example, the loader prepares 4,096 encoder points and independently samples **2,048 decoder points per pose**, guaranteeing at least 64 sampled points per part. Training sampling varies; validation sampling is deterministic by seed and index. Features are loaded from cache and converted to float32, so the PartField feature extractor is not trained or run online in these runs. With batch size 3, each pose supplies XYZ/normals of shape `(3,2048,3)` and features `(3,2048,448)`.

The network embeds both poses, fuses pose-2 geometry/features into pose 1 through cross-attention, and predicts pose-1 articulation. Targets are supervised from pose 1; there is no required cross-pose point correspondence. The loader uses both poses' part labels to stratify sampling. Part targets and adjacency are padded to 16 parts.

### Dataset statistics measured from every file

| Dataset / split | Samples | Unique source objects | Mean parts | Revolute joints | Prismatic joints | Cached NPZ size |
|---|---:|---:|---:|---:|---:|---:|
| Dataset 1 train | 900 | 152 | 3.670 | 2,383 | 20 | 5.828 GiB |
| Dataset 1 val | 200 | 33 | 3.835 | 566 | 1 | 1.294 GiB |
| Dataset 1 test | 200 | 38 | 3.810 | 546 | 16 | 1.295 GiB |
| Dataset 2 train | 400 | 70 | 3.245 | 315 | 583 | 2.582 GiB |
| Dataset 2 val | 100 | 16 | 3.360 | 98 | 138 | 0.646 GiB |
| Dataset 2 test | 100 | 17 | 3.330 | 81 | 152 | 0.645 GiB |

The combined set contains **1,900 two-pose samples from 326 distinct object IDs**, 15,564,800 stored XYZ points, and **12.290 GiB** of cached NPZ files, excluding staging meshes and the uncached copies. Joint counts above count each reference-pose part once, rather than counting both poses as independent joints.

Combined training part-count distribution: **28 two-part, 714 three-part, 387 four-part, and 171 five-part** samples. All samples across all splits have 2–5 parts, with at least 256 stored points per part per pose. Thus the model's 16-part capacity is substantially larger than the structures represented here.

Dataset 1 training categories inferred from staged object names:

| Object family | Training samples |
|---|---:|
| Articulated task lamp | 138 |
| Serial elbow arm | 126 |
| Studio spotlight on yoke | 123 |
| Cantilever articulated arm | 113 |
| Robotic arms | 98 |
| Monitor mount | 74 |
| Astronomical telescope on tripod | 74 |
| TV wall mount | 73 |
| CCTV mast with pan/tilt head | 69 |
| Ring light on stand | 12 |

Dataset 2 adds orthogonal XY stages (128 training samples), XYZ Cartesian stages (87), articulated laptop stands (87), and azimuth/elevation dishes (98). The generator groups some of dataset 1's families under broader category names such as `robotic_arm`, `wall_mounts`, and `spotlight_and_ringlight`.

### Data quality and interpretation

- No object-ID overlap between splits, and no identical two-pose XYZ pairs across splits. This checks exact object identifiers and exact geometry, not similarity between procedural designs.
- Repeated pose samples from the same source object are common. Dataset 1 has 2 repeated exact geometry pairs beyond unique pairs in training, 2 in validation, and 1 in test. Dataset 2's geometry pairs are all unique within each split.
- All 3,800 pose point clouds/normals are finite; all cached feature headers have the expected `(4096,448)` float16 shape. The audit checks feature metadata, not every cached feature value.
- Every topology is the sequential chain `0→1→…→P-1`; there are no branched training examples. Strong hierarchy metrics therefore do not establish performance on arbitrary trees.
- **Every revolute joint has the same absolute limit pair `[0, π/2]`.** Very low revolute-range error partly reflects this limited target diversity; it does not demonstrate prediction of varied physical joint limits.
- The original dataset has severe motion imbalance: prismatic joints are 0.83% of moving training joints, and validation contains just one. Combined training has 2,698 revolute and 603 prismatic joints, about 81.73% / 18.27%.
- Dataset 1 validation has no ring-light samples, despite 12 in training and 7 in test.

## Practical checkpoint choice

For motion geometry, start by examining `2poses_all2/best_model_motion.pt` (epoch 38). For the overall weighted training objective, use its `best_model.pt` (epoch 15). For segmentation/hierarchy, the combined-data validation histories favor `2poses_all`, although it did not save separate task minima and its only best-total model is epoch 11.

The existing test numbers describe the final checkpoints, so they do not prove which of these best checkpoints wins on test data. A controlled evaluation of the candidate checkpoints with identical data and settings remains necessary to establish that ranking. The saved evidence already supports the broader motion coverage and axis improvements of `2poses_all2`, while clearly showing its task tradeoffs and late overfitting.

## Reproducible artifacts

- `audit.json`: exact run summaries, per-split statistics, overlap checks and reaggregated test subsets.
- `samples.csv`: dataset/split/object/category/part/motion counts for every sample.
- `validation_curves.png`: validation histories with unweighted task groups and equal-weight totals.
- `audit.py`: reproduces the audit and plot using the existing `serial_arti` Python environment:

```bash
MPLCONFIGDIR=/tmp/particulate-matplotlib \
  /home/aburaidah/miniconda3/envs/serial_arti/bin/python \
  analysis/training_review/audit.py
```
