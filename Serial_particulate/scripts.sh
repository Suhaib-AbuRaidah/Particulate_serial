# Training script for Serial3 dataset
python Serial_particulate/train.py \
  --train-dir data/Serial3/train \
  --val-dir data/Serial3/val \
  --output-dir training_outputs/Serial3 \
  --device cuda:1 \
  --batch-size 1 \
  --precision bf16

# Inference script for Serial3 dataset
python Serial_particulate/infer.py \
  --input_pointcloud data/Serial3_unseen/test/samples/00000001.npz \
  --ckpt_path training_outputs/Serial3/best_model.pt \
  --output_dir inference_outputs/Serial3 \
  --device cuda

# Training script for Serial3 dataset with canonical local coordinate frames
python Serial_particulate/train_canonical.py \
  --train-dir data/Serial3/train \
  --val-dir data/Serial3/val \
  --output-dir training_outputs/Serial3_canonical \
  --device cuda:1 \
  --batch-size 1 \
  --precision bf16

# Evaluation script for Serial3 dataset
python Serial_particulate/evaluation.py \
  --data-dir data/Serial3/test \
  --ckpt-path training_outputs/Serial3/best_model.pt \
  --prediction-frame global \
  --output-json evaluation_outputs/Serial3_metrics.json \
  --device cuda

# Evaluation script for Serial3 dataset with canonical local coordinate frames
python Serial_particulate/evaluation.py \
  --data-dir data/Serial3/test \
  --ckpt-path training_outputs/Serial3_canonical/best_model.pt \
  --output-json evaluation_outputs/Serial3_canonical_metrics.json \
  --device cuda

python Serial_particulate/infer_2p.py \
  --input_pointcloud data/dataset1_4k_points/test/samples \
  --ckpt_path training_outputs/2poses_all2/latest_model.pt \
  --geometry "mesh" \
  --device cuda:0

python Serial_particulate/train_2p.py \
--output-dir training_outputs/2poses_all2 \
--train-dir "data/dataset*_4k_points_partfield/train/samples" \
--val-dir "data/dataset*_4k_points_partfield/val/samples" \
--feature-source cached \
--encoder-points 4096

python Serial_particulate/evaluation_2p.py \
--ckpt-path training_outputs/2poses_all2/latest_model.pt \
--data-dir "data/dataset*_4k_points_partfield/test/samples" \
--feature-source cached \
--encoder-points 4096 \
--device "cuda:0"
