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

python Serial_particulate/infer.py \
  --input_pointcloud data/Serial3/test/samples/00000002.npz \
  --ckpt_path training_outputs/Serial3_canonical/best_model.pt \
  --output_dir inference_outputs/Serial3 \
  --device cuda \
  --canonical