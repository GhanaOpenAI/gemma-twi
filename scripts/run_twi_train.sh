#!/usr/bin/env bash
set -euo pipefail
cd /mnt/volume_d2wey28/projects/nkrane-ghana-gemma
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -u train.py \
  --base-model AfriSpeech/gemma-3-1b-translate-sft-best \
  --tokenizer /mnt/volume_d2wey28/projects/nkrane-ghana-gemma/tokenizer \
  --train-dir /mnt/volume_d2wey28/projects/nkrane-ghana-gemma/data/train \
  --val-dir /mnt/volume_d2wey28/projects/nkrane-ghana-gemma/data/val \
  --output-dir /mnt/volume_d2wey28/projects/nkrane-ghana-gemma/checkpoints_twi \
  --hf-repo ghanaopenai/gemma-3-1b-ghana-mt-twi \
  --resume /mnt/volume_d2wey28/projects/nkrane-ghana-gemma/checkpoints_twi/step_5000 \
  --device cuda:0 \
  --batch-size 16 \
  --grad-accum 4 \
  --max-seq-len 1024 \
  --lr 3e-5 \
  --weight-decay 0.01 \
  --warmup-steps 500 \
  --epochs 20.0 \
  --epoch-examples 615094 \
  --patience-ratio 1.0 \
  --eval-every 5000 \
  --save-every 5000 \
  --eval-batches 40 \
  --eval-micro-batch 16 \
  --metric-samples 96 \
  --metric-batch-size 8 \
  --metric-max-new-tokens 128
