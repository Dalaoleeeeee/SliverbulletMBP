#!/bin/bash
set -euo pipefail

# Mirror endpoint for faster access in China.
export HF_ENDPOINT=https://hf-mirror.com

# Local dataset directory (replaced for your machine).
dataset_dir="/Users/dalaolee/SliverBullet/data"
mkdir -p "${dataset_dir}"

# Pretrain dataset: seq-monkey
# Requires: pip install modelscope
modelscope download \
  --dataset ddzhu123/seq-monkey \
  mobvoi_seq_monkey_general_open_corpus.jsonl.tar.bz2 \
  --local_dir "${dataset_dir}"

# Extract pretrain corpus.
tar -xvf "${dataset_dir}/mobvoi_seq_monkey_general_open_corpus.jsonl.tar.bz2" -C "${dataset_dir}"

# SFT dataset: BelleGroup/train_3.5M_CN
# Requires: pip install huggingface_hub
huggingface-cli download \
  --repo-type dataset \
  --resume-download \
  BelleGroup/train_3.5M_CN \
  --local-dir "${dataset_dir}/BelleGroup"
