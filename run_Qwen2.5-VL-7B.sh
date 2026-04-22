#!/bin/bash
source ~/.bashrc
conda deactivate
conda activate vllm_h100

export CUDA_VISIBLE_DEVICES=0

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000
