#!/bin/bash
source ~/.bashrc
conda deactivate
conda activate vllm_h100
export CUDA_VISIBLE_DEVICES=2
export HF_HOME=/home/istewart/orcd/pool/.cache/huggingface
python -m vllm.entrypoints.openai.api_server \
  --model google/gemma-3-27b-it \
  --host 0.0.0.0 \
  --port 8001 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.95
