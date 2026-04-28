#!/bin/bash
source ~/.bashrc
conda deactivate
conda activate vllm
export CUDA_VISIBLE_DEVICES=1,2
export HF_HOME=$SCRATCH/huggingface
export HUGGINGFACE_HUB_CACHE=$SCRATCH/huggingface/hub
python -m vllm.entrypoints.openai.api_server \
  --model google/gemma-3-27b-it \
  --host 0.0.0.0 \
  --port 8001 \
  --dtype bfloat16 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --tensor-parallel-size 2
