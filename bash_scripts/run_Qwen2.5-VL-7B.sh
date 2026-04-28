#!/bin/bash
source ~/.bashrc
conda deactivate
conda activate vllm

export CUDA_VISIBLE_DEVICES=0
export HF_HOME=$SCRATCH/huggingface
export HUGGINGFACE_HUB_CACHE=$SCRATCH/huggingface/hub

python -m vllm.entrypoints.openai.api_server \
  --model Qwen/Qwen2.5-VL-7B-Instruct \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 8000 \
  --max-model-len 32768 \
  --limit-mm-per-prompt '{"image": 4, "video": 0}'
