# TO-Agents

## Getting Started

```bash
git clone --recurse-submodules https://github.com/bellastewart/TO-Agents.git
cd TO-Agents
pip install -r requirements.txt
```

## Additional Setup

After installing requirements, a couple extra steps are needed:

### Playwright browser
Playwright needs to download Chromium separately:
```bash
playwright install chromium
```

### CUDA
This project uses `cupy-cuda12x` and `torch` with CUDA support, which require **CUDA 12.x** installed on your system. If you have a different CUDA version or no GPU, you'll need to install compatible versions of these packages manually.

### Qwen models (vLLM environment)
Running the Qwen models requires a separate conda environment with vLLM and a matching CUDA/torch stack. Use `requirements_vllm_h100.txt`:

```bash
conda create -n vllm_h100 python=3.10 -y
conda activate vllm_h100
pip install -r requirements_vllm_h100.txt
```

**GPU compatibility:** Built for H100 (sm_90). Also works on A100 (sm_80) and L40S/Ada (sm_89). Not compatible with V100 (sm_70). FP8 kernels and FlashAttention-3 are H100-only; on A100 use bf16/fp16 or AWQ/GPTQ quantization.

### pyFANTOM
pyFANTOM is included as a submodule. If you cloned without `--recurse-submodules`, run:
```bash
git submodule update --init --recursive
```
