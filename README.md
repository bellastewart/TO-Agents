# TO-Agents

## Getting Started

```bash
git clone --recurse-submodules https://github.com/bellastewart/TO-Agents.git
cd TO-Agents
```

### pyFANTOM
pyFANTOM is included as a submodule. If you cloned without `--recurse-submodules`, run:
```bash
git submodule update --init --recursive
```

## Environment 

Recreate the environment following these steps 
```bash
# Create and activate a conda env at an absolute prefix
# (replace /path/to/TO-Agents with wherever your repo / env should live)
conda create --prefix /path/to/TO-Agents python=3.10 -y
conda activate /path/to/TO-Agents
conda config --set env_prompt '({name})'

# Torch from the CUDA 12.4 index
pip install torch==2.5.1 torchvision==0.20.1 torchaudio==2.5.1 \
    --index-url https://download.pytorch.org/whl/cu124

# Everything else (numpy/scipy/etc.) from the locked requirements
pip install -r /path/to/TO-Agents/requirements-lock-simplified.txt

# scikit-sparse Python package (precompiled wheel shipped with pyFANTOM)
cd /path/to/TO-Agents/pyFANTOM
pip install scikit-sparse-wheels/scikit_sparse-0.4.16-cp310-cp310-linux_x86_64.whl

# CHOLMOD/SuiteSparse system library that the wheel links against
conda install -c conda-forge suitesparse -y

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
With this environment you can run the bash scripts to launch Qwen/Gemma models. Launching both models is required before you can run the TO_stand notebooks. For memory purposes, launch models to a GPU device separate from the one used for the pipeline. 

**GPU compatibility:** Built for H100 (sm_90). Also works on A100 (sm_80) and L40S/Ada (sm_89). Not compatible with V100 (sm_70). FP8 kernels and FlashAttention-3 are H100-only; on A100 use bf16/fp16 or AWQ/GPTQ quantization.

Once models are running you can launch the pipeline with this notebook: 

```bash
TO_stand.ipynb 
```
to get started. 