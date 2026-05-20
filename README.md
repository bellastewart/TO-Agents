# TO-Agents

## Abstract

Topology optimization can generate efficient structures, but designers often must manually translate qualitative intent, such as desired visual style, product experience, or manufacturability into solver settings that are not directly tied to those preferences. We present TO-Agents, a multi-agent AI framework that connects natural-language design intent with iterative topology optimization. The framework converts a human-provided problem description into validated solver inputs, runs a topology optimization solver, renders the resulting 3D topology, and uses multiview vision-language reasoning with an independent judge agent to critique each result and revise solver parameters. We evaluate the framework on two long-horizon design tasks: a cantilever beam benchmark and a phone-stand product design. In both tasks, the designer specifies an aesthetic preference for hierarchically branched structures inspired by natural tree morphologies, and the system performs four revision cycles across ten independent replicates. TO-Agents produces at least one preference-aligned design in 60% of trials for each case study, corresponding to up to 6x more successful trials than an ablated pipeline without visual or historical feedback. Judge scores and human evaluations show that the pipeline can identify effective parameter levers, recover from poor revisions, and expand design exploration. A manufacturing agent further post-processes top-ranked designs for additive manufacturing, enabling end-to-end intent-to-prototype design. We also identify failure modes, including overshooting, selective memory, misplaced tools, and incorrect parameter reasoning. These results suggest that agentic topology optimization can shift designers from low-level parameter tuning toward higher-level specification of form and function, while highlighting safeguards needed for reliable autonomous engineering design.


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
