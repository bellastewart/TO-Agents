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

### pyFANTOM
pyFANTOM is included as a submodule. If you cloned without `--recurse-submodules`, run:
```bash
git submodule update --init --recursive
```
