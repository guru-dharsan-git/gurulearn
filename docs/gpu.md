# GPUs: NVIDIA, AMD ROCm, Apple and Intel

gurulearn's deep-learning models (`ImageClassifier`, OCR) pick the best device automatically:
NVIDIA CUDA, AMD ROCm, Apple Silicon (MPS), Intel XPU, then CPU.

```python
import gurulearn as gl
gl.gpu_info()
# PyTorch 2.16.0+rocm6.4: AMD ROCm 6.4 -> default device 'cuda'
#   [0] AMD Radeon RX 7900 XTX, 24.0 GB, gfx1100
```

## AMD GPUs (ROCm)

1. Install ROCm for your GPU on Linux (or WSL2), following AMD's guide.
2. Install the ROCm build of PyTorch, then gurulearn:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4
pip install "gurulearn[vision]"
```

3. Train as usual. PyTorch exposes AMD GPUs through the familiar `cuda` device, so `device="auto"` just works:

```python
clf = gl.ImageClassifier()                 # auto
clf = gl.ImageClassifier(device="rocm")    # explicit: also "amd", "hip", "gpu", "rocm:1"
```

Mixed precision (`use_amp=True`) and pinned memory work on AMD GPUs too.

**Consumer Radeon cards** that ROCm doesn't list officially often work with
`export HSA_OVERRIDE_GFX_VERSION=11.0.0` (RDNA3, RX 7000) or `10.3.0` (RDNA2, RX 6000), set before Python starts.
If `gl.gpu_info()` says "ROCm build found but no GPU visible", check `rocm-smi` and that your user is in the `render` and `video` groups.

**Audio model (TensorFlow):** install `tensorflow-rocm` instead of `tensorflow`.

## Choosing a device

| `device=` | Meaning |
|---|---|
| `None` / `"auto"` | best available |
| `"rocm"`, `"amd"`, `"hip"` | AMD GPU (needs the ROCm build of PyTorch) |
| `"nvidia"` | NVIDIA GPU (needs a CUDA build) |
| `"gpu"`, `"cuda"`, `"cuda:1"` | whichever GPU PyTorch has |
| `"mps"`, `"xpu"`, `"cpu"` | Apple, Intel, CPU |

`GURULEARN_DEVICE=cpu` (or any value above) overrides the automatic choice for every model.
