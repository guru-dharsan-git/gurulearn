"""
Hardware selection for gurulearn: NVIDIA CUDA, AMD ROCm, Apple MPS, Intel XPU or CPU.

Every deep-learning model in gurulearn picks its device through
:func:`get_device`, so the same code runs on any machine:

    >>> import gurulearn as gl
    >>> gl.gpu_info()                 # what does this machine have?
    >>> gl.ImageClassifier(device="rocm")   # or "amd", "gpu", "cuda:1", "cpu", "auto"

AMD GPUs (ROCm)
---------------
PyTorch's ROCm build talks to AMD GPUs through HIP but keeps the ``torch.cuda``
API, so an AMD card shows up as device ``"cuda"`` and ``torch.version.hip`` is
set. gurulearn detects that and reports the backend as ``"rocm"``. Install the
ROCm build of PyTorch (see https://pytorch.org/get-started/locally/), e.g.::

    pip install torch torchvision --index-url https://download.pytorch.org/whl/rocm6.4

For the TensorFlow-based audio model, install ``tensorflow-rocm`` instead of
``tensorflow``. Consumer Radeon cards that ROCm does not officially list can
often be used by setting ``HSA_OVERRIDE_GFX_VERSION`` (for example ``10.3.0`` for
RDNA2 or ``11.0.0`` for RDNA3) before Python starts.

The environment variable ``GURULEARN_DEVICE`` overrides the automatic choice
(for example ``GURULEARN_DEVICE=cpu``).
"""

from __future__ import annotations

import os
from typing import Any

# Names people use for "the GPU, whatever kind it is".
_GPU_ALIASES = {"gpu", "cuda", "rocm", "hip", "amd", "nvidia"}


def _torch():
    try:
        import torch
        return torch
    except Exception:
        return None


def torch_backend(torch_module: Any = None) -> str:
    """Return the accelerator PyTorch can use: rocm, cuda, mps, xpu or cpu."""
    torch = torch_module or _torch()
    if torch is None:
        return "cpu"
    try:
        if torch.cuda.is_available():
            return "rocm" if getattr(torch.version, "hip", None) else "cuda"
    except Exception:
        pass
    try:
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and xpu.is_available():
            return "xpu"
    except Exception:
        pass
    try:
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return "mps"
    except Exception:
        pass
    return "cpu"


def is_rocm() -> bool:
    """True when the installed PyTorch is a ROCm (AMD) build."""
    torch = _torch()
    return bool(torch is not None and getattr(torch.version, "hip", None))


def resolve_device_name(device: Any = None, torch_module: Any = None) -> str:
    """Turn a user device request into a string torch understands.

    ``None``/``"auto"`` picks the best available accelerator. ``"rocm"``,
    ``"amd"``, ``"hip"``, ``"gpu"`` and ``"nvidia"`` all mean the CUDA/HIP
    device (with an optional ``:index``). Anything else is passed through.
    """
    torch = torch_module or _torch()
    if device is None or (isinstance(device, str) and device.strip().lower() in {"", "auto"}):
        env = os.environ.get("GURULEARN_DEVICE", "").strip()
        if env and env.lower() != "auto":
            return resolve_device_name(env, torch)
        backend = torch_backend(torch)
        return "cuda" if backend in {"cuda", "rocm"} else backend
    if not isinstance(device, str):
        return str(device)  # e.g. a torch.device
    name = device.strip().lower()
    base, _, index = name.partition(":")
    if base in _GPU_ALIASES:
        if torch is None or not torch.cuda.is_available():
            raise RuntimeError(
                f"device={device!r} was requested but PyTorch sees no GPU. "
                "For AMD cards install the ROCm build of PyTorch "
                "(pip install torch --index-url https://download.pytorch.org/whl/rocm6.4); "
                "for NVIDIA install a CUDA build. Call gurulearn.gpu_info() to check."
            )
        if base in {"rocm", "hip", "amd"} and not getattr(torch.version, "hip", None):
            raise RuntimeError(f"device={device!r} needs the ROCm build of PyTorch, "
                               "but this PyTorch is a CUDA build.")
        if base == "nvidia" and getattr(torch.version, "hip", None):
            raise RuntimeError("device='nvidia' was requested but this PyTorch is a ROCm build.")
        return f"cuda:{index}" if index else "cuda"
    return name


def get_device(device: Any = None):
    """Return a ``torch.device`` for *device* (see :func:`resolve_device_name`)."""
    import torch
    return torch.device(resolve_device_name(device, torch))


def is_gpu(device: Any) -> bool:
    """True for CUDA and ROCm devices (both have ``type == 'cuda'`` in torch)."""
    return getattr(device, "type", str(device).split(":")[0]) == "cuda"


def supports_amp(device: Any) -> bool:
    """Whether float16 mixed precision with a GradScaler is worthwhile here.

    True on NVIDIA and AMD GPUs. MPS/XPU/CPU train in full precision.
    """
    return is_gpu(device)


def device_label(device: Any) -> str:
    """Human-friendly description, e.g. ``cuda:0 (AMD ROCm 6.4, Radeon RX 7900 XTX)``."""
    torch = _torch()
    text = str(device)
    if torch is None or not is_gpu(device):
        return text
    try:
        idx = getattr(device, "index", None)
        idx = torch.cuda.current_device() if idx is None else idx
        gpu = torch.cuda.get_device_name(idx)
    except Exception:
        gpu = "GPU"
    hip = getattr(torch.version, "hip", None)
    stack = f"AMD ROCm {hip}" if hip else f"NVIDIA CUDA {getattr(torch.version, 'cuda', '') or ''}".strip()
    return f"{text} ({stack}, {gpu})"


def _tensorflow_info() -> dict[str, Any]:
    try:
        import tensorflow as tf
    except Exception:
        return {"installed": False}
    try:
        gpus = [d.name for d in tf.config.list_physical_devices("GPU")]
    except Exception:
        gpus = []
    build = {}
    try:
        build = dict(tf.sysconfig.get_build_info())
    except Exception:
        pass
    rocm = bool(build.get("is_rocm_build")) or "rocm" in tf.__version__.lower()
    return {"installed": True, "version": tf.__version__, "gpus": gpus,
            "backend": ("rocm" if rocm else "cuda") if gpus else "cpu"}


def gpu_info(verbose: bool = True) -> dict[str, Any]:
    """Describe the accelerators gurulearn can use on this machine.

    Returns a dict with a ``torch`` and a ``tensorflow`` section and prints a
    short summary (with install hints) when *verbose* is true.
    """
    torch = _torch()
    info: dict[str, Any] = {"torch": {"installed": torch is not None}}
    if torch is not None:
        backend = torch_backend(torch)
        t: dict[str, Any] = {
            "installed": True, "version": torch.__version__, "backend": backend,
            "hip": getattr(torch.version, "hip", None), "cuda": getattr(torch.version, "cuda", None),
            "devices": [],
        }
        if backend in {"cuda", "rocm"}:
            for i in range(torch.cuda.device_count()):
                try:
                    p = torch.cuda.get_device_properties(i)
                    t["devices"].append({
                        "index": i, "name": p.name,
                        "memory_gb": round(p.total_memory / 1024 ** 3, 1),
                        "arch": getattr(p, "gcnArchName", None) or f"sm_{p.major}{p.minor}",
                    })
                except Exception:
                    t["devices"].append({"index": i, "name": torch.cuda.get_device_name(i)})
        t["default_device"] = resolve_device_name(None, torch)
        info["torch"] = t
    info["tensorflow"] = _tensorflow_info()

    if verbose:
        t = info["torch"]
        if not t["installed"]:
            print("PyTorch: not installed (pip install gurulearn[vision])")
        else:
            names = {"rocm": f"AMD ROCm {t['hip']}", "cuda": f"NVIDIA CUDA {t['cuda']}",
                     "mps": "Apple Metal (MPS)", "xpu": "Intel XPU", "cpu": "CPU only"}
            print(f"PyTorch {t['version']}: {names[t['backend']]} -> default device '{t['default_device']}'")
            for d in t["devices"]:
                mem = f", {d['memory_gb']} GB" if "memory_gb" in d else ""
                arch = f", {d['arch']}" if d.get("arch") else ""
                print(f"  [{d['index']}] {d['name']}{mem}{arch}")
            if t["backend"] == "cpu":
                if t["hip"]:
                    print("  ROCm build found but no GPU visible: check `rocm-smi`, that your user is in the "
                          "'render' and 'video' groups, and try HSA_OVERRIDE_GFX_VERSION for consumer Radeon cards.")
                else:
                    print("  Tip: AMD GPU? pip install torch torchvision --index-url "
                          "https://download.pytorch.org/whl/rocm6.4")
        tf_ = info["tensorflow"]
        if tf_["installed"]:
            gpus = ", ".join(tf_["gpus"]) or "no GPU"
            print(f"TensorFlow {tf_['version']}: {tf_['backend']} ({gpus})")
            if not tf_["gpus"] and is_rocm():
                print("  Tip: for AMD GPUs with the audio model, pip install tensorflow-rocm")
    return info
