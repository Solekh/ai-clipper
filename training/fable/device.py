"""GPU / device selection, shared by every neural model and by XGBoost.

Order of preference: CUDA (NVIDIA, self-hosted workstation or cloud) -> MPS (Apple) -> CPU.
Override with FABLE_DEVICE=cpu|cuda|cuda:1|mps.
"""
import os
import platform
import time


def pick_device(verbose=False):
    import torch
    want = os.environ.get("FABLE_DEVICE")
    if want:
        dev = torch.device(want)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    if verbose:
        print(describe_device(dev))
    return dev


def describe_device(dev=None):
    import torch
    dev = dev or pick_device()
    lines = [f"PyTorch {torch.__version__} | python {platform.python_version()} | device: {dev}"]
    if dev.type == "cuda":
        i = dev.index or 0
        p = torch.cuda.get_device_properties(i)
        lines.append(f"  GPU: {p.name}, {p.total_memory / 2**30:.1f} GiB, CUDA {torch.version.cuda}, "
                     f"cuDNN {torch.backends.cudnn.version()}, bf16 {'yes' if torch.cuda.is_bf16_supported() else 'no'}")
    elif dev.type == "cpu":
        lines.append(f"  CPU threads: {torch.get_num_threads()}  (set FABLE_DEVICE=cuda on a GPU machine)")
    return "\n".join(lines)


def xgb_device():
    """'cuda' if XGBoost can use the GPU, else 'cpu'."""
    try:
        import torch
        if torch.cuda.is_available() and os.environ.get("FABLE_DEVICE", "cuda").startswith("cuda"):
            return "cuda"
    except ImportError:
        pass
    return "cpu"


def amp_dtype(dev):
    import torch
    if dev.type == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return None


def benchmark(dev=None, n=20000, d=200, steps=50):
    """Tiny matmul / MLP benchmark so a new machine can be checked in one command."""
    import torch
    dev = dev or pick_device()
    x = torch.randn(n, d, device=dev)
    w = torch.randn(d, d, device=dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.time()
    for _ in range(steps):
        x = torch.relu(x @ w) * 0.01
    if dev.type == "cuda":
        torch.cuda.synchronize()
    el = time.time() - t
    return f"{steps} x ({n}x{d})@({d}x{d}) on {dev}: {el:.3f} s  ({2 * n * d * d * steps / el / 1e9:.0f} GFLOP/s)"
