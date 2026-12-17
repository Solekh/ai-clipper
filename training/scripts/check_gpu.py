"""Check that the GPU is usable and how fast it is.

  python scripts/check_gpu.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fable.device import pick_device, describe_device, benchmark, xgb_device  # noqa: E402

dev = pick_device()
print(describe_device(dev))
print("XGBoost device:", xgb_device())
print(benchmark(dev))
if dev.type == "cpu":
    print("\nNo GPU found. See GPU_SETUP.md (self-hosted CUDA workstation is the intended target).")
else:
    import torch
    free, total = torch.cuda.mem_get_info() if dev.type == "cuda" else (0, 0)
    if total:
        print(f"free GPU memory: {free / 2**30:.1f} / {total / 2**30:.1f} GiB")
    print("\nGPU OK. Run: bash scripts/run_all.sh")
