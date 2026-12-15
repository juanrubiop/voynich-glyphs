"""Compute device selection and a GPU self-check.

The pilot layers are classical image processing; torch and the GPU are an
optional extra (``pip install -e .[gpu]``) set up now so later layers can use
them without re-plumbing.

    python -m voynich_glyphs.compute --config configs/pilot.yaml
"""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Any

from voynich_glyphs.config import Config

BENCH_N = 4096
BENCH_REPS = 10


def seed_everything(seed: int) -> None:
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def resolve_device(cfg: Config) -> str:
    """Return "cuda" or "cpu" according to ``compute.device``."""
    want = cfg["compute"]["device"]
    if want == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError:
        if want == "cuda":
            raise RuntimeError("compute.device is 'cuda' but torch is not installed (pip install -e .[gpu])")
        return "cpu"
    if torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(cfg["compute"]["gpu_memory_fraction"])
        return "cuda"
    if want == "cuda":
        raise RuntimeError("compute.device is 'cuda' but no CUDA device is available")
    return "cpu"


def report(cfg: Config) -> dict[str, Any]:
    out: dict[str, Any] = {"config_device": cfg["compute"]["device"]}
    try:
        import torch
    except ImportError:
        out["torch"] = None
        out["device"] = resolve_device(cfg)
        return out
    out["torch"] = torch.__version__
    out["cuda_build"] = torch.version.cuda
    out["cuda_available"] = torch.cuda.is_available()
    out["device"] = resolve_device(cfg)
    if out["device"] == "cuda":
        props = torch.cuda.get_device_properties(0)
        free, total = torch.cuda.mem_get_info()
        out.update(
            gpu=props.name,
            compute_capability=f"{props.major}.{props.minor}",
            memory_total_gib=round(total / 2**30, 2),
            memory_free_gib=round(free / 2**30, 2),
            cudnn=torch.backends.cudnn.version(),
            bf16_supported=torch.cuda.is_bf16_supported(),
        )
        seed_everything(cfg["project"]["random_seed"])
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            a = torch.randn(BENCH_N, BENCH_N, device="cuda", dtype=dtype)
            b = torch.randn(BENCH_N, BENCH_N, device="cuda", dtype=dtype)
            a @ b
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(BENCH_REPS):
                a @ b
            torch.cuda.synchronize()
            dt = (time.perf_counter() - t0) / BENCH_REPS
            out[f"matmul_tflops_{str(dtype).split('.')[-1]}"] = round(2 * BENCH_N**3 / dt / 1e12, 1)
            del a, b
        torch.cuda.empty_cache()
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    args = ap.parse_args(argv)
    print(json.dumps(report(Config.load(args.config)), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
