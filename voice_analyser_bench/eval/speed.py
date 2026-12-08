"""Inference speed: a model's real-time factor (seconds of compute per second of audio) through the adapter, on 30 s
of white noise at its default window (moved here by D-213 from voice-analyser's `scripts/analysis/bench_infer.py`).

    python -m voice_analyser_bench.eval.speed CKPT [--devices cuda,cpu] [--threads 4] [--seconds 30] [--repeats 3]

One warm-up pass, then the mean over the repeats. Timings depend on the machine and on what else is running: report
them with both. On ROCm the first pass of a new input shape also pays for kernel search (MIOPEN_FIND_MODE=FAST
shortens it), which the warm-up absorbs.
"""

from __future__ import annotations

import sys
import time

import numpy as np


def rtf(ckpt: str, device: str = "cpu", threads: int = 4, seconds: float = 30.0, repeats: int = 3) -> float:
    import torch

    from ..model import analyse, load_model

    torch.set_num_threads(threads)
    dev = torch.device(device)
    x = np.random.default_rng(0).standard_normal(int(16000 * seconds)).astype(np.float32) * 0.1
    m = load_model(ckpt, dev)
    analyse(m, x, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(repeats):
        analyse(m, x, dev)
    if dev.type == "cuda":
        torch.cuda.synchronize()
    return (time.perf_counter() - t) / (repeats * seconds)


def main(argv: list[str]) -> int:
    import argparse

    p = argparse.ArgumentParser(prog="python -m voice_analyser_bench.eval.speed", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("--devices", default="cuda,cpu")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args(argv)
    for d in a.devices.split(","):
        print(f"  infer {d}: RTF {rtf(a.ckpt, d, a.threads, a.seconds, a.repeats):.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
