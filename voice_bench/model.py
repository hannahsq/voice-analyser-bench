"""The model adapter (D-164): voice-bench scores a model through two functions it does not own.

An adapter is a module with

    load(checkpoint: str, device) -> model
    analyse(model, audio: np.ndarray, device, sr: int = 16000, window_frames: int | None = <its default>) -> dict

`analyse` returns per-frame tracks at a 10 ms hop: "f0" (Hz), "voiced_p", "sonorant_p", "formants" (Hz, frames x 4),
"bandwidths" (Hz, frames x 4), "formant_sigma_cents", and any extra keys the model has. `window_frames=None` asks for
a single pass over the whole clip (the reversal probe needs it).

The adapter is named by the environment variable VOICE_BENCH_ADAPTER (a module path), so worker processes inherit it.
voice-analyser sets it to its own adapter, `vocal_analysis.bench_adapter`, when imported.
"""

from __future__ import annotations

import importlib
import os

ENV = "VOICE_BENCH_ADAPTER"


def adapter():
    name = os.environ.get(ENV)
    if not name:
        raise RuntimeError(f"no model adapter: set {ENV} to a module with load(checkpoint, device) and "
                           "analyse(model, audio, device, ...) (see voice_bench/model.py)")
    return importlib.import_module(name)


def load_model(checkpoint, device):
    return adapter().load(str(checkpoint), device)


def analyse(model, audio, device, **kwargs):
    return adapter().analyse(model, audio, device, **kwargs)
