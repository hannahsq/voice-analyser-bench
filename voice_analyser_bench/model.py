"""The model adapter (D-164): voice-analyser-bench scores a model through two functions it does not own.

An adapter is a module with

    load(checkpoint: str, device) -> model
    analyse(model, audio: np.ndarray, device, sr: int = 16000, window_frames: int | None = <its default>) -> dict

`analyse` returns per-frame tracks at a 10 ms hop: "t" (s), "f0" (Hz), "voiced_p", "sonorant_p", "formants" (Hz,
frames x 4), "bandwidths" (Hz, frames x 4), "formant_sigma_cents", and any extra keys the model has.
`window_frames=None` asks for a single pass over the whole clip (the reversal probe needs it).

Optional attributes (D-164 amendment 1; they keep the gold sets' cache keys and descriptions as they were):

    DEFAULT_WINDOW: int | None           the window `analyse` uses by default (the cache key records it)
    load_with_info(checkpoint, device)   -> (model, info dict); info["step"] goes into the description
    version_tag() -> str                 appended to the checkpoint hash in cache keys (e.g. a precision tag)
    describe(checkpoint, step, version) -> str   a baseline description for reports

The adapter is named by the environment variable VOICE_ANALYSER_BENCH_ADAPTER (a module path), so worker processes inherit it.
voice-analyser sets it to its own adapter, `vocal_analysis.bench_adapter`, when imported.
"""

from __future__ import annotations

import importlib
import os

ENV = "VOICE_ANALYSER_BENCH_ADAPTER"


def adapter():
    name = os.environ.get(ENV)
    if not name:
        raise RuntimeError(f"no model adapter: set {ENV} to a module with load(checkpoint, device) and "
                           "analyse(model, audio, device, ...) (see voice_analyser_bench/model.py)")
    return importlib.import_module(name)


def load_model(checkpoint, device):
    return adapter().load(str(checkpoint), device)


def load_with_info(checkpoint, device) -> tuple[object, dict]:
    a = adapter()
    if hasattr(a, "load_with_info"):
        return a.load_with_info(str(checkpoint), device)
    return a.load(str(checkpoint), device), {}


def analyse(model, audio, device, **kwargs):
    return adapter().analyse(model, audio, device, **kwargs)


def default_window() -> int | None:
    return getattr(adapter(), "DEFAULT_WINDOW", None)


def version_tag() -> str:
    f = getattr(adapter(), "version_tag", None)
    return f() if f else ""


def describe(checkpoint: str, step, version: str) -> str:
    f = getattr(adapter(), "describe", None)
    if f:
        return f(checkpoint, step, version)
    return f"model {checkpoint} step {step} (sha {version})"
