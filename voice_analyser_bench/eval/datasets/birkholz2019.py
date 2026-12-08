"""Birkholz, Gabriel, Kürbis & Echternach (2019), "How the peak glottal area affects linear predictive coding-based
formant estimates of vowels", JASA 146(1), 223-232: the supplementary audio (vocaltractlab.de). Evaluation only; no
licence stated, so never redistributed. Moved here by D-213 (voice-analyser) from `scripts/analysis/birkholz_eval.py`.

Vowels made with real (3D-printed physical models) and simulated source-filter coupling, each file a sequence of
five equal parts at lung pressures 0.8-1.6 kPa (peak glottal area 11-60 mm^2, the paper's fit), plus, for the
simulations, closed-glottis LF renders of the same tracts. The question it answers: does a reader's F1 rise with the
glottal opening as LPC's does?

    root/sounds-of-physical-models/vowel-a-sequence.wav ...   root/sounds-of-simulations/LF-vowel-a.wav ...
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

CORPUS = "birkholz2019"
LICENCE = "none stated (all rights reserved by default); evaluation only"
KINDS = ("physical-models", "simulations")
P_KPA = (0.8, 1.0, 1.2, 1.4, 1.6)
AREA_MM2 = tuple(11.27 + (p * 1000 - 800) * 0.0606 for p in P_KPA)  # the paper's fit
VOWELS = {"i": "i", "y": "y", "u": "u", "e": "e", "oe": "ø", "o": "o", "ae": "ɛ", "schwa": "ə", "a": "a", "cylinder": "cyl"}
CLOSE = ("i", "y", "u", "e", "oe", "o")  # the paper's strongly affected group (fR1 < 350 Hz)


def sequence_path(root: str | Path, kind: str, vowel: str) -> Path:
    return Path(root) / f"sounds-of-{kind}" / f"{'cylinder' if vowel == 'cylinder' else 'vowel-' + vowel}-sequence.wav"


def lf_path(root: str | Path, vowel: str) -> Path:
    """The simulation's closed-glottis LF render (the /y/ file is named "ue")."""
    stem = "cylinder" if vowel == "cylinder" else "vowel-" + ("ue" if vowel == "y" else vowel)
    return Path(root) / "sounds-of-simulations" / f"LF-{stem}.wav"


def read(path: str | Path, peak: float = 0.5) -> np.ndarray:
    """16 kHz (from 44.1 or 22.05 kHz), scaled to `peak`."""
    import soundfile as sf
    from scipy.signal import resample_poly

    y, sr = sf.read(path)
    y = resample_poly(y, 160, 441) if sr == 44100 else resample_poly(y, 320, 441)
    return (peak * y / np.abs(y).max()).astype(np.float32)


def pressure_parts(y: np.ndarray) -> list[np.ndarray]:
    """The five equal parts of a sequence, lowest pressure first."""
    seg = len(y) // 5
    return [y[i * seg:(i + 1) * seg] for i in range(5)]


def scan(root: str | Path) -> list[dict]:
    """Every file: {"kind", "vowel", "path", "lf_path" (simulations)}."""
    out = []
    for kind in KINDS:
        for v in VOWELS:
            r = {"kind": kind, "vowel": v, "path": sequence_path(root, kind, v)}
            if kind == "simulations":
                r["lf_path"] = lf_path(root, v)
            out.append(r)
    return out
