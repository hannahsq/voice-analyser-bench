"""Shared stimuli for the vowel-plane, length-f0 and noise-gap probes (voice-analyser D-130, D-131, D-132, D-133;
moved here by D-213 from `scripts/analysis/d130_sweep.py` and `d131_context.py`, code unchanged): smooth paths
through Story's (q1, q2) vowel-shape space with exact resonances from `tube.poles`, rendered through the cascade at
fixed f0 (`render`) or with a speech-like source, f0 wander, jitter and shimmer (`render_jit`). Labels are F1-F4 on
10 ms frames. Every render is seeded by a CRC of its file name, so a render reproduces bit for bit.

Also the scoring helper the three probes share: a model through the adapter, with "<ckpt>@wN" setting its window
(N frames; @w0 the whole clip, which is how voice-analyser scored its causal students).
"""

from __future__ import annotations

import os

import numpy as np

FS, HOP = 16000, 160
N_PATH = 600
MIN_AREA = 0.05  # cm^2: path points pulled towards the box centre until the tract stays open
N_P = 6  # poles rendered
JITTER, SHIMMER_DB, WANDER_MS, WANDER_ST = 0.01, 0.5, 150, 2.0  # D-131's speech-like source


def raster(seed: int, n: int = N_PATH, rows: int = 6) -> np.ndarray:
    """(n, 2) unit-square points: a boustrophedon with semicircular turns, rows along x (seed 0) or y (seed 1)."""
    pts = []
    ys = np.linspace(0.05, 0.95, rows)
    r = (ys[1] - ys[0]) / 2
    for i, y in enumerate(ys):
        x = np.linspace(0.05, 0.95, 200)
        pts.append(np.column_stack([x if i % 2 == 0 else x[::-1], np.full(200, y)]))
        if i < rows - 1:
            a = np.linspace(-np.pi / 2, np.pi / 2, 40)
            side = 0.95 if i % 2 == 0 else 0.05
            sgn = 1 if i % 2 == 0 else -1
            pts.append(np.column_stack([side + sgn * r * np.cos(a) * 0.5, y + r + r * np.sin(a)]))
    p = np.concatenate(pts)
    seg = np.r_[0, np.cumsum(np.hypot(*np.diff(p, axis=0).T))]
    u = np.linspace(0, seg[-1], n)
    p = np.column_stack([np.interp(u, seg, p[:, 0]), np.interp(u, seg, p[:, 1])])
    return p[:, ::-1] if seed == 1 else p


def shape_path(seed: int, extend: float = 0.1) -> np.ndarray:
    """(N_PATH, 2) (q1, q2) in Story's box extended by `extend` (D-130: 10 %; D-131's box arm: 0), each point pulled
    towards the centre while the tract closes."""
    from voice_analyser_synth.synth import tube

    lo = np.array([tube.Q1_RANGE[0], tube.Q2_RANGE[0]])
    hi = np.array([tube.Q1_RANGE[1], tube.Q2_RANGE[1]])
    if extend:
        lo, hi = lo - extend * (hi - lo), hi + extend * (hi - lo)
    q = lo + raster(seed) * (hi - lo)
    c = (lo + hi) / 2
    for i in range(len(q)):
        lam = 1.0
        while tube.vowel_areas(*(c + lam * (q[i] - c))).min() < MIN_AREA and lam > 0:
            lam -= 0.02
        q[i] = c + lam * (q[i] - c)
    return q


def solve(q: np.ndarray, length: float, pm: float, log=print) -> tuple[np.ndarray, np.ndarray]:
    """Exact resonances and bandwidths (N_P) at each path point; points where the continuation lost a root are
    interpolated from their neighbours in log frequency."""
    from voice_analyser_synth.synth import tube

    F, Bw = np.full((len(q), N_P), np.nan), np.full((len(q), N_P), np.nan)
    lost = []
    for i, (a, b) in enumerate(q):
        try:
            f, bw = tube.poles(tube.build_shape(a, b, length, pm=pm), f_max_hz=7600.0)
        except RuntimeError:
            lost.append(i)
            continue
        k = min(N_P, len(f))
        F[i, :k], Bw[i, :k] = f[:k], bw[:k]
    if lost:
        good = np.setdiff1d(np.arange(len(q)), lost)
        for k in range(N_P):
            for A in (F, Bw):
                ok = good[np.isfinite(A[good, k])]
                if len(ok) == len(good):
                    A[lost, k] = 2 ** np.interp(lost, ok, np.log2(A[ok, k]))
        log(f"  length {length}, pm {pm}: {len(lost)} of {len(q)} path points had no exact solution; interpolated")
    return F, Bw


def timing(F: np.ndarray, speed: float) -> np.ndarray:
    """Seconds at each path point so the combined F1/F2 movement is `speed` cents per 10 ms."""
    c = 1200 * np.log2(F[:, :2])
    d = np.hypot(*np.diff(c, axis=0).T)
    return np.r_[0, np.cumsum(d / speed)] * 0.01


def _poles(F, Bw, t_path, C, tc):
    from voice_analyser_synth.synth import tract

    pf, pb = np.full((C, tract.N_POLES), np.nan), np.full((C, tract.N_POLES), np.nan)
    tp = np.clip(tc, 0, t_path[-1])
    for k in range(N_P):
        if np.isfinite(F[:, k]).sum() < len(F):  # a pole missing somewhere: render without it
            continue
        pf[:, k] = 2 ** np.interp(tp, t_path, np.log2(F[:, k]))
        pb[:, k] = 2 ** np.interp(tp, t_path, np.log2(Bw[:, k]))
    return pf, pb


def _labels(F, t_path, dur):
    tf = np.arange(int(dur / 0.01) + 1) * 0.01
    lab = np.stack([2 ** np.interp(np.clip(tf, 0, t_path[-1]), t_path, np.log2(F[:, k])) for k in range(4)], 1)
    return tf, lab


def render(F, Bw, t_path, f0, seed_key):
    """Audio of the path at fixed f0 (LF Rd 1.0, the cascade, 20 ms fades, peak 0.5) and labels on 10 ms frames."""
    from voice_analyser_synth.synth import voice

    dur = t_path[-1] + 0.1
    C = int(dur * FS / voice.CTRL) + 1
    tc = np.arange(C) * voice.CTRL / FS
    pf, pb = _poles(F, Bw, t_path, C, tc)
    amp = np.clip(np.minimum(tc, dur - tc) / 0.02, 0, 1)
    traj = voice.Trajectories(f0=np.full(C, f0), rd=np.full(C, 1.0), voice_amp=amp, whisper_amp=np.zeros(C),
                              fric_amp=np.zeros(C), poles_f=pf, poles_b=pb, zeros_f=np.zeros((C, 0)),
                              zeros_b=np.zeros((C, 0)))
    y = voice.synthesize(traj, np.random.default_rng(seed_key))["total"]
    y = 0.5 * y / (np.abs(y).max() + 1e-12)
    tf, lab = _labels(F, t_path, dur)
    return y.astype(np.float32), tf, lab


def render_jit(F, Bw, t_path, f0, seed_key):
    """`render` with D-131's speech-like source: f0 wander (2 semitones, 150 ms), jitter 1 %, shimmer 0.5 dB."""
    from voice_analyser_synth.synth import sampler, voice

    dur = t_path[-1] + 0.1
    C = int(dur * FS / voice.CTRL) + 1
    tc = np.arange(C) * voice.CTRL / FS
    pf, pb = _poles(F, Bw, t_path, C, tc)
    amp = np.clip(np.minimum(tc, dur - tc) / 0.02, 0, 1)
    rng = np.random.default_rng(seed_key)
    f0c = f0 * 2 ** sampler._smooth_noise(rng, C, WANDER_MS, WANDER_ST / 12.0)
    traj = voice.Trajectories(f0=f0c, rd=np.full(C, 1.0), voice_amp=amp, whisper_amp=np.zeros(C),
                              fric_amp=np.zeros(C), poles_f=pf, poles_b=pb, zeros_f=np.zeros((C, 0)),
                              zeros_b=np.zeros((C, 0)))
    y = voice.synthesize(traj, rng, jitter=JITTER, shimmer_db=SHIMMER_DB)["total"]
    y = 0.5 * y / (np.abs(y).max() + 1e-12)
    tf, lab = _labels(F, t_path, dur)
    return y.astype(np.float32), tf, lab


def story_poles(vowel: str, length: float) -> tuple[np.ndarray, np.ndarray]:
    """(2, N_P) resonances and bandwidths of one of Story's vowels at a tract length, held over a two-point path."""
    from voice_analyser_synth.synth import tube

    q1, q2 = tube.STORY_VOWELS[vowel]
    f, bw = tube.poles(tube.build_shape(q1, q2, length), f_max_hz=7600.0)
    k = min(N_P, len(f))
    F, B = np.full((2, N_P), np.nan), np.full((2, N_P), np.nan)
    F[:, :k], B[:, :k] = f[:k], bw[:k]
    return F, B


# ----------------------------------------------------------------------------- scoring

class Scorer:
    """A model through the adapter on the device in $VA_DEVICE (CPU by default). "<ckpt>@wN": N-frame windows;
    "@w0": the whole clip at once; no suffix: the adapter's default window."""

    def __init__(self, ckpt: str):
        import torch

        from ...model import default_window, load_model

        base, w = (ckpt.rsplit("@w", 1) if "@w" in ckpt else (ckpt, None))
        self.window = default_window() if w is None else (int(w) or None)
        self.dev = torch.device(os.environ.get("VA_DEVICE", "cpu"))
        self.model = load_model(base, self.dev)

    def __call__(self, audio: np.ndarray, window: int | None | str = "default") -> dict:
        from ...model import analyse

        return analyse(self.model, audio, self.dev, window_frames=self.window if window == "default" else window)
