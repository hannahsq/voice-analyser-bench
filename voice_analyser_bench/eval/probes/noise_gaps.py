"""Noise gaps (voice-analyser D-133; moved here by D-213 from `scripts/analysis/d133_noise_gaps.py`): does a model
call long noise-only stretches sonorant? Two synthetic vowels (/A/ and /i/, 2 s, 110 Hz, D-131's speech-like source)
with a gap of 1-16 s between them; background noise (white, pink or brown at -40 or -60 dB re the vowels' RMS, or
dither at -90 dBFS) runs under the whole file. What matters for long recordings with pauses.

    python -m voice_analyser_bench.eval.probes.noise_gaps render                 -> data/probes/noise_gaps_v1/
    python -m voice_analyser_bench.eval.probes.noise_gaps score NAME CKPT        -> reports/probes/noise_gaps/NAME.npz
    python -m voice_analyser_bench.eval.probes.noise_gaps measures NAME [...]    -> reports/probes/noise_gaps_measures/NAME.{txt,json}

Measures: per noise, the share of gap frames called sonorant (p > 0.5) by distance to the nearest vowel (0-0.3,
0.3-1, 1-3, 3+ s), pooled over gaps and seeds; and on the gap frames called sonorant, the median F2 and F1 sigma.
voice-analyser also scored its teachers in 100-frame windows: NAME_w100 with CKPT@w100.
"""

from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

from . import tract_paths as P

CACHE = Path(os.environ.get("VA_PROBE_CACHE", "data/probes")) / "noise_gaps_v1"
RAW = Path(os.environ.get("VA_PROBE_REPORTS", "reports/probes")) / "noise_gaps"
OUT = Path(os.environ.get("VA_PROBE_REPORTS", "reports/probes")) / "noise_gaps_measures"
GAPS = (1.0, 2.0, 4.0, 8.0, 16.0)
NOISES = (("white", -40.0), ("white", -60.0), ("pink", -40.0), ("pink", -60.0), ("brown", -40.0), ("brown", -60.0),
          ("dither", None))  # level: dB re the vowels' RMS; dither: white noise at -90 dBFS after normalising
SEEDS = (0, 1)
VOWEL_S = 2.0
BINS = ((0.0, 0.3), (0.3, 1.0), (1.0, 3.0), (3.0, 99.0))


def _vowel(v: str, f0: float, key: int) -> np.ndarray:
    F, Bw = P.story_poles(v, 15.6)
    y, _, _ = P.render_jit(F, Bw, np.array([0.0, VOWEL_S - 0.1]), f0, key)
    return y.astype(np.float64)


def render_all(cache: Path = CACHE, log=print) -> None:
    from voice_analyser_synth.synth import channel as ch

    cache.mkdir(parents=True, exist_ok=True)
    items = []
    for seed in SEEDS:
        a = _vowel("A", 110.0, zlib.crc32(f"a{seed}".encode()))
        b = _vowel("i", 110.0, zlib.crc32(f"i{seed}".encode()))
        rms = np.sqrt(np.mean(np.r_[a, b] ** 2))
        for gap in GAPS:
            g = np.zeros(int(gap * P.FS))
            clean = np.r_[a, g, b]
            vowel_mask = np.r_[np.ones(len(a), bool), np.zeros(len(g), bool), np.ones(len(b), bool)]
            for kind, level in NOISES:
                name = f"s{seed}_gap{gap:g}_{kind}{'' if level is None else f'{-level:g}'}"
                rng = np.random.default_rng(zlib.crc32(name.encode()))
                if kind == "dither":
                    y = clean / np.abs(clean).max() * 0.5 + 10 ** (-90 / 20) * rng.standard_normal(len(clean))
                else:
                    z = ch._noise(rng, kind, len(clean))
                    z = z / np.sqrt(np.mean(z ** 2)) * rms * 10 ** (level / 20)
                    y = clean + z
                    y = y / np.abs(y).max() * 0.5
                np.savez_compressed(cache / f"{name}.npz", audio=np.round(y * 32000).astype(np.int16),
                                    vowel=vowel_mask[::P.HOP])
                items.append({"name": name, "seed": seed, "gap": gap, "noise": kind, "level": level})
        log(f"seed {seed} rendered")
    (cache / "meta.json").write_text(json.dumps({"items": items}, indent=1))
    log(f"{len(items)} items")


def score(name: str, ckpt: str, cache: Path = CACHE, raw: Path = RAW, log=print) -> Path:
    model = P.Scorer(ckpt)
    items = json.loads((cache / "meta.json").read_text())["items"]
    out = {}
    for it in items:
        d = np.load(cache / f"{it['name']}.npz")
        r = model(d["audio"].astype(np.float32) / 32000)
        n = len(d["vowel"])
        out[f"{it['name']}|son"] = r["sonorant_p"][:n]
        out[f"{it['name']}|F"] = r["formants"][:n, :2]
        out[f"{it['name']}|sig"] = r["formant_sigma_cents"][:n, :2]
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / f"{name}.npz"
    np.savez_compressed(path, **out)
    log(f"{name}: scored")
    return path


def model_measures(name: str, cache: Path = CACHE, raw: Path = RAW) -> dict:
    items = json.loads((cache / "meta.json").read_text())["items"]
    r = np.load(raw / f"{name}.npz")
    res = {}
    for kind, level in NOISES:
        sel = [it for it in items if it["noise"] == kind and it["level"] == level]
        hits = {b: [] for b in BINS}
        f2, s1 = [], []
        for it in sel:
            d = np.load(cache / f"{it['name']}.npz")
            v = d["vowel"]
            idx = np.flatnonzero(v)
            dist = np.array([np.min(np.abs(idx - i)) for i in range(len(v))]) / 100
            son = r[f"{it['name']}|son"] > 0.5
            gap = ~v
            for b in BINS:
                m = gap & (dist >= b[0]) & (dist < b[1])
                hits[b] += list(son[m])
            f2 += list(r[f"{it['name']}|F"][gap & son, 1])
            s1 += list(r[f"{it['name']}|sig"][gap & son, 0])
        res[kind if level is None else f"{kind} {level:g} dB"] = {
            "sonorant_share_by_distance_s": {f"{b[0]:g}-{b[1]:g}": (float(np.mean(hits[b])) if hits[b] else None) for b in BINS},
            "false_sonorant_frames": len(f2),
            "F2_median_hz": float(np.median(f2)) if f2 else None,
            "F1_sigma_median_cents": float(np.median(s1)) if s1 else None}
    return res


def summary_lines(name: str, res: dict) -> list[str]:
    lines = [f"Noise gaps (D-133), {name}: share of gap (noise-only) frames called sonorant (p > 0.5), by distance to "
             "the nearest vowel, pooled over gaps 1-16 s and both seeds; then the frames called sonorant: median F2 and F1 sigma"]
    for lab, m in res.items():
        share = ", ".join(f"{k} s {v:4.0%}" if v is not None else "-" for k, v in m["sonorant_share_by_distance_s"].items())
        extra = (f"; F2 {m['F2_median_hz']:.0f} Hz, F1 sigma {m['F1_sigma_median_cents']:.0f} c ({m['false_sonorant_frames']} frames)"
                 if m["false_sonorant_frames"] else "; none")
        lines.append(f"  {lab:14s} {share}{extra}")
    return lines


def write_measures(name: str, out: Path = OUT, **kw) -> dict:
    res = model_measures(name, **kw)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"probe": "noise_gaps_v1", "model": name, "measures": res}, indent=1))
    (out / f"{name}.txt").write_text("\n".join(summary_lines(name, res)) + "\n", encoding="utf-8")
    return res


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    log = lambda m: print(m, flush=True)  # noqa: E731
    if argv[:1] == ["render"]:
        render_all(log=log)
    elif argv[:1] == ["score"] and len(argv) >= 3:
        for i in range(1, len(argv) - 1, 2):
            score(argv[i], argv[i + 1], log=log)
    elif argv[:1] == ["measures"] and len(argv) >= 2:
        for n in argv[1:]:
            write_measures(n)
            log(f"{n}: measures written")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
