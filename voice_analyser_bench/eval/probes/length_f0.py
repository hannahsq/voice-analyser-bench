"""Tract length against f0 (voice-analyser D-132, with D-134 arm A's split by vowel; moved here by D-213 from
`scripts/analysis/d132_length_f0.py` and `d134_vowel_length.py`): does a model read pitch, or the vowel, as tract
length? Story's ten vowels at five fixed tract lengths (13-18.5 cm), each at seven f0s (90-350 Hz), two seeds,
1.5 s, D-131's speech-like source.

    python -m voice_analyser_bench.eval.probes.length_f0 render                 -> data/probes/length_f0_v2/
    python -m voice_analyser_bench.eval.probes.length_f0 score NAME CKPT        -> reports/probes/length_f0_v2/NAME.npz
    python -m voice_analyser_bench.eval.probes.length_f0 measures NAME [...]    -> reports/probes/length_f0_measures/NAME.{txt,json}

Per clip: the medians (away from the ends) of the model's length readings ("vtl_log2cm", "vtl_inst_log2cm", when the
adapter returns them) and log2 F1-F3. Measures: the slope against log2 f0 within (true length, vowel) cells (cm per
octave for lengths, cents per octave for formants; 0 is ideal), a 95 % bootstrap over cells, a shuffle null (f0
permuted within cells), the slope at each length, and for lengths the median estimate minus the truth per length
and per vowel, with the back rounded vowels (o, u, U, O) against the other six.

v2: the file names are safe on case-insensitive disks (v1 wrote "I" and "i" to one file).
"""

from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

from . import tract_paths as P

CACHE = Path(os.environ.get("VA_PROBE_CACHE", "data/probes")) / "length_f0_v2"
RAW = Path(os.environ.get("VA_PROBE_REPORTS", "reports/probes")) / "length_f0_v2"
OUT = Path(os.environ.get("VA_PROBE_REPORTS", "reports/probes")) / "length_f0_measures"
LENGTHS = (13.0, 14.5, 15.6, 17.0, 18.5)
F0S = (90.0, 110.0, 140.0, 180.0, 220.0, 280.0, 350.0)
SEEDS = (0, 1)
DUR = 1.5
EDGE = 20  # frames left out at each end (fades, onsets)
FIELDS = ("vtl", "vtl_inst", "F1", "F2", "F3")  # log2 cm, log2 cm, log2 Hz
BACK = ("o", "u", "U", "O")
B, SHUF = 1000, 200


def file_tag(vowel: str) -> str:
    return "".join(c + "^" if c.isupper() else c for c in vowel)  # Windows names ignore case: I and i would share


def render_all(cache: Path = CACHE, log=print) -> None:
    from voice_analyser_synth.synth import tube

    cache.mkdir(parents=True, exist_ok=True)
    items = []
    for L in LENGTHS:
        for v in tube.STORY_VOWELS:
            F, Bw = P.story_poles(v, L)
            for f0 in F0S:
                for seed in SEEDS:
                    name = f"L{L:g}_{file_tag(v)}_f{f0:g}_s{seed}"
                    y, tf, lab = P.render_jit(F, Bw, np.array([0.0, DUR]), f0, zlib.crc32(name.encode()))
                    np.savez_compressed(cache / f"{name}.npz", times=tf, formants=lab,
                                        audio=np.round(y / (np.abs(y).max() + 1e-12) * 16000).astype(np.int16))
                    items.append({"name": name, "length": L, "vowel": v, "f0": f0, "seed": seed})
        log(f"rendered length {L}")
    (cache / "meta.json").write_text(json.dumps({"items": items}, indent=1))
    log(f"{len(items)} items")


def score(name: str, ckpt: str, cache: Path = CACHE, raw: Path = RAW, log=print) -> Path:
    model = P.Scorer(ckpt)
    items = json.loads((cache / "meta.json").read_text())["items"]
    out = np.full((len(items), len(FIELDS)), np.nan)
    for i, it in enumerate(items):
        d = np.load(cache / f"{it['name']}.npz")
        r = model(d["audio"].astype(np.float32) / 32000)
        s = slice(EDGE, len(d["times"]) - EDGE)
        cols = [r.get("vtl_log2cm"), r.get("vtl_inst_log2cm")] + [np.log2(r["formants"][:, k]) for k in range(3)]
        out[i] = [np.nanmedian(np.asarray(c)[s]) if c is not None else np.nan for c in cols]
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / f"{name}.npz"
    np.savez_compressed(path, est=out, fields=np.array(FIELDS))
    log(f"{name}: {len(items)} clips")
    return path


def _slope(x, y, cell):
    """Fixed-effects slope of y on x within cells."""
    dx, dy = x.copy(), y.copy()
    for c in np.unique(cell):
        m = cell == c
        dx[m] -= dx[m].mean()
        dy[m] -= dy[m].mean()
    ok = np.isfinite(dy)
    return float((dx[ok] * dy[ok]).sum() / (dx[ok] ** 2).sum())


def model_measures(name: str, cache: Path = CACHE, raw: Path = RAW, seed: int = 132) -> dict:
    items = json.loads((cache / "meta.json").read_text())["items"]
    est = np.load(raw / f"{name}.npz")["est"]
    L = np.array([it["length"] for it in items])
    V = np.array([it["vowel"] for it in items])
    f0 = np.array([it["f0"] for it in items])
    x = np.log2(f0)
    cell = np.array([f"{it['length']}_{it['vowel']}" for it in items])
    cells = np.unique(cell)
    idx = {c: np.flatnonzero(cell == c) for c in cells}
    rng = np.random.default_rng(seed)
    res = {}
    for j, fld in enumerate(FIELDS):
        if np.isnan(est[:, j]).all():
            continue
        val = 2 ** est[:, j] if j < 2 else 1200 * est[:, j]  # cm, or cents
        allr = np.arange(len(items))
        s = _slope(x, val, cell)
        boots = [_slope(x[rows], val[rows], cell[rows])
                 for rows in (np.concatenate([idx[c] for c in rng.choice(cells, len(cells))]) for _ in range(B))]
        null = []
        for _ in range(SHUF):
            xs = x.copy()
            for c in cells:
                xs[idx[c]] = rng.permutation(xs[idx[c]])
            null.append(abs(_slope(xs, val[allr], cell)))
        lo, hi = np.percentile(boots, [2.5, 97.5])
        m = {"unit": "cm/oct" if j < 2 else "c/oct", "slope": s, "lo": float(lo), "hi": float(hi),
             "null97.5": float(np.percentile(null, 97.5)),
             "slope_by_length": {f"{Lv:g}": _slope(x[L == Lv], val[L == Lv], cell[L == Lv]) for Lv in LENGTHS}}
        if j < 2:
            m["bias_by_length_cm"] = {f"{Lv:g}": float(np.median(val[L == Lv]) - Lv) for Lv in LENGTHS}
            bias = val - L
            per_v = {v: float(np.mean(bias[V == v])) for v in dict.fromkeys(V)}
            back = np.isin(V, BACK)
            m["bias_by_vowel_cm"] = per_v
            m["vowel_range_cm"] = max(per_v.values()) - min(per_v.values())
            m["back_minus_others_cm"] = float(np.mean(bias[back]) - np.mean(bias[~back]))
            m["by_f0_cm"] = {f"{Lv:g}": {f"{f:g}": float(np.median(val[(L == Lv) & (f0 == f)])) for f in F0S}
                             for Lv in LENGTHS}
        res[fld] = m
    return res


def summary_lines(name: str, res: dict) -> list[str]:
    lines = [f"Length against f0 (D-132; by vowel, D-134 arm A), {name}: slope against log2 f0 within (length, vowel) "
             "cells [95 % bootstrap over cells]; null = 97.5th percentile of |slope| with f0 permuted within cells"]
    for fld in FIELDS:
        if fld not in res:
            lines.append(f"  {fld}: not output by this model")
            continue
        m = res[fld]
        line = (f"  {fld:8s} {m['slope']:+.3f} {m['unit']} [{m['lo']:+.3f}, {m['hi']:+.3f}]; null {m['null97.5']:.3f}; "
                f"by length " + ", ".join(f"{k}: {v:+.2f}" for k, v in m["slope_by_length"].items()))
        if "bias_by_length_cm" in m:
            line += "; median estimate - truth (cm) " + ", ".join(f"{v:+.2f}" for v in m["bias_by_length_cm"].values())
            line += (f"; by vowel (range {m['vowel_range_cm']:.2f} cm, back - others {m['back_minus_others_cm']:+.2f}) "
                     + ", ".join(f"{v} {b:+.2f}" for v, b in m["bias_by_vowel_cm"].items()))
        lines.append(line)
    return lines


def write_measures(name: str, out: Path = OUT, **kw) -> dict:
    res = model_measures(name, **kw)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"probe": "length_f0_v2", "model": name, "measures": res}, indent=1))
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
