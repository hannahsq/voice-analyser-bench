"""Vowel-plane sweep probe (voice-analyser D-130; moved here by D-213 from `scripts/analysis/d130_sweep.py`): how a
model tracks F1 and F2 across the whole vowel plane, at four f0s, three tract lengths, with and without lip
protrusion, slow and fast, forwards and backwards, clean and reverberant, and on two interleaved voices.

    python -m voice_analyser_bench.eval.probes.vowelplane render [--quick]       -> data/probes/vowelplane_v1/
    python -m voice_analyser_bench.eval.probes.vowelplane score NAME CKPT        -> reports/probes/vowelplane/NAME_raw.npz
    python -m voice_analyser_bench.eval.probes.vowelplane measures NAME [...]    -> reports/probes/vowelplane_measures/NAME.{txt,json}

Paths through Story's (q1, q2) shape space (the box extended by 10 %, kept open), exact labels from `tube.poles`,
rendered at fixed f0 through the cascade. What it tells you: where in the vowel plane, and at which f0s, a model's
formants are pulled (slope, error, attractors and holes in the tracked distribution), whether it folds F2 onto F3 or
F1 onto F2, whether its sigma is calibrated, whether it locks onto harmonics, how far it lags a moving vowel, and how
long it takes to settle after a change of voice.

CKPT@w0 scores the whole clip at once (voice-analyser scored causal models that way); the default is the adapter's
window. Measures are per model; comparisons between models or seed means are the caller's.
"""

from __future__ import annotations

import json
import os
import sys
import zlib
from pathlib import Path

import numpy as np

from . import tract_paths as P

CACHE = Path(os.environ.get("VA_PROBE_CACHE", "data/probes")) / "vowelplane_v1"
RAW = Path(os.environ.get("VA_PROBE_REPORTS", "reports/probes")) / "vowelplane"
OUT = Path(os.environ.get("VA_PROBE_REPORTS", "reports/probes")) / "vowelplane_measures"
LENGTHS = (17.5, 15.6, 13.0)
F0S = (100.0, 200.0, 300.0, 400.0)
LIPS = (0.0, 1.0)  # lip protrusion pm, cm
SEEDS = (0, 1)
SPEEDS = {"slow": 25.0, "fast": 75.0}  # combined F1/F2 movement, cents per 10 ms frame
CONDS = ("clean", "reverb_0.4", "reverb_0.8")
INTERLEAVED = {"a": (17.5, 100.0), "b": (15.6, 220.0)}
GRID_C = 25.0  # cents


# ----------------------------------------------------------------------------- render

def render_all(quick: bool = False, cache: Path = CACHE, log=print) -> None:
    from scipy.signal import fftconvolve

    from voice_analyser_synth.synth import channel as ch

    cache.mkdir(parents=True, exist_ok=True)
    lengths, f0s, lips, seeds = (LENGTHS[:1], F0S[:2], LIPS[:1], SEEDS[:1]) if quick else (LENGTHS, F0S, LIPS, SEEDS)
    items, paths = [], {}
    for seed in seeds:
        q = P.shape_path(seed)
        for L in lengths:
            for pm in lips:
                F, Bw = P.solve(q, L, pm, log=log)
                paths[(seed, L, pm)] = (q, F, Bw)
    u_path = np.linspace(0, 1, P.N_PATH)

    def save(name, y, tf, lab, extra):
        arrays = {"times": tf, "formants": lab, **extra}
        for ci, cond in enumerate(CONDS):
            if cond == "clean":
                z = y
            else:
                rng = np.random.default_rng([zlib.crc32(name.encode()), ci])
                z = fftconvolve(y, ch.synth_rir(rng, float(cond.split("_")[1])))[: len(y)]
            arrays[f"audio_{cond}"] = np.round(z / (np.abs(z).max() + 1e-12) * 16000).astype(np.int16)
        np.savez_compressed(cache / f"{name}.npz", **arrays)

    for (seed, L, pm), (q, F, Bw) in paths.items():
        for speed, v in SPEEDS.items():
            t_path = P.timing(F, v)
            for direction in ("fwd", "rev"):
                tp = t_path if direction == "fwd" else (t_path[-1] - t_path)[::-1]
                Fd, Bd, ud, qd = (F, Bw, u_path, q) if direction == "fwd" else (F[::-1], Bw[::-1], u_path[::-1], q[::-1])
                for f0 in f0s:
                    name = item_name(seed, L, pm, speed, direction, f0)
                    y, tf, lab = P.render(Fd, Bd, tp, f0, zlib.crc32(name.encode()))
                    tt = np.clip(tf, 0, tp[-1])
                    extra = {"u": np.interp(tt, tp, ud), "q": np.stack([np.interp(tt, tp, qd[:, k]) for k in range(2)], 1)}
                    save(name, y, tf, lab, extra)
                    items.append({"name": name, "seed": seed, "length": L, "pm": pm, "speed": speed,
                                  "direction": direction, "f0": f0, "kind": "sweep"})
            log(f"rendered seed {seed}, length {L}, pm {pm}, {speed}")
    if not quick:
        for k in range(4):
            name, y, tf, lab, extra = interleaved_item(k, paths, log)
            save(name, y, tf, lab, extra)
            items.append({"name": name, "kind": "interleaved"})
            log(f"rendered {name}: {len(y) / P.FS:.0f} s")
    (cache / "meta.json").write_text(json.dumps({"items": items, "conditions": list(CONDS)}, indent=1))
    log(f"{len(items)} items")


def item_name(seed, L, pm, speed, direction, f0) -> str:
    return f"s{seed}_L{L:g}_pm{pm:g}_{speed}_{direction}_f{f0:g}"


def interleaved_item(k: int, paths: dict, log=print):
    """Alternating segments (0.4-1.5 s) of two voices' slow forward sweeps, gaps of 0-150 ms."""
    rng = np.random.default_rng([130, k])
    src = {}
    for key, (L, f0) in INTERLEAVED.items():
        if (k % 2, L, 0.0) in paths:
            _, F, Bw = paths[(k % 2, L, 0.0)]
        else:
            F, Bw = P.solve(P.shape_path(k % 2), L, 0.0, log=log)
        y, tf, lab = P.render(F, Bw, P.timing(F, SPEEDS["slow"]), f0, zlib.crc32(f"il{k}{key}".encode()))
        src[key] = (y, lab)
    pos = {"a": 0, "b": 0}
    ys, labs, spk, start = [], [], [], []
    key = "a"
    while all(pos[s] < len(src[s][1]) - 20 for s in pos):
        n = int(rng.uniform(40, 150))  # frames
        y, lab = src[key]
        seg = y[pos[key] * P.HOP:(pos[key] + n) * P.HOP].copy()
        fade = np.minimum(1, np.minimum(np.arange(len(seg)), np.arange(len(seg))[::-1]) / 80.0)
        ys.append(seg * fade)
        labs.append(lab[pos[key]:pos[key] + n][: len(seg) // P.HOP])
        spk += [key] * (len(seg) // P.HOP)
        start += [1] + [0] * (len(seg) // P.HOP - 1)
        pos[key] += n
        gap = int(rng.uniform(0, 15))
        ys.append(np.zeros(gap * P.HOP + (len(seg) - len(seg) // P.HOP * P.HOP)))
        labs.append(np.full((gap, 4), np.nan))
        spk += [""] * gap
        start += [0] * gap
        key = "b" if key == "a" else "a"
    y = np.concatenate(ys).astype(np.float32)
    lab = np.concatenate(labs)
    tf = np.arange(len(lab)) * 0.01
    return f"interleaved_{k}", y, tf, lab, {"speaker": np.array(spk), "segment_start": np.array(start, bool)}


# ----------------------------------------------------------------------------- score

def score(name: str, ckpt: str, cache: Path = CACHE, raw: Path = RAW, log=print) -> Path:
    """Per item and condition: the model's F1-F4, their sigmas and p(sonorant) on the label frames."""
    model = P.Scorer(ckpt)
    meta = json.loads((cache / "meta.json").read_text())
    out = {}
    for it in meta["items"]:
        d = np.load(cache / f"{it['name']}.npz")
        for cond in meta["conditions"]:
            r = model(d[f"audio_{cond}"].astype(np.float32) / 32000)  # stored at peak 16000: peak 0.5
            n = len(d["times"])
            pad = lambda a: np.concatenate([a[:n], np.full((max(0, n - len(a)), *a.shape[1:]), np.nan)])  # noqa: E731
            out[f"{it['name']}|{cond}|F"] = pad(r["formants"][:, :4])
            out[f"{it['name']}|{cond}|sig"] = pad(r["formant_sigma_cents"][:, :4])
            out[f"{it['name']}|{cond}|son"] = pad(r["sonorant_p"])
    raw.mkdir(parents=True, exist_ok=True)
    path = raw / f"{name}_raw.npz"
    np.savez_compressed(path, **out)
    log(f"{name}: {len(meta['items'])} items x {len(meta['conditions'])} conditions")
    return path


# ----------------------------------------------------------------------------- measures

def frames(meta, raws, cond, sel=lambda it: True, cache: Path = CACHE):
    """Concatenated frames over the selected sweep items: true F (n, 4); each model's F, sigma and p(sonorant)."""
    T, Ms, Ss, Ps, keys = [], [[] for _ in raws], [[] for _ in raws], [[] for _ in raws], []
    for it in meta["items"]:
        if it["kind"] != "sweep" or not sel(it):
            continue
        d = np.load(cache / f"{it['name']}.npz")
        T.append(d["formants"])
        keys += [it["name"]] * len(d["formants"])
        for j, r in enumerate(raws):
            Ms[j].append(r[f"{it['name']}|{cond}|F"])
            Ss[j].append(r[f"{it['name']}|{cond}|sig"])
            Ps[j].append(r[f"{it['name']}|{cond}|son"])
    return (np.concatenate(T), [np.concatenate(m) for m in Ms], [np.concatenate(s) for s in Ss],
            [np.concatenate(p) for p in Ps], np.array(keys))


def _slope(x, y):
    x = x - x.mean()
    return float((x * (y - y.mean())).sum() / (x * x).sum())


def measures(T, M, S, Pn) -> dict:
    """On frames with p(sonorant) > 0.5: F1 / F2 slope of tracked on true (cents), median |error| (cents),
    calibration (median |error| / median sigma), fold rates (F2 read as F3, F1 as F2), the 99th percentile of the
    tracked-over-true density ratio on a 25-cent grid (attractors) and the share of true density where it is below 0.5
    (holes); the share of labelled frames called sonorant."""
    from scipy.ndimage import gaussian_filter

    ok = np.isfinite(T[:, :3]).all(1) & np.isfinite(M[:, :2]).all(1) & (Pn > 0.5)
    t, m, s = T[ok], M[ok], S[ok]
    out = {"frames": int(ok.sum()), "sonorant_share": float(np.mean(Pn[np.isfinite(T[:, 0])] > 0.5))}
    ct, cm = 1200 * np.log2(t[:, :2]), 1200 * np.log2(m[:, :2])
    for k, f in enumerate(("F1", "F2")):
        out[f"{f}_slope"] = _slope(ct[:, k], cm[:, k])
        out[f"{f}_median_abs_error_cents"] = float(np.median(np.abs(cm[:, k] - ct[:, k])))
        out[f"{f}_calibration"] = float(np.median(np.abs(cm[:, k] - ct[:, k])) / np.median(s[:, k]))
    out["fold_F2_to_F3"] = float(np.mean(np.abs(m[:, 1] - t[:, 2]) < np.abs(m[:, 1] - t[:, 1])))
    out["fold_F1_to_F2"] = float(np.mean(np.abs(m[:, 0] - t[:, 1]) < np.abs(m[:, 0] - t[:, 0])))
    lo, hi = np.floor(ct.min(0) / GRID_C) * GRID_C - 200, np.ceil(ct.max(0) / GRID_C) * GRID_C + 200
    bins = [np.arange(lo[k], hi[k] + GRID_C, GRID_C) for k in range(2)]
    ht = gaussian_filter(np.histogram2d(ct[:, 0], ct[:, 1], bins)[0], 50 / GRID_C)
    hm = gaussian_filter(np.histogram2d(cm[:, 0], cm[:, 1], bins)[0], 50 / GRID_C)
    ht, hm = ht / ht.sum(), hm / hm.sum()
    mask = ht > 0.01 * ht.max()
    ratio = np.where(mask, hm / np.maximum(ht, 1e-12), np.nan)
    out["attractor_index_p99"] = float(np.nanpercentile(ratio, 99))
    out["hole_share"] = float(ht[mask & (ratio < 0.5)].sum() / ht[mask].sum())
    return out


def harmonic_stripes(T, M, Pn, f0) -> dict:
    """Harmonic locking: phase concentration of tracked F1 / F2 at multiples of f0, minus the truth's."""
    ok = np.isfinite(T[:, :2]).all(1) & np.isfinite(M[:, :2]).all(1) & (Pn > 0.5)
    res = {}
    for k, f in enumerate(("F1", "F2")):
        r = lambda x: np.abs(np.mean(np.exp(2j * np.pi * x / f0)))  # noqa: E731
        res[f"{f}_stripe"] = float(r(M[ok, k]) - r(T[ok, k]))
    return res


def lag_ms(meta, raw, cond, cache: Path = CACHE) -> dict:
    """Forward against reversed paths, matched by true path position u: lag = -(d_fwd - d_rev) . v / (2 |v|^2), ms
    (positive: behind the vowel)."""
    out = {}
    for speed in SPEEDS:
        lags = []
        for it in meta["items"]:
            if it["kind"] != "sweep" or it["direction"] != "fwd" or it["speed"] != speed:
                continue
            rev = it["name"].replace("_fwd_", "_rev_")
            df, dr = np.load(cache / f"{it['name']}.npz"), np.load(cache / f"{rev}.npz")
            Mf, Mr = raw[f"{it['name']}|{cond}|F"], raw[f"{rev}|{cond}|F"]
            Pf, Pr = raw[f"{it['name']}|{cond}|son"], raw[f"{rev}|{cond}|son"]
            uf, ur = df["u"], dr["u"]
            order = np.argsort(ur)
            j = np.clip(np.searchsorted(ur[order], uf), 0, len(ur) - 1)
            jr = order[j]
            ct = 1200 * np.log2(df["formants"][:, :2])
            v = np.gradient(ct, axis=0) / 10.0  # cents per ms along the forward path
            d_f = 1200 * np.log2(Mf[:, :2]) - ct
            d_r = 1200 * np.log2(Mr[jr, :2]) - 1200 * np.log2(dr["formants"][jr, :2])
            sp2 = (v ** 2).sum(1)
            ok = np.isfinite(d_f).all(1) & np.isfinite(d_r).all(1) & (Pf > 0.5) & (Pr[jr] > 0.5) & (sp2 > 1e-4) \
                & (np.abs(uf - ur[jr]) < 2 / P.N_PATH)
            lags.append(-((d_f - d_r) * v).sum(1)[ok] / (2 * sp2[ok]))
        if lags:
            out[f"lag_ms_{speed}"] = float(np.median(np.concatenate(lags)))
    return out


def interleaved(meta, raw, cond, cache: Path = CACHE) -> dict:
    """Median |error| (cents) of F1, F2 in the first 30 frames after a change of voice, against the rest."""
    first, rest = [], []
    for it in meta["items"]:
        if it["kind"] != "interleaved":
            continue
        d = np.load(cache / f"{it['name']}.npz")
        T, M, Pn = d["formants"], raw[f"{it['name']}|{cond}|F"], raw[f"{it['name']}|{cond}|son"]
        since = np.zeros(len(T), int)
        c = 10 ** 6
        for i, s in enumerate(d["segment_start"]):
            c = 0 if s else c + 1
            since[i] = c
        ok = np.isfinite(T[:, :2]).all(1) & np.isfinite(M[:, :2]).all(1) & (Pn > 0.5)
        e = np.abs(1200 * np.log2(M[:, :2] / T[:, :2]))
        first.append(e[ok & (since < 30)])
        rest.append(e[ok & (since >= 30)])
    if not first:
        return {}
    f, r = np.concatenate(first), np.concatenate(rest)
    return {"F1_err_first300ms": float(np.median(f[:, 0])), "F1_err_rest": float(np.median(r[:, 0])),
            "F2_err_first300ms": float(np.median(f[:, 1])), "F2_err_rest": float(np.median(r[:, 1]))}


def model_measures(name: str, cache: Path = CACHE, raw: Path = RAW) -> dict:
    """{"<cond>|L<length>|f<f0>": measures + stripes, "<cond>|lag": ..., "<cond>|interleaved": ...} for one model."""
    meta = json.loads((cache / "meta.json").read_text())
    r = np.load(raw / f"{name}_raw.npz")
    res = {}
    for cond in meta["conditions"]:
        for L in LENGTHS:
            for f0 in F0S:
                T, Ms, Ss, Ps, _ = frames(meta, [r], cond, lambda it: it["length"] == L and it["f0"] == f0, cache)
                res[f"{cond}|L{L:g}|f{f0:g}"] = {**measures(T, Ms[0], Ss[0], Ps[0]), **harmonic_stripes(T, Ms[0], Ps[0], f0)}
        res[f"{cond}|lag"] = lag_ms(meta, r, cond, cache)
        res[f"{cond}|interleaved"] = interleaved(meta, r, cond, cache)
    return res


def summary_lines(name: str, res: dict) -> list[str]:
    lines = [f"Vowel-plane sweep (D-130), {name}: frames with p(sonorant) > 0.5"]
    for key, m in res.items():
        if key.endswith("|lag"):
            lines.append(f"  {key.split('|')[0]:10s} lag (ms, + = behind): " + "; ".join(f"{k} {v:+.1f}" for k, v in m.items()))
        elif key.endswith("|interleaved"):
            if m:
                lines.append(f"  {key.split('|')[0]:10s} interleaved |err| first 300 ms vs rest: F1 {m['F1_err_first300ms']:.0f} vs "
                             f"{m['F1_err_rest']:.0f} c, F2 {m['F2_err_first300ms']:.0f} vs {m['F2_err_rest']:.0f} c")
        else:
            cond, L, f0 = key.split("|")
            lines.append(f"  {cond:10s} L {float(L[1:]):4.1f} f0 {float(f0[1:]):3.0f}: slope F1 {m['F1_slope']:.3f} F2 {m['F2_slope']:.3f}; "
                         f"|err| F1 {m['F1_median_abs_error_cents']:.0f} F2 {m['F2_median_abs_error_cents']:.0f} c; "
                         f"calib F1 {m['F1_calibration']:.2f} F2 {m['F2_calibration']:.2f}; folds F2>F3 {100 * m['fold_F2_to_F3']:.1f} % "
                         f"F1>F2 {100 * m['fold_F1_to_F2']:.1f} %; attractor {m['attractor_index_p99']:.2f} holes {100 * m['hole_share']:.1f} %; "
                         f"stripes F1 {m['F1_stripe']:+.3f} F2 {m['F2_stripe']:+.3f}; sonorant {100 * m['sonorant_share']:.0f} %")
    return lines


def write_measures(name: str, out: Path = OUT, **kw) -> dict:
    res = model_measures(name, **kw)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps({"probe": "vowelplane_v1", "model": name, "measures": res}, indent=1))
    (out / f"{name}.txt").write_text("\n".join(summary_lines(name, res)) + "\n", encoding="utf-8")
    return res


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    log = lambda m: print(m, flush=True)  # noqa: E731
    if not argv:
        print(__doc__)
        return 2
    if argv[0] == "render":
        render_all("--quick" in argv, log=log)
    elif argv[0] == "score" and len(argv) >= 3:
        for i in range(1, len(argv) - 1, 2):
            score(argv[i], argv[i + 1], log=log)
    elif argv[0] == "measures" and len(argv) >= 2:
        for n in argv[1:]:
            write_measures(n)
            log(f"{n}: measures written")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
