"""Closed-phase reference frames and model scores on them (voice-analyser D-019, D-024, D-036; moved here by D-213
from voice-analyser's `scripts/analysis/ptdb_egg.py`, `arctic_egg.py`, `add_model.py`, `cp_dev.py`, `cp_bias.py` and
`cp_cmp.py`).

    python -m voice_analyser_bench.eval.cp_frames build ptdb ROOT OUT.npz [--every 6] [--no-praat]
    python -m voice_analyser_bench.eval.cp_frames build arctic ROOT OUT.npz [--every 3] [--no-praat]
    python -m voice_analyser_bench.eval.cp_frames add FRAMES.npz ROOT NAME CKPT          (CKPT@w200, @w0: the window)
    python -m voice_analyser_bench.eval.cp_frames report DIR MODEL,MODEL,... [B-A ...] [--table dev|bias|ranges]
                                                      [--suffix _sub] [--tiers dev]

Reference: closed-phase covariance LPC (order 12 at 10 kHz) from the laryngograph's closed phases (`closed_phase`),
beside whole-cycle LPC with the same estimator and Praat's Burg formants (sex-based ceiling, 5000 / 5500 Hz).

Frames. PTDB-TUG has no phone labels: voiced runs of the reference f0 lasting at least 80 ms; in each, the frame of
highest speech energy and the frames 20 ms either side, kept if within 15 dB of the utterance's loudest frame.
ARCTIC: the monophthong frames of its phone labels. The subsets voice-analyser scores on (`ptdb_egg_sub.npz`,
`arctic_egg_sub.npz`) are every sixth PTDB-TUG file per speaker (scan order) and every third ARCTIC file per voice
among files with vowel frames: `--every 6` and `--every 3`.

Models are added through the adapter at its default window (or CKPT@wN), with each frame's formant sigma
(NAME__sigma) and, when the model has one, its observability (NAME__obs).

Tables (each as the voice-analyser script printed it): `dev`, the F1 bias per sex on PTDB-TUG with paired
per-speaker bootstrap contrasts, then ARCTIC per voice (`cp_dev.py`); `bias`, F1-F3 median bias in Hz and cents per
sex on frames every model has (`cp_bias.py`); `ranges`, F1 bias by closed-phase F1 range, ARCTIC by vowel group,
PTDB-TUG contrasts by statistic (`cp_cmp.py`; all speakers in its files, as that script read them).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

FS_CP, ORDER = 10000, 12
FILES = {"ptdb": "ptdb_egg", "arctic": "arctic_egg"}


# ----------------------------------------------------------------------------- frames

def ptdb_frames(f0_ref: np.ndarray, x16: np.ndarray) -> np.ndarray:
    """Vowel-like frame times (s) from the reference f0 (frame i at 20 ms + 10 ms i) and the speech energy."""
    from .datasets import ptdb_tug as pt

    v = f0_ref > 0
    t = pt.FRAME_OFFSET_S + pt.HOP_S * np.arange(len(f0_ref))
    hop = 160
    e = np.array([10 * np.log10(np.mean(x16[max(0, int(tt * 16000) - hop): int(tt * 16000) + hop] ** 2) + 1e-12)
                  for tt in t])
    out, i = [], 0
    while i < len(v):
        if not v[i]:
            i += 1
            continue
        j = i
        while j < len(v) and v[j]:
            j += 1
        if (j - i) * pt.HOP_S >= 0.08:
            k = i + int(np.argmax(e[i:j]))
            for kk in (k - 2, k, k + 2):
                if i <= kk < j and e[kk] >= e.max() - 15:
                    out.append(t[kk])
        i = j
    return np.array(sorted(set(out)))


def praat_formants(x16: np.ndarray, times: np.ndarray, sex: str) -> np.ndarray:
    import parselmouth

    f = parselmouth.Sound(x16.astype(np.float64), 16000).to_formant_burg(
        maximum_formant=5000.0 if sex == "m" else 5500.0)
    out = np.full((len(times), 3), np.nan)
    for i, t in enumerate(times):
        for k in range(3):
            val = f.get_value_at_time(k + 1, float(t))
            out[i, k] = val if val == val else np.nan
    return out


def _every(keys: list[str], n: int) -> np.ndarray:
    """Every n-th item per key, in order."""
    seen: dict[str, int] = {}
    keep = []
    for k in keys:
        c = seen.get(k, 0)
        keep.append(c % n == 0)
        seen[k] = c + 1
    return np.array(keep, bool)


def build_ptdb(root, every: int = 6, praat: bool = True, only=None, log=print) -> dict:
    """PTDB-TUG reference frames. `only`: a set of utterance stems to restrict to (for checks)."""
    import soundfile as sf
    from scipy.signal import resample_poly

    from . import closed_phase as cp
    from .datasets import ptdb_tug as pt

    root = Path(root)
    rows = pt.scan(root)
    rows = [r for r, k in zip(rows, _every([r.speaker_id for r in rows], every)) if k]
    if only is not None:
        rows = [r for r in rows if Path(r.path).stem in only]
    cols = {k: [] for k in ("speaker", "sex", "utt", "t", "f0", "cq", "ncyc", "cp", "cycle", "praat")}
    for i, r in enumerate(rows):
        mic = root / r.path
        lar = Path(str(mic).replace("MIC", "LAR").replace("mic_", "lar_"))
        f0_ref = pt.load(root, r).f0
        x, sr = sf.read(mic)
        egg, _ = sf.read(lar)
        x16 = resample_poly(x, 16000, sr).astype(np.float32)
        times = ptdb_frames(np.nan_to_num(f0_ref), x16)
        if not len(times):
            continue
        res = cp.analyse(resample_poly(x, FS_CP, sr), resample_poly(egg, FS_CP, sr), FS_CP, times, order=ORDER)
        sex = "f" if "FEMALE" in r.path else "m"
        n = len(times)
        cols["speaker"] += [r.speaker_id.split(":")[-1]] * n
        cols["sex"] += [sex] * n
        cols["utt"] += [mic.stem] * n
        cols["t"].append(times)
        for k in ("f0", "cq"):
            cols[k].append(res[k])
        cols["ncyc"].append(res["n_cycles"])
        cols["cp"].append(res["cp"][:, :3])
        cols["cycle"].append(res["cycle"][:, :3])
        cols["praat"].append(praat_formants(x16, times, sex) if praat else np.full((n, 3), np.nan))
        if (i + 1) % 50 == 0:
            log(f"  {i + 1}/{len(rows)}")
    return {k: (np.array(v) if isinstance(v[0], str) else np.concatenate(v)) for k, v in cols.items()}


def build_arctic(root, every: int = 3, praat: bool = True, only=None, log=print) -> dict:
    """ARCTIC reference frames at the monophthongs; `every` counts files with vowel frames, per voice."""
    import soundfile as sf
    from scipy.signal import resample_poly

    from . import closed_phase as cp
    from .datasets import cmu_arctic as ca

    root = Path(root)
    items = [(r, it) for r in ca.scan(root) if len((it := ca.load(root, r)).times)]
    keep = _every([it.meta["voice"] for _, it in items], every)
    items = [x for x, k in zip(items, keep) if k]
    if only is not None:
        items = [(r, it) for r, it in items if Path(r.path).stem in only]
    cols = {k: [] for k in ("voice", "phone", "utt", "t", "f0", "cq", "ncyc", "cp", "cycle", "praat")}
    for i, (r, it) in enumerate(items):
        x, sr = sf.read(it.audio_path)
        res = cp.analyse(resample_poly(x[:, 0], FS_CP, sr), resample_poly(x[:, 1], FS_CP, sr), FS_CP, it.times,
                         order=ORDER)
        x16 = resample_poly(x[:, 0], 16000, sr).astype(np.float32)
        n = len(it.times)
        cols["voice"] += [it.meta["voice"]] * n
        cols["phone"] += it.meta["phones"]
        cols["utt"] += [Path(r.path).stem] * n
        cols["t"].append(it.times)
        for k in ("f0", "cq"):
            cols[k].append(res[k])
        cols["ncyc"].append(res["n_cycles"])
        cols["cp"].append(res["cp"][:, :3])
        cols["cycle"].append(res["cycle"][:, :3])
        cols["praat"].append(praat_formants(x16, it.times, it.meta["sex"]) if praat else np.full((n, 3), np.nan))
        if (i + 1) % 50 == 0:
            log(f"  {i + 1}/{len(items)}")
    return {k: (np.array(v) if isinstance(v[0], str) else np.concatenate(v)) for k, v in cols.items()}


# ----------------------------------------------------------------------------- models

def wav_path(d: dict, i: int, root) -> Path:
    """The 16 kHz-resampled audio a frame came from: PTDB-TUG (speaker) or ARCTIC (voice) frames."""
    root = Path(root)
    if "voice" in d:
        return root / f"cmu_us_{d['voice'][i]}_arctic" / "orig" / f"{d['utt'][i]}.wav"
    spk = str(d["speaker"][i])
    return root / ("FEMALE" if spk[0] == "F" else "MALE") / "MIC" / spk / f"{d['utt'][i]}.wav"


def model_columns(d: dict, root, ckpt: str, *, extras: bool = True, log=print) -> dict[str, np.ndarray]:
    """A model's F1-F3 at the frames ("F"), and with extras its sigma ("sigma", cents) and observability ("obs", NaN
    where the model has none). Each file is analysed once, through the adapter (`model_eval._analyse`)."""
    import soundfile as sf
    from scipy.signal import resample_poly

    from .model_eval import _analyse

    n = len(d["t"])
    out = {"F": np.full((n, 3), np.nan)}
    if extras:
        out["sigma"], out["obs"] = np.full((n, 3), np.nan), np.full((n, 3), np.nan)
    keys = d["voice"] if "voice" in d else d["speaker"]
    groups: dict[tuple[str, str], list[int]] = {}
    for i, (k, u) in enumerate(zip(keys, d["utt"])):
        groups.setdefault((str(k), str(u)), []).append(i)
    for m, idx in enumerate(groups.values()):
        x, sr = sf.read(wav_path(d, idx[0], root))
        x16 = resample_poly(x[:, 0] if x.ndim == 2 else x, 16000, sr).astype(np.float32)
        res = _analyse(ckpt, x16, 16000)
        j = np.clip(np.round(d["t"][idx] / 0.010).astype(int), 0, len(res["formants"]) - 1)
        out["F"][idx] = res["formants"][j, :3]
        if extras:
            out["sigma"][idx] = res["formant_sigma_cents"][j, :3]
            if "observability" in res:
                out["obs"][idx] = res["observability"][j, :3]
        if (m + 1) % 250 == 0:
            log(f"  {m + 1}/{len(groups)}")
    return out


def add_model(path, root, name: str, ckpt: str, log=print) -> bool:
    """Add NAME (and NAME__sigma, NAME__obs) to a frames file; False if it is already there."""
    path = Path(path)
    d = dict(np.load(path, allow_pickle=True))
    if name in d:
        log(f"{path.name}: {name} already there")
        return False
    c = model_columns(d, root, ckpt, log=log)
    d[name], d[f"{name}__sigma"] = c["F"], c["sigma"]
    if np.isfinite(c["obs"]).any():
        d[f"{name}__obs"] = c["obs"]
    np.savez(path, **d)
    log(f"{path.name}: added {name}")
    return True


# ----------------------------------------------------------------------------- tables

def _tier_mask(speakers, tiers) -> np.ndarray:
    from . import tiers as T

    tmap = T.load()
    allowed = set(tiers)
    return np.array([tmap.get(str(s) if ":" in str(s) else f"ptdb_tug:{s}") in allowed for s in speakers])


def table_dev(folder, models: list[str], pairs: list[tuple[str, str]], tiers=("dev",), suffix: str = "_sub") -> list[str]:
    """F1 bias per sex on PTDB-TUG (the tiers' speakers), paired per-speaker contrasts B - A (median over speakers,
    4000 resamples of speakers, seed 0); ARCTIC per voice (dev only)."""
    rng = np.random.default_rng(0)
    d = dict(np.load(Path(folder) / f"ptdb_egg{suffix}.npz", allow_pickle=True))
    allowed = set(tiers)
    out = [f"tiers: {','.join(sorted(allowed))}"]
    ok = np.isfinite(d["cp"][:, 0]) & np.all([np.isfinite(d[e][:, 0]) for e in models], 0) & _tier_mask(d["speaker"], tiers)
    for g in np.unique(d["sex"]):
        m = ok & (d["sex"] == g)
        r = d["cp"][m, 0]
        spk = np.unique(d["speaker"][m])
        out.append(f"PTDB-TUG {'+'.join(sorted(allowed))} {g}: {m.sum()} frames, {len(spk)} speakers; "
                   "F1 - closed phase, median signed (|err|)")
        for e in models:
            x = d[e][m, 0] - r
            out.append(f"  {e:20s} {np.median(x):+6.1f} ({np.median(np.abs(x)):5.1f})")
        for b, a in pairs:
            per = np.array([np.median(d[b][m & (d['speaker'] == s), 0] - d['cp'][m & (d['speaker'] == s), 0])
                            - np.median(d[a][m & (d['speaker'] == s), 0] - d['cp'][m & (d['speaker'] == s), 0])
                            for s in spk])
            bs = [np.median(rng.choice(per, len(per))) for _ in range(4000)]
            out.append(f"  bias {b} - {a}: {np.median(per):+5.1f} [{np.percentile(bs, 2.5):+.1f}, "
                       f"{np.percentile(bs, 97.5):+.1f}]  per speaker {np.round(per).astype(int).tolist()}")
    a = dict(np.load(Path(folder) / f"arctic_egg{suffix}.npz", allow_pickle=True))
    ok = np.isfinite(a["cp"][:, 0]) & np.all([np.isfinite(a[e][:, 0]) for e in models], 0)
    for v in np.unique(a["voice"]):
        m = ok & (a["voice"] == v)
        out.append(f"ARCTIC {v} ({m.sum()} frames): "
                   + "  ".join(f"{e} {np.median(a[e][m, 0] - a['cp'][m, 0]):+.0f}" for e in models))
    return out


def table_bias(folder, models: list[str], tiers=("dev",), suffix: str = "_sub") -> list[str]:
    """Median model minus closed phase, F1-F3, per sex, in Hz and cents, on frames where every model and the
    reference have a value. Lines "BIAS <model> <sex> F1 F2 F3" (Hz) and "CENTS ..."."""
    d = dict(np.load(Path(folder) / f"ptdb_egg{suffix}.npz", allow_pickle=True))
    keep = _tier_mask(d["speaker"], tiers)
    out = []
    for sex in ("f", "m"):
        for m in models:
            hz, ce = [], []
            for j in range(3):
                ok = keep & (d["sex"] == sex) & np.isfinite(d["cp"][:, j]) & np.all([np.isfinite(d[x][:, j]) for x in models], 0)
                hz.append(np.median(d[m][ok, j] - d["cp"][ok, j]))
                ce.append(np.median(1200 * np.log2(d[m][ok, j] / d["cp"][ok, j])))
            out.append(f"BIAS {m} {sex} " + " ".join(f"{x:+.1f}" for x in hz))
            out.append(f"CENTS {m} {sex} " + " ".join(f"{x:+.1f}" for x in ce))
    return out


RANGES = ((0, 450), (450, 650), (650, 5000))
VOWEL_GROUPS = {"close (iy ih uw uh)": ("iy", "ih", "uw", "uh"), "mid (eh ah er ao)": ("eh", "ah", "er", "ao"),
                "open (ae aa)": ("ae", "aa")}


def table_ranges(folder, models: list[str], pairs: list[tuple[str, str]], suffix: str = "") -> list[str]:
    """F1 bias by closed-phase F1 range; ARCTIC by vowel group; PTDB-TUG paired per-speaker contrasts (2000
    resamples, seed 0) of bias, |error|, low-F1 and high-F1 bias. Every speaker in the files (no tier filter)."""
    rng = np.random.default_rng(0)
    E = tuple(models)
    out = []
    for f, grp in (("arctic_egg", "voice"), ("ptdb_egg", "sex")):
        d = dict(np.load(Path(folder) / f"{f}{suffix}.npz"))
        ok = np.isfinite(d["cp"][:, 0]) & np.all([np.isfinite(d[e][:, 0]) for e in E], 0)
        out += ["", f"{f}: {ok.sum()} frames. F1 vs closed phase: median signed (median |err|); by cp F1 <450 / 450-650 / >650"]
        for g in np.unique(d[grp]):
            m = ok & (d[grp] == g)
            r = d["cp"][m, 0]
            out.append(f"  {g} ({m.sum()} frames, cp F1 median {np.median(r):.0f})")
            for e in E:
                x = d[e][m, 0] - r
                rg = " / ".join(f"{np.median(x[(r >= lo) & (r < hi)]):+4.0f}" for lo, hi in RANGES)
                out.append(f"    {e:6s} {np.median(x):+5.1f} ({np.median(np.abs(x)):4.1f})   {rg}")
            if grp == "voice":
                for gname, ph in VOWEL_GROUPS.items():
                    mm = m & np.isin(d["phone"], ph)
                    out.append(f"      {gname:20s} n {mm.sum():5d}: "
                               + "  ".join(f"{e} {np.median(d[e][mm, 0] - d['cp'][mm, 0]):+4.0f}" for e in E))
            else:
                spk = np.unique(d["speaker"][m])
                stats = (("bias", lambda e, mm: np.median(d[e][mm, 0] - d["cp"][mm, 0])),
                         ("|err|", lambda e, mm: np.median(np.abs(d[e][mm, 0] - d["cp"][mm, 0]))),
                         ("low-F1 bias", lambda e, mm: np.median((d[e][mm, 0] - d["cp"][mm, 0])[d["cp"][mm, 0] < 450])),
                         ("high-F1 bias", lambda e, mm: np.median((d[e][mm, 0] - d["cp"][mm, 0])[d["cp"][mm, 0] >= 650])))
                for stat, fn in stats:
                    for b_, a_ in pairs:
                        per = np.array([fn(b_, m & (d["speaker"] == s)) - fn(a_, m & (d["speaker"] == s)) for s in spk])
                        bs = [np.median(rng.choice(per, len(per))) for _ in range(2000)]
                        out.append(f"    {b_:5s} - {a_:5s} {stat:12s} {np.median(per):+5.1f} "
                                   f"[{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]")
    return out


def main(argv: list[str]) -> int:
    import argparse

    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m voice_analyser_bench.eval.cp_frames", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("corpus", choices=("ptdb", "arctic"))
    b.add_argument("root")
    b.add_argument("out")
    b.add_argument("--every", type=int)
    b.add_argument("--no-praat", action="store_true")
    a = sub.add_parser("add")
    a.add_argument("frames")
    a.add_argument("root")
    a.add_argument("name")
    a.add_argument("ckpt")
    r = sub.add_parser("report")
    r.add_argument("folder")
    r.add_argument("models")
    r.add_argument("pairs", nargs="*", metavar="B-A")
    r.add_argument("--table", choices=("dev", "bias", "ranges"), default="dev")
    r.add_argument("--suffix", help="file suffix (default _sub for dev and bias, none for ranges)")
    r.add_argument("--tiers", default=os.environ.get("VA_TIERS", "dev"))
    x = p.parse_args(argv)
    log = lambda m: print(m, flush=True)  # noqa: E731
    if x.cmd == "build":
        f = build_ptdb if x.corpus == "ptdb" else build_arctic
        kw = {} if x.every is None else {"every": x.every}
        d = f(x.root, praat=not x.no_praat, log=log, **kw)
        np.savez(x.out, **d)
        log(f"saved {len(d['t'])} frames")
    elif x.cmd == "add":
        add_model(x.frames, x.root, x.name, x.ckpt, log=log)
    else:
        models = x.models.split(",")
        pairs = [tuple(q.split("-", 1)) for q in x.pairs]
        tiers = tuple(x.tiers.split(","))
        if x.table == "dev":
            lines = table_dev(x.folder, models, pairs, tiers, "_sub" if x.suffix is None else x.suffix)
        elif x.table == "bias":
            lines = table_bias(x.folder, models, tiers, "_sub" if x.suffix is None else x.suffix)
        else:
            lines = table_ranges(x.folder, models, pairs, x.suffix or "")
        print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
