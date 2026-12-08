"""Suitability profile (voice-analyser D-213): what a model is fit for, by use, from the results that exist for it.

    python -m voice_analyser_bench.profile MODEL [MODEL ...] [--probes reports/probes] [--gold-cache DIR]
                                           [--cp DIR] [--cp-suffix _sub] [--tiers dev] [--out reports/profile]

Descriptive only: values, no pass or fail. Each use gathers the synthetic probes that bear on it and, where the bench
has one, a real-voice measure beside them. The probes are rendered with voice-analyser-synth, so a model trained on
those synthesisers has a home advantage on them: a good probe result is necessary, not sufficient, and the real-voice
rows are the check. Whether a value is good enough for a use is a tolerance that depends on the use; none is set here.

Sources (any that are missing are listed as "not scored"):
- D-050's probes: <probes>/<probe>/<model>.json (`probes.run`, `channel`, `scale`, `reversal`): slopes with their
  ideal (1 equivariant, 0 invariant) and 95 % interval; "change" arms in log2 (0 ideal).
- The vowel plane, length-f0 and noise-gap probes: <probes>/<probe>_measures/<model>.json (their `measures` command).
- Gold sets: the prediction caches `eval.paired` writes (<gold-cache>/<model>__hillenbrand.npz, __ptdb_tug.npz).
- Closed phase: the model's column in <cp>/ptdb_egg<suffix>.npz (`cp_frames add`).
Real-voice rows use the tiers' speakers only (dev by default; semi-private is a use to log).
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np

# (label, probe, measure-key regex): D-050 probe measures shown under each use
USES = {
    "Tract length": [
        ("length change read as length", "counterfactual", r"^length/all/VTL$"),
        ("f0 change read as length", "counterfactual", r"^f0/all/VTL$"),
        ("time stretch read as length", "stretch", r"^stretch/all/VTL$"),
        ("larynx height read as length (x: the instantaneous length's change)", "articulation", r"^larynx/all/VTL$"),
        ("lip protrusion read as length", "articulation", r"^lips/all/VTL$"),
    ],
    "Formants at high f0": [
        ("f0 change moving F1", "counterfactual", r"^f0/all/F1$"),
        ("f0 change moving F2", "counterfactual", r"^f0/all/F2$"),
        ("F1 following a length change, bandwidths held", "bwhold", r"^length_bwhold/all/F1$"),
        ("F1 following its own shift", "shift", r"^shiftF1/all/F1$"),
    ],
    "Long or messy recordings": [
        ("F1 after a time offset (log2 change)", "timing", r"^offset_\d+/change/F1$"),
        ("F1 with 2 s of padding (log2 change)", "timing", r"^pad_2s/change/F1$"),
    ],
    "Phone or codec audio": [
        ("F1 change through a codec (cents)", "channel", r"^codec_[^/]+/F1/change_cents$"),
        ("F1 change with gain (log2)", "gain", r"^gain_[^/]+/change/F1$"),
        ("F1 change with clipping, DC, resampling (log2)", "chain", r"^(clip|dc|resample)/change/F1$"),
    ],
    "Breathy or atypical voices": [
        ("F1 change with the voice source's Rd (log2)", "voice", r"^rd_[^/]+/change/F1$"),
        ("F1 change with HNR (log2)", "voice", r"^hnr_[^/]+/change/F1$"),
        ("F1 with wider bandwidths", "bandwidth", r"^bw/all/F1$"),
        ("F1 with a nasal or subglottal pole-zero pair (log2 change)", "polezero", r"^(nasal|subglottal)/change/F1$"),
    ],
}


def _measures(probe: str, d: dict) -> dict[str, dict]:
    from .accept import probe_measures

    out = probe_measures(probe, d)
    for k, v in d.items():  # keep the intervals, which probe_measures drops
        if k in out and isinstance(v, dict):
            out[k]["low"], out[k]["high"] = v.get("low"), v.get("high")
        elif k in out and isinstance(v, list) and len(v) == 3:
            out[k]["low"], out[k]["high"] = float(v[1]), float(v[2])
    return out


def _fmt(m: dict, ideal: bool = True) -> str:
    iv = f" [{m['low']:+.3f}, {m['high']:+.3f}]" if m.get("low") is not None else ""
    return f"{m['point']:+.3f}{iv}" + (f" (ideal {m['ideal']:g})" if ideal else "")


def _probe_rows(model: str, probes: Path, rows: list[tuple[str, str, str]]) -> tuple[list[str], dict]:
    lines, js = [], {}
    for label, probe, pat in rows:
        f = probes / probe / f"{model}.json"
        if not f.exists():
            lines.append(f"  {label}: not scored ({probe})")
            continue
        ms = _measures(probe, json.loads(f.read_text(encoding="utf-8")))
        hit = {k: v for k, v in ms.items() if re.search(pat, k)}
        if not hit:
            lines.append(f"  {label}: not in this probe's output ({probe})")
            continue
        js[label] = {k: v for k, v in hit.items()}
        if len(hit) == 1:
            lines.append(f"  {label}: {_fmt(next(iter(hit.values())))}  ({probe})")
        else:
            ideals = {v["ideal"] for v in hit.values()}
            one = len(ideals) == 1
            lines.append(f"  {label} ({probe}{f', ideal {next(iter(ideals)):g}' if one else ''}): "
                         + "; ".join(f"{k.split('/')[0]} {_fmt(v, not one)}" for k, v in hit.items()))
    return lines, js


def _load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))["measures"] if path.exists() else None


def _tier_mask(speakers, tiers) -> np.ndarray:
    from .eval import tiers as T

    tmap = T.load()
    return np.array([T.tier_of(str(s), tmap) in set(tiers) for s in speakers])


def profile(model: str, probes="reports/probes", gold_cache=None, cp=None, cp_suffix: str = "_sub",
            tiers=("dev",)) -> tuple[list[str], dict]:
    probes = Path(probes)
    L = [f"Suitability profile: {model} (descriptive; no pass or fail; see the module's notes on synthetic probes)",
         f"real-voice rows: tiers {','.join(tiers)}"]
    J: dict = {"model": model, "tiers": list(tiers), "uses": {}}
    lf = _load(probes / "length_f0_measures" / f"{model}.json")
    vp = _load(probes / "vowelplane_measures" / f"{model}.json")
    ng = _load(probes / "noise_gaps_measures" / f"{model}.json")
    hill = Path(gold_cache) / f"{model}__hillenbrand.npz" if gold_cache else None
    ptdb = Path(gold_cache) / f"{model}__ptdb_tug.npz" if gold_cache else None
    cpf = Path(cp) / f"ptdb_egg{cp_suffix}.npz" if cp else None

    for use, rows in USES.items():
        L += ["", f"== {use}"]
        lines, js = _probe_rows(model, probes, rows)
        extra: dict = {}
        if use == "Tract length":
            if lf and "vtl" in lf:
                m = lf["vtl"]
                lines.append(f"  length against f0 (length_f0): {m['slope']:+.3f} cm per octave [{m['lo']:+.3f}, {m['hi']:+.3f}] "
                             f"(null {m['null97.5']:.3f}); bias by true length (cm) "
                             + ", ".join(f"{k} {v:+.2f}" for k, v in m["bias_by_length_cm"].items())
                             + f"; spread over vowels {m['vowel_range_cm']:.2f} cm, back rounded - others {m['back_minus_others_cm']:+.2f} cm")
                extra["length_f0"] = m
            else:
                lines.append("  length against f0: not scored (length_f0)" if lf is None else "  length against f0: no length output")
            lines.append("  real voices: none in the bench (MRI lengths stay in voice-analyser's tiers)")
        elif use == "Formants at high f0":
            if vp:
                by_f0 = {}
                for f0 in (100, 200, 300, 400):
                    ks = [k for k in vp if k.startswith("clean|") and k.endswith(f"|f{f0}")]
                    by_f0[f0] = {q: float(np.mean([vp[k][q] for k in ks]))
                                 for q in ("F1_median_abs_error_cents", "F1_slope", "F1_stripe", "fold_F1_to_F2")}
                lines.append("  vowel plane, clean, mean over tract lengths, by f0: " + "; ".join(
                    f"{f0} Hz F1 |err| {v['F1_median_abs_error_cents']:.0f} c, slope {v['F1_slope']:.2f}, harmonic locking {v['F1_stripe']:+.3f}, "
                    f"F1 read as F2 {100 * v['fold_F1_to_F2']:.1f} %" for f0, v in by_f0.items()))
                extra["vowelplane_by_f0"] = by_f0
            else:
                lines.append("  vowel plane: not scored (vowelplane)")
            if hill and hill.exists():
                d = np.load(hill, allow_pickle=True)
                keep = _tier_mask(d["speaker"], tiers)
                mae = {}
                for g, members in (("men", ("men",)), ("women", ("women",)), ("children", ("boys", "girls"))):
                    m = keep & np.isin(d["group"], members) & np.isfinite(d["ref"][:, 0]) & np.isfinite(d["est"][:, 0])
                    if m.any():
                        mae[g] = float(np.mean(np.abs(d["est"][m, 0] - d["ref"][m, 0])))
                lines.append("  real voices, Hillenbrand F1 MAE (Hz): " + ", ".join(f"{g} {v:.1f}" for g, v in mae.items()))
                extra["hillenbrand_F1_mae_hz"] = mae
            else:
                lines.append("  real voices, Hillenbrand: not scored (gold cache)")
            if cpf and cpf.exists():
                d = np.load(cpf, allow_pickle=True)
                if model in d.files:
                    keep = _tier_mask([s if ":" in str(s) else f"ptdb_tug:{s}" for s in d["speaker"]], tiers)
                    cpb = {}
                    for sex, lab in (("f", "women"), ("m", "men")):
                        m = keep & (d["sex"] == sex) & np.isfinite(d["cp"][:, 0]) & np.isfinite(d[model][:, 0])
                        if m.any():
                            x = d[model][m, 0] - d["cp"][m, 0]
                            cpb[lab] = {"median_bias_hz": float(np.median(x)), "median_abs_hz": float(np.median(np.abs(x))),
                                        "frames": int(m.sum())}
                    lines.append("  real voices, PTDB-TUG closed-phase F1 (Hz): " + "; ".join(
                        f"{k} bias {v['median_bias_hz']:+.1f}, |err| {v['median_abs_hz']:.1f}" for k, v in cpb.items()))
                    extra["closed_phase_F1"] = cpb
                else:
                    lines.append("  real voices, closed phase: not scored (cp_frames add)")
            else:
                lines.append("  real voices, closed phase: not scored (no frames file)")
        elif use == "Long or messy recordings":
            if ng:
                far = {k: v["sonorant_share_by_distance_s"].get("3-99") for k, v in ng.items()}
                lines.append("  noise-only stretches more than 3 s from speech called sonorant (noise_gaps): "
                             + ", ".join(f"{k} {v:.0%}" if v is not None else f"{k} -" for k, v in far.items()))
                extra["noise_gaps_far_share"] = far
            else:
                lines.append("  noise gaps: not scored (noise_gaps)")
            if vp:
                lag = vp.get("clean|lag", {})
                il = vp.get("clean|interleaved", {})
                lines.append("  vowel plane, clean: lag behind a moving vowel " + ", ".join(f"{k.split('_')[-1]} {v:+.1f} ms" for k, v in lag.items())
                             + (f"; after a change of voice F1 |err| {il['F1_err_first300ms']:.0f} c in the first 300 ms vs {il['F1_err_rest']:.0f} c after"
                                if il else ""))
                extra["vowelplane_lag"], extra["vowelplane_interleaved"] = lag, il
            if ptdb and ptdb.exists():
                d = np.load(ptdb, allow_pickle=True)
                keep = _tier_mask(d["speaker"], tiers)
                r, e = d["ref"], d["est"]
                v = keep & np.isfinite(r) & (r > 0)
                hit = np.isfinite(e[v]) & (e[v] > 0) & (np.abs(1200 * np.log2(np.where(e[v] > 0, e[v], 1) / r[v])) <= 50)
                lines.append(f"  real voices, PTDB-TUG f0 raw pitch accuracy: {100 * hit.mean():.1f} % of reference-voiced frames")
                extra["ptdb_rpa"] = float(100 * hit.mean())
        elif use == "Phone or codec audio":
            if vp:
                rv = {c: float(np.mean([vp[k]["F1_median_abs_error_cents"] for k in vp if k.startswith(c + "|") and "|L" in k]))
                      for c in ("clean", "reverb_0.4", "reverb_0.8")}
                lines.append("  vowel plane F1 |err| (cents, mean over lengths and f0): " + ", ".join(f"{k} {v:.0f}" for k, v in rv.items()))
                extra["vowelplane_reverb"] = rv
        elif use == "Breathy or atypical voices":
            lines.append("  real voices: none in the bench yet (Saarbrücken is evaluation-only and has no bench loader; "
                         "OPENGLOT II's adduction series is loadable but has no standard scoring)")
        L += lines
        J["uses"][use] = {"probes": js, **extra}
    return L, J


def main(argv: list[str]) -> int:
    import argparse

    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(prog="python -m voice_analyser_bench.profile", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("models", nargs="+")
    p.add_argument("--probes", default="reports/probes")
    p.add_argument("--gold-cache")
    p.add_argument("--cp")
    p.add_argument("--cp-suffix", default="_sub")
    p.add_argument("--tiers", default="dev")
    p.add_argument("--out", default="reports/profile")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for m in a.models:
        lines, js = profile(m, a.probes, a.gold_cache, a.cp, a.cp_suffix, tuple(a.tiers.split(",")))
        (out / f"{m}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        (out / f"{m}.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
        print("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
