"""Milestone acceptance: a candidate model's seed mean against a baseline's, on the gold sets (dev deciding,
semi-private confirming), the synthetic hard-case suite and the probe tally. Generalised from voice-analyser's
`scripts/analysis/d163_accept.py` (D-163, M3's acceptance) for D-164; the rule, its tolerances and every printed line
are D-163's, with the names taken from a spec file. The dropped-formant report is not part of the bench (D-164
amendment 1).

    python -m voice_analyser_bench.accept SPEC gold TIER      -> <cache>/: gold-set predictions (Hillenbrand, PTDB-TUG, MIR-1K, MDB)
    python -m voice_analyser_bench.accept SPEC suite          -> <cache>/suite_<model>.json
    python -m voice_analyser_bench.accept SPEC closed-phase   -> <cache>/closed_phase.npz: each model's F1-F3 at the reference frames
    python -m voice_analyser_bench.accept SPEC report TIER    -> <out>/gold_<tier>.{txt,json}
    python -m voice_analyser_bench.accept SPEC reading        -> <out>/reading.{txt,json}
    python -m voice_analyser_bench.accept SPEC reported       -> <out>/reported.{txt,json} (deciding nothing)

TIER is dev or semi; semi runs only inside an opening (`voice_analyser_bench.eval.openings run ... -- COMMAND`). Probe scores
are read from <probes>/<probe>/<model>.json, written by the probe modules (`voice_analyser_bench.eval.probes.run score`, and
`channel`, `scale`, `reversal`). Models are loaded through the adapter (`voice_analyser_bench.model`); the device comes from
$VA_DEVICE through `voice_analyser_bench.device`.

The spec is JSON; relative paths are relative to the spec file:

    {"name": "D-163", "title": "M3's acceptance",
     "candidate": {"label": "teacher v3.1", "short": "v3.1", "models": {"<name>": "<checkpoint>", ...}},
     "baseline": {"label": "teacher v2", "short": "v2", "models": {...}},
     "single_seed_fallback": false,      (D-163's fallback: a margin must also exceed the candidate's seed spread)
     "tagged": "<candidate model>",      (reported: the tagged checkpoint alone against each baseline seed)
     "seed": 163,                        (the bootstrap's)
     "cache": "...", "out": "...", "suite": "<suite_v1 dir>", "probes": "<probe scores dir>",
     "closed_phase": {"reference": "<npz: speaker, sex, utt, t, cp>", "audio_root": "<PTDB-TUG root>"},
     "config": ["data.root=...", "data.manifests=..."]}   (overrides of voice_analyser_bench.config, for the gold sets)

The closed-phase reference holds PTDB-TUG frames with their closed-phase covariance LPC formants (`cp`, Hz, frames x
3+), as voice-analyser's `scripts/analysis/ptdb_egg.py` made them (D-019; every third of its files per speaker for M3).
"""

from __future__ import annotations

import json
import os
import sys
from math import comb
from pathlib import Path

import numpy as np

N_BOOT = 1000
GROUPS = ("men", "women", "boys", "girls")
F0_SETS = ("ptdb_tug", "mir1k", "mdb_stem_synth")
GOLD_SETS = ("hillenbrand", *F0_SETS)  # what an opening for `gold semi` and `report semi` must cover
# D-163's tolerances
TOL_DR, TOL_RPA, TOL_CP, TOL_SUITE = 1.0, 0.5, 5.0, 1.0
# D-163 amendment 1: the probe tally's resolution floor per unit
FLOOR = {"slope": 0.02, "log2": 0.004, "cents": 5.0, "hz": 2.0}
OUTPUT_GROUP = {"F1": "F1", "F2": "F2", "F3": "F3", "F4": "F4", "B1": "bandwidths", "B2": "bandwidths",
                "B3": "bandwidths", "B4": "bandwidths", "f0": "f0"}
THRESHOLDS = Path(__file__).parent / "eval/probes/thresholds.json"
BANDS = ((0, 150), (150, 250), (250, 350), (350, 2000))


class Spec:
    def __init__(self, path: str | Path):
        path = Path(path)
        s = json.loads(path.read_text(encoding="utf-8"))
        base = path.resolve().parent

        def p(x):
            return (base / x).resolve() if x is not None else None

        self.name, self.title = s["name"], s.get("title", "acceptance")
        self.cand_label, self.cand_short = s["candidate"]["label"], s["candidate"]["short"]
        self.base_label, self.base_short = s["baseline"]["label"], s["baseline"]["short"]
        self.ckpt = {m: str(p(c)) for side in ("candidate", "baseline") for m, c in s[side]["models"].items()}
        self.A = tuple(s["candidate"]["models"])  # candidate's models (seeds)
        self.B = tuple(s["baseline"]["models"])
        self.fallback = bool(s.get("single_seed_fallback", False))
        self.tagged = s.get("tagged")
        self.seed = int(s.get("seed", 0))
        self.cache, self.out = p(s["cache"]), p(s["out"])
        self.suite = p(s.get("suite"))
        self.probes = p(s.get("probes"))
        cp = s.get("closed_phase") or {}
        self.cp_ref, self.cp_audio = p(cp.get("reference")), p(cp.get("audio_root"))
        self.config = list(s.get("config", []))
        assert len(self.A) >= 2 or self.fallback, "the rule compares seed means: two candidate seeds"

    @property
    def models(self) -> tuple[str, ...]:
        return self.A + self.B

    @property
    def cp_path(self) -> Path:
        return self.cache / "closed_phase.npz"


# ---------------------------------------------------------------------------------------------------------- inference
def cmd_gold(S: Spec, tier: str) -> None:
    from .config import load_config
    from .eval.model_eval import teacher_baselines
    from .eval.report import run_f0_baseline, run_formant_baseline, run_frame_labels

    from .eval.tiers import unlock

    assert tier in ("dev", "semi")
    unlock((tier,), GOLD_SETS)
    cfg = load_config(None, S.config)
    log = lambda m: print(m, flush=True)  # noqa: E731
    S.cache.mkdir(parents=True, exist_ok=True)
    for m in S.models:
        fb, f0b = teacher_baselines(S.ckpt[m], m)
        run_formant_baseline(fb, cfg, S.cache, False, log, tiers=(tier,))
        for c in F0_SETS:
            run_f0_baseline(f0b, c, cfg, S.cache, False, log, tiers=(tier,))
    run_frame_labels("ptdb_tug", cfg, S.cache, False, log, tiers=(tier,))


def cmd_suite(S: Spec) -> None:
    from .eval.model_eval import suite_metrics

    S.cache.mkdir(parents=True, exist_ok=True)
    for m in S.models:
        p = S.cache / f"suite_{m}.json"
        if not p.exists():
            p.write_text(json.dumps(suite_metrics(S.ckpt[m], S.suite, print), indent=1), encoding="utf-8")


def _ptdb_wav(root: Path, spk: str, utt: str) -> Path:
    return root / ("FEMALE" if spk[0] == "F" else "MALE") / "MIC" / spk / f"{utt}.wav"


def cmd_closed_phase(S: Spec) -> None:
    """Each model's F1-F3 at the reference's frames, through the adapter at its default window (voice-analyser's
    `add_model.py` did this for D-163, its GPU path batching files of equal length; D-164 amendment 1).

    Reads dev speakers, and semi-private ones only inside an opening that covers PTDB-TUG; the rest stay NaN until then."""
    import soundfile as sf
    from scipy.signal import resample_poly

    from .eval import openings, tiers as T
    from .eval.model_eval import _analyse

    allowed = T.unlock(("dev", "semi") if os.environ.get(openings.USE_ENV) else ("dev",), ("ptdb_tug",))
    tmap = T.load()
    out = S.cp_path
    if out.exists():
        d = dict(np.load(out, allow_pickle=False))
    else:
        ref = np.load(S.cp_ref, allow_pickle=True)
        d = {k: np.asarray(ref[k]).astype(str) if k in ("speaker", "sex", "utt") else ref[k]
             for k in ("speaker", "sex", "utt", "t", "cp")}
    groups: dict[tuple[str, str], list[int]] = {}
    for i, (k, u) in enumerate(zip(d["speaker"], d["utt"])):
        if T.tier_of(str(k) if ":" in str(k) else f"ptdb_tug:{k}", tmap) in allowed:
            groups.setdefault((str(k), str(u)), []).append(i)
    for m in S.models:
        col = d.get(m, np.full((len(d["t"]), 3), np.nan))
        todo = {g: idx for g, idx in groups.items() if np.isnan(col[idx]).all()}
        if not todo:
            print(f"closed phase: {m} already there", flush=True)
            continue
        for n, ((spk, utt), idx) in enumerate(todo.items()):
            x, sr = sf.read(_ptdb_wav(S.cp_audio, spk, utt))
            x16 = resample_poly(x[:, 0] if x.ndim == 2 else x, 16000, sr).astype(np.float32)
            res = _analyse(S.ckpt[m], x16, 16000)
            j = np.clip(np.round(d["t"][idx] / 0.010).astype(int), 0, len(res["formants"]) - 1)
            col[idx] = res["formants"][j, :3]
            if (n + 1) % 250 == 0:
                print(f"  {m}: {n + 1}/{len(todo)}", flush=True)
        d[m] = col
        S.cache.mkdir(parents=True, exist_ok=True)
        np.savez(out, **d)
        print(f"closed phase: added {m}", flush=True)


# ------------------------------------------------------------------------------------------------------------ scoring
def _boot_idx(n: int, rng) -> np.ndarray:
    return rng.integers(0, n, (N_BOOT, n))


def _contrast(S: Spec, stat_by_model: dict[str, np.ndarray]) -> np.ndarray:
    """Seed mean of the candidate minus seed mean of the baseline, element-wise over [point, resamples...]."""
    return np.mean([stat_by_model[m] for m in S.A], 0) - np.mean([stat_by_model[m] for m in S.B], 0)


def _summ(x: np.ndarray) -> dict:
    lo, hi = np.percentile(x[1:], [2.5, 97.5])
    return {"point": float(x[0]), "low": float(lo), "high": float(hi)}


def _spread(S: Spec, stat: dict) -> float:
    return float(abs(stat[S.A[0]][0] - stat[S.A[1]][0])) if len(S.A) > 1 else 0.0


def _per_speaker(spk: np.ndarray, vals: dict[str, np.ndarray], mask: np.ndarray):
    """Speakers and per-speaker sums of each value (rows: speakers) for frames or tokens in mask."""
    sp = np.unique(spk[mask])
    idx = np.searchsorted(sp, spk[mask])
    return sp, {k: np.bincount(idx, weights=v[mask].astype(float), minlength=len(sp)) for k, v in vals.items()}


def _mean_error(spk: np.ndarray, err: dict[str, np.ndarray], mask: np.ndarray, rng) -> tuple[dict, dict]:
    """Mean error per model as [point, resamples], over the frames of `mask` where every model gives a value, and the
    share of `mask` each model gives a value for. A missing value is never scored as an error of 0: it drops the frame
    for all models, so they stay paired, and shows in the share (and in the detection rates, which count it as a miss)."""
    found = {m: np.isfinite(e) for m, e in err.items()}
    both = mask & np.logical_and.reduce(list(found.values()))
    if not both.any():
        raise ValueError("no frame where every model gives a value")
    sp, sums = _per_speaker(spk, {**{m: np.where(both, e, 0.0) for m, e in err.items()}, "n": np.ones(len(spk))}, both)
    stat = _ratio_stat({m: sums[m] for m in err}, sums["n"], _boot_idx(len(sp), rng))
    return stat, {m: float(f[mask].mean()) for m, f in found.items()}


def _ratio_stat(sums_num: dict, sums_den: np.ndarray, boot: np.ndarray, scale: float = 1.0) -> dict[str, np.ndarray]:
    """[point, resamples] of sum(num) / sum(den) * scale per model."""
    out = {}
    for m, num in sums_num.items():
        pt = num.sum() / sums_den.sum()
        bs = num[boot].sum(1) / sums_den[boot].sum(1)
        out[m] = scale * np.r_[pt, bs]
    return out


def cmd_report(S: Spec, tier: str) -> dict:
    from .eval import tiers as T

    T.unlock((tier,), GOLD_SETS)
    from .eval.metrics import cents_error
    from .eval.report import FORMANT_CORPUS, _cache_path, _tier_tag

    models, A, B = S.models, S.A, S.B
    rng = np.random.default_rng(S.seed)
    res: dict = {"tier": tier, "candidate": list(A), "baseline": list(B), "fallback": S.fallback}
    lines = [f"{S.name}, {tier}: {S.cand_label} seed mean ({' + '.join(A)}) minus {S.base_label} "
             f"({' + '.join(B)}{', single-seed fallback' if S.fallback else ''}); paired bootstrap over speakers, "
             f"{N_BOOT} resamples, 95 %.", ""]

    def load(name, corpus):
        return dict(np.load(_cache_path(S.cache, name, corpus, (tier,)), allow_pickle=True))

    # Hillenbrand
    H = {m: load(m, FORMANT_CORPUS) for m in models}
    ref, spk, grp = H[models[0]]["ref"], H[models[0]]["speaker"].astype(str), H[models[0]]["group"].astype(str)
    for m in models:
        assert np.array_equal(H[m]["ref"], ref, equal_nan=True)
    hil = {}
    for k in range(4):
        ok = np.isfinite(ref[:, k])
        err = {m: np.abs(H[m]["est"][:, k] - ref[:, k]) for m in models}
        hit = {m: (err[m] <= 0.2 * ref[:, k]) & (err[m] <= 200) for m in models}
        mae, found = _mean_error(spk, err, ok, rng)
        hil[f"F{k + 1} MAE"] = {**_summ(_contrast(S, mae)), **{m: float(mae[m][0]) for m in models},
                                "spread_candidate": _spread(S, mae), "found": found}
        if k < 3:
            for g in GROUPS:
                mk = ok & (grp == g)
                sp, sums = _per_speaker(spk, {**{m: hit[m] for m in models}, "n": np.ones(len(spk))}, mk)
                boot = _boot_idx(len(sp), rng)
                dr = _ratio_stat({m: sums[m] for m in models}, sums["n"], boot, 100.0)
                hil[f"F{k + 1} DR {g}"] = {**_summ(_contrast(S, dr)), **{m: float(dr[m][0]) for m in models},
                                           "spread_candidate": _spread(S, dr)}
        if k == 0:  # reported: women's and children's F1 MAE
            for name, gs in (("women", ("women",)), ("children", ("boys", "girls"))):
                mk = ok & np.isin(grp, gs)
                mae, _ = _mean_error(spk, err, mk, rng)
                hil[f"F1 MAE {name} (reported)"] = {**_summ(_contrast(S, mae)), **{m: float(mae[m][0]) for m in models}}
    res["hillenbrand"] = hil

    # f0 sets: RPA on voiced reference frames, voicing F1 on PTDB-TUG
    f0res = {}
    for c in F0_SETS:
        D = {m: load(m, c) for m in models}
        r, s = D[models[0]]["ref"], D[models[0]]["speaker"].astype(str)
        rv = np.isfinite(r) & (r > 0)
        hits = {}
        for m in models:
            e = D[m]["est"]
            ok = np.isfinite(e) & (e > 0) & rv
            h = np.zeros(len(r), bool)
            h[ok] = np.abs(cents_error(e[ok], r[ok])) <= 50
            hits[m] = h
        masks = [("all frames", rv)]
        if c == "ptdb_tug":
            lab = np.load(S.cache / f"labels__ptdb_tug{_tier_tag((tier,))}.npz", allow_pickle=True)["labels"]
            masks.append(("modal", rv & (lab == "modal")))
        for nm, mk in masks:
            sp, sums = _per_speaker(s, {**hits, "n": np.ones(len(r))}, mk)
            boot = _boot_idx(len(sp), rng)
            rpa = _ratio_stat({m: sums[m] for m in models}, sums["n"], boot, 100.0)
            f0res[f"{c} RPA {nm}"] = {**_summ(_contrast(S, rpa)), **{m: float(rpa[m][0]) for m in models},
                                      "spread_candidate": _spread(S, rpa)}
        if c == "ptdb_tug":
            fin = np.isfinite(r)
            sp = np.unique(s[fin])
            idx = np.searchsorted(sp, s[fin])
            boot = _boot_idx(len(sp), rng)
            vf = {}
            for m in models:
                pv, tv = (D[m]["prob"] >= 0.5)[fin], (r > 0)[fin]
                tp, fp, fn = (np.bincount(idx, weights=(a & b).astype(float), minlength=len(sp)) for a, b in
                              ((pv, tv), (pv, ~tv), (~pv, tv)))
                f1 = lambda TP, FP, FN: 100 * 2 * TP / (2 * TP + FP + FN)  # noqa: E731
                vf[m] = np.r_[f1(tp.sum(), fp.sum(), fn.sum()), f1(tp[boot].sum(1), fp[boot].sum(1), fn[boot].sum(1))]
            f0res["ptdb_tug voicing F1"] = {**_summ(_contrast(S, vf)), **{m: float(vf[m][0]) for m in models},
                                            "spread_candidate": _spread(S, vf)}
    res["f0"] = f0res

    # closed-phase |F1 bias| on the reference frames (median over speakers of each speaker's median model - closed phase)
    d = dict(np.load(S.cp_path, allow_pickle=True))
    tmap = T.load()
    ctier = np.array([T.tier_of(str(x) if ":" in str(x) else f"ptdb_tug:{x}", tmap) for x in d["speaker"]])
    cpres = {}
    for sex, lab in (("f", "women"), ("m", "men")):
        mk = (ctier == tier) & (d["sex"] == sex) & np.isfinite(d["cp"][:, 0]) & np.all([np.isfinite(d[m][:, 0]) for m in models], 0)
        sp = np.unique(d["speaker"][mk])
        med = {m: np.array([np.median(d[m][mk & (d["speaker"] == x), 0] - d["cp"][mk & (d["speaker"] == x), 0]) for x in sp])
               for m in models}
        boot = _boot_idx(len(sp), rng)
        ab = {m: np.abs(np.r_[np.median(med[m]), np.median(med[m][boot], 1)]) for m in models}
        sb = {m: float(np.median(med[m])) for m in models}
        cpres[f"closed-phase |F1 bias| {lab}"] = {**_summ(_contrast(S, ab)), **{m: float(ab[m][0]) for m in models},
                                                   "signed": sb, "n_speakers": int(len(sp)),
                                                   "spread_candidate": _spread(S, ab)}
    res["closed_phase"] = cpres

    # the rule (D-163)
    def beyond(x, lim):  # the fallback: a margin must also exceed the candidate's seed spread
        return max(lim, x.get("spread_candidate", 0.0)) if S.fallback else lim

    imp = [k for k in ("F1 MAE", "F2 MAE", "F3 MAE")
           if hil[k]["high"] < 0 and (not S.fallback or -hil[k]["point"] > hil[k]["spread_candidate"])]
    worse_formant = [k for k in ("F1 MAE", "F2 MAE", "F3 MAE", "F4 MAE") if hil[k]["low"] > 0]
    primary = len(imp) >= 2 and not worse_formant
    guards = []
    for k, v in hil.items():
        if " DR " in k and v["high"] < 0 and v["point"] < -beyond(v, TOL_DR):
            guards.append(k)
    for k, v in f0res.items():
        if v["high"] < 0 and v["point"] < -beyond(v, TOL_RPA):
            guards.append(k)
    for k, v in cpres.items():
        if v["low"] > 0 and v["point"] > beyond(v, TOL_CP):
            guards.append(k)
    res["primary"] = {"improved": imp, "worse": worse_formant, "pass": primary}
    res["guards_failed"] = guards
    res["pass"] = bool(primary and not guards)

    def row(k, v, unit):
        ms = "  ".join(f"{m} {v[m]:.2f}" for m in models)
        return f"  {k:34s} {v['point']:+7.2f} [{v['low']:+.2f}, {v['high']:+.2f}] {unit}   ({ms})"

    lines.append(f"Hillenbrand ({len(np.unique(spk))} speakers): MAE in Hz, DR in points")
    lines += [row(k, v, "Hz" if "MAE" in k else "pt") for k, v in hil.items()]
    lines += [f"  {k}: frames without a value left out for every model; given by "
              + ", ".join(f"{m} {100 * f:.1f} %" for m, f in v["found"].items())
              for k, v in hil.items() if min(v.get("found", {"": 1.0}).values()) < 1]
    lines += ["", "f0 and voicing (points)"] + [row(k, v, "pt") for k, v in f0res.items()]
    lines += ["", "PTDB-TUG closed phase (every third file), |median F1 bias| in Hz"]
    lines += [row(k, v, f"Hz, {v['n_speakers']} speakers") for k, v in cpres.items()]
    lines += ["", f"Primary: improved {imp or 'none'}; worse beyond noise {worse_formant or 'none'} -> {'PASS' if primary else 'FAIL'}",
              f"Guards failed: {guards or 'none'}", f"{tier}: {'PASSES' if res['pass'] else 'FAILS'}"]
    S.out.mkdir(parents=True, exist_ok=True)
    (S.out / f"gold_{tier}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (S.out / f"gold_{tier}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print("\n".join(lines))
    return res


# ------------------------------------------------------------------------------------------------------ suite, probes
def _suite(S: Spec) -> tuple[list[str], dict]:
    su = {m: json.loads((S.cache / f"suite_{m}.json").read_text(encoding="utf-8"))["cases"] for m in S.models}
    lines = [f"Hard-case suite (suite_v1): F1-F3 DR change, {S.cand_short} seed mean minus {S.base_short}'s (points); "
             f"a case fails below -{TOL_SUITE:g}"]
    res, fails = {}, []
    for case in su[S.A[0]]:
        cells = {}
        for k in (1, 2, 3):
            a = 100 * np.mean([su[m][case][f"F{k}_dr"] for m in S.A])
            b = 100 * np.mean([su[m][case][f"F{k}_dr"] for m in S.B])
            cells[f"F{k}"] = a - b
            if a - b < -TOL_SUITE:
                fails.append(f"{case} F{k}")
        res[case] = cells
        lines.append(f"  {case:14s} " + "  ".join(f"{k} {v:+5.1f}" for k, v in cells.items()))
    lines.append(f"  failing cells: {fails or 'none'}")
    return lines, {"cases": res, "failed": fails}


def probe_measures(probe: str, d: dict) -> dict[str, dict]:
    """measure -> {point, ideal, null (or None)} in one probe's json (voice-analyser's
    `scripts/analysis/probe_thresholds.py`, which set D-126's thresholds from these measures)."""
    out = {}
    for k, v in d.items():
        if probe == "channel":
            # change against clean: cents and |error| change, ideal 0; sigma's change is meant to grow, so not here
            if k.endswith("/change_cents") or k.endswith("/abs_error_change_hz"):
                out[k] = {"point": float(v[0]), "ideal": 0.0, "null": None}
        elif probe == "reversal":
            if isinstance(v, dict) and "leak" in v:  # cross-speaker excess near the join; ideal 0
                out[f"{k}/leak"] = {"point": float(v["leak"]), "ideal": 0.0, "null": None}
        elif isinstance(v, dict) and "point" in v and "ideal" in v:
            null = None
            if "null_low" in v and v["ideal"] == 0.0:
                null = max(abs(v["null_low"]), abs(v["null_high"]))
            out[k] = {"point": float(v["point"]), "ideal": float(v["ideal"]), "null": null}
    return out


def _unit(probe: str, key: str) -> str:
    if probe == "channel":
        return "cents" if key.endswith("change_cents") else "hz"
    if probe == "reversal":
        return "cents"
    return "log2" if "/change/" in key else "slope"


def _output(probe: str, key: str) -> str:
    parts = key.split("/")
    return parts[1] if probe == "channel" else parts[0] if probe == "reversal" else parts[-1]


def _probes(S: Spec) -> tuple[list[str], dict]:
    th = json.loads(THRESHOLDS.read_text(encoding="utf-8"))["probes"]
    tally = {g: {"worse": 0, "better": 0, "n": 0} for g in ("F1", "F2", "F3", "F4", "bandwidths", "f0")}
    missing = []
    for probe, ms in th.items():
        pdir = S.probes / probe
        J = {}
        for m in S.models:
            f = pdir / f"{m}.json"
            if not f.exists():
                missing.append(f"{probe}/{m}")
                continue
            J[m] = probe_measures(probe, json.loads(f.read_text(encoding="utf-8")))
        if len(J) < len(S.models):
            continue
        for key, t in ms.items():
            g = OUTPUT_GROUP.get(_output(probe, key))
            if g is None or not all(key in J[m] for m in J):
                continue
            ideal = t["ideal"]
            da = abs(np.mean([J[m][key]["point"] for m in S.A]) - ideal)
            db = abs(np.mean([J[m][key]["point"] for m in S.B]) - ideal)
            thr = max(t["threshold"], FLOOR[_unit(probe, key)])
            tally[g]["n"] += 1
            tally[g]["worse"] += int(da - db > thr)
            tally[g]["better"] += int(db - da > thr)
    for v in tally.values():  # D-163 amendment 2: one-sided sign test on the flagged measures
        k, n = v["worse"], v["worse"] + v["better"]
        v["p"] = float(sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n) if n else 1.0
    reg = [g for g, v in tally.items() if v["worse"] > v["better"] and v["p"] < 0.05]
    a, b = S.cand_short, S.base_short
    lines = [f"Probe tally (D-126 thresholds, amendment 1 floors): measures where {a}'s seed mean is further from the ideal "
             f"than {b}'s by more than the threshold (worse) or closer (better); a regression needs worse > better and a "
             "one-sided sign test p < 0.05 (amendment 2)"]
    lines += [f"  {g:10s} worse {v['worse']:3d}  better {v['better']:3d}  of {v['n']:3d}  sign test p {v['p']:.3f}" for g, v in tally.items()]
    lines.append(f"  regressions: {reg or 'none'}" + (f"   (missing scores: {missing})" if missing else ""))
    return lines, {"tally": tally, "regressions": reg, "missing": missing}


def cmd_reading(S: Spec) -> None:
    dev = json.loads((S.out / "gold_dev.json").read_text(encoding="utf-8"))
    semi_p = S.out / "gold_semi.json"
    semi = json.loads(semi_p.read_text(encoding="utf-8")) if semi_p.exists() else None
    sl, sres = _suite(S)
    pl, pres = _probes(S)
    hard = not sres["failed"] and not pres["regressions"]
    if not dev["pass"] or not hard:
        reading = "NOT ACCEPTED"
    elif semi is None:
        reading = "INCOMPLETE (semi-private not scored)"
    else:
        reading = "ACCEPTED" if semi["pass"] else "DOES NOT REPLICATE"
    lines = [f"{S.name}: {S.title}. {S.cand_short} = {' + '.join(S.A)}; {S.base_short} = {' + '.join(S.B)}" +
             (" (single-seed fallback)" if S.fallback else ""), "",
             f"dev: {'PASSES' if dev['pass'] else 'FAILS'} (gold_dev.txt); "
             f"semi-private: {'-' if semi is None else 'PASSES' if semi['pass'] else 'FAILS'} (gold_semi.txt)", ""]
    lines += sl + [""] + pl + ["", f"Reading (registered): {reading}"]
    (S.out / "reading.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (S.out / "reading.json").write_text(json.dumps({"reading": reading, "suite": sres, "probes": pres,
                                                    "dev_pass": dev["pass"],
                                                    "semi_pass": None if semi is None else semi["pass"]},
                                                   indent=1), encoding="utf-8")
    print("\n".join(lines))


# ----------------------------------------------------------------------------------------------------------- reported
def _hill(S: Spec, m: str, tier: str) -> dict:
    from .eval.report import FORMANT_CORPUS, _cache_path

    z = np.load(_cache_path(S.cache, m, FORMANT_CORPUS, (tier,)), allow_pickle=True)
    return {k: z[k] for k in ("ref", "est", "token_f0", "frame_kind")}


def _mae(h, sel, i):
    e = np.abs(h["est"][sel, i] - h["ref"][sel, i])
    e = e[np.isfinite(e)]
    return float(np.mean(e)) if len(e) else float("nan")


def cmd_reported(S: Spec) -> None:
    """Reported items, deciding nothing (D-163's `reported.txt`, without its dropped-formant section): the tagged
    checkpoint alone against each baseline seed; Hillenbrand formant MAE by f0 band and frame position; the suite's F4."""
    A, B = S.A, S.B
    from .eval.tiers import unlock

    tiers = [t for t in ("dev", "semi") if (S.out / f"gold_{t}.json").exists()]
    unlock(tiers, ("hillenbrand",))
    lines = [f"{S.name}, reported items (deciding nothing): {S.cand_short} = " + " + ".join(A) + f"; {S.base_short} = "
             + " + ".join(B), ""]
    res: dict = {}
    if S.tagged:
        lines.append(f"Tagged checkpoint ({S.tagged}) minus each {S.base_short} seed, Hillenbrand formant MAE (Hz), all frames scored")
        res["tagged"] = {}
        for tier in tiers:
            t = _hill(S, S.tagged, tier)
            for v in B:
                h = _hill(S, v, tier)
                d = [_mae(t, slice(None), i) - _mae(h, slice(None), i) for i in range(4)]
                res["tagged"][f"{tier}|{v}"] = d
                lines.append(f"  {tier:4s} vs {v:18s} " + "  ".join(f"F{i + 1} {x:+6.2f}" for i, x in enumerate(d)))
        lines.append("")
    lines.append(f"Hillenbrand formant MAE (Hz) by token f0 band and frame position, seed means ({S.cand_short} | {S.base_short})")
    res["by"] = {}
    for tier in tiers:
        hs = {m: _hill(S, m, tier) for m in A + B}
        kinds = sorted({str(k) for k in hs[A[0]]["frame_kind"]})
        cuts = [(f"f0 {a}-{b}", lambda h, a=a, b=b: (h["token_f0"] >= a) & (h["token_f0"] < b)) for a, b in BANDS]
        cuts += [(f"frame {k}", lambda h, k=k: h["frame_kind"].astype(str) == k) for k in kinds]
        for name, f in cuts:
            n = int(f(hs[A[0]]).sum())
            row = {}
            for i in range(4):
                a = float(np.mean([_mae(hs[m], f(hs[m]), i) for m in A]))
                b = float(np.mean([_mae(hs[m], f(hs[m]), i) for m in B]))
                row[f"F{i + 1}"] = [a, b]
            res["by"][f"{tier}|{name}"] = {"n": n, **row}
            lines.append(f"  {tier:4s} {name:16s} n {n:5d}  " + "  ".join(f"F{i + 1} {row[f'F{i + 1}'][0]:6.1f} | "
                                                                            f"{row[f'F{i + 1}'][1]:6.1f}" for i in range(4)))
    lines += ["", f"Hard-case suite (suite_v1), F4 DR change, {S.cand_short} seed mean minus {S.base_short}'s (points) "
                  f"and F4 MAE (Hz, {S.cand_short} | {S.base_short})"]
    su = {m: json.loads((S.cache / f"suite_{m}.json").read_text(encoding="utf-8"))["cases"] for m in A + B}
    res["suite_f4"] = {}
    for c in su[A[0]]:
        dr = 100 * (np.mean([su[m][c]["F4_dr"] for m in A]) - np.mean([su[m][c]["F4_dr"] for m in B]))
        a, b = np.mean([su[m][c]["F4_mae_hz"] for m in A]), np.mean([su[m][c]["F4_mae_hz"] for m in B])
        res["suite_f4"][c] = {"dr_change": float(dr), "mae": [float(a), float(b)]}
        lines.append(f"  {c:14s} DR {dr:+5.1f}  MAE {a:6.1f} | {b:6.1f}")
    S.out.mkdir(parents=True, exist_ok=True)
    (S.out / "reported.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (S.out / "reported.json").write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print("\n".join(lines))


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    S, cmd = Spec(argv[0]), argv[1]
    if cmd in ("gold", "report"):
        if len(argv) < 3 or argv[2] not in ("dev", "semi"):
            raise SystemExit(f"{cmd} needs a tier: dev or semi")
        (cmd_gold if cmd == "gold" else cmd_report)(S, argv[2])
    elif cmd == "suite":
        cmd_suite(S)
    elif cmd == "closed-phase":
        cmd_closed_phase(S)
    elif cmd == "reading":
        cmd_reading(S)
    elif cmd == "reported":
        cmd_reported(S)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    raise SystemExit(main(sys.argv[1:]))
