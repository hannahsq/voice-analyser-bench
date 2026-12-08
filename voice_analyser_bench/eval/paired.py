"""Paired comparison of two models on the gold sets (voice-analyser D-014's M2 criteria; D-213 moved it here from
voice-analyser's `scripts/analysis/m2_paired_sub.py`, whose reports it reproduces line for line).

    python -m voice_analyser_bench.eval.paired CACHE A=CKPT B=CKPT [--manifests DIR] [--labels-cache DIR] [--tiers dev]
    python -m voice_analyser_bench.eval.paired signed CACHE NAME [NAME ...]     (signed Hillenbrand error per group)

Hillenbrand formants (MAE and detection rate, by group and formant) and PTDB-TUG f0 raw pitch accuracy (all frames,
modal, modal below 85 Hz), B minus A, with 95 % intervals from a paired speaker cluster bootstrap (1000 resamples,
seed 0; a speaker drawn twice counts twice). Speakers outside the tiers leave every table; the default is dev, and
semi-private is a use to log. "<ckpt>@w200" sets another analysis window, "<ckpt>@w0" the whole file.

voice-analyser's chains ran it on the subset manifests (`--manifests runs/manifests_sub`: every third PTDB-TUG file
per speaker) with the frame labels in `runs/baselines_sub`.

`read_paired` parses a report back into numbers.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import numpy as np

TOL_REL, TOL_ABS = 0.2, 200.0  # detection: |error| <= 20 % of the reference and <= 200 Hz
RPA_CENTS = 50.0
N_BOOT = 1000
GROUPS = (("women", ("women",)), ("children", ("boys", "girls")), ("men", ("men",)), ("all", None))


def compare(cache: str | Path, models: dict[str, str], *, manifests: str | None = None,
            labels_cache: str | Path = "runs/baselines_sub", tiers: tuple[str, ...] = ("dev",),
            log=lambda m: print(m, flush=True)) -> list[str]:
    """Report lines for models {A: ckpt, B: ckpt} (B minus A). Predictions are cached in `cache`, keyed by checkpoint
    hash, window and manifest, so a model scored once is never scored again."""
    from ..config import load_config
    from . import tiers as T
    from .metrics import cents_error
    from .model_eval import teacher_baselines
    from .report import run_f0_baseline, run_formant_baseline, run_frame_labels

    if len(models) != 2:
        raise ValueError("two models: A=ckpt B=ckpt")
    cache = Path(cache)
    cfg = load_config(None, [f"data.manifests={manifests}"] if manifests else [])
    fm, f0 = {}, {}
    for name, ck in models.items():
        fb, f0b = teacher_baselines(ck, name)
        fm[name] = run_formant_baseline(fb, cfg, cache, False, log)
        f0[name] = run_f0_baseline(f0b, "ptdb_tug", cfg, cache, False, log)
    labels = run_frame_labels("ptdb_tug", cfg, Path(labels_cache), False, log)
    a, b = list(models)
    rng = np.random.default_rng(0)
    allowed = set(tiers)
    tmap = T.load()

    def in_tier(sp):
        return np.array([T.tier_of(str(x), tmap) in allowed for x in sp])

    out = [f"tiers: {','.join(sorted(allowed))}"]
    ref, grp, spk = fm[a]["ref"], fm[a]["group"], fm[a]["speaker"]
    if not np.array_equal(ref, fm[b]["ref"], equal_nan=True):
        raise ValueError("the two models' Hillenbrand references differ (different manifests?)")
    ref = np.where(in_tier(spk)[:, None], ref, np.nan)

    def table(mask, k, what):
        m = mask & np.isfinite(ref[:, k])
        sp = np.unique(spk[m])
        idx = {s: np.flatnonzero(m & (spk == s)) for s in sp}

        def stat(est, sel):
            e = np.abs(est[sel, k] - ref[sel, k])
            r = ref[sel, k]
            return np.mean(e) if what == "mae" else 100 * np.mean((e <= TOL_REL * r) & (e <= TOL_ABS))

        base = {n: stat(fm[n]["est"], np.flatnonzero(m)) for n in (a, b)}
        d = []
        for _ in range(N_BOOT):
            sel = np.concatenate([idx[s] for s in rng.choice(sp, len(sp))])
            d.append(stat(fm[b]["est"], sel) - stat(fm[a]["est"], sel))
        lo, hi = np.percentile(d, [2.5, 97.5])
        flag = ("better" if (hi < 0 if what == "mae" else lo > 0)
                else "WORSE" if (lo > 0 if what == "mae" else hi < 0) else "within noise")
        return f"{base[a]:7.1f} {base[b]:7.1f}  diff {base[b] - base[a]:+6.1f} [{lo:+.1f}, {hi:+.1f}]  {flag}"

    out += ["", f"Hillenbrand, {a} vs {b} (paired speaker bootstrap, 95 %)"]
    everyone = np.ones(len(grp), bool)
    for gname, members in GROUPS:
        mask = everyone if members is None else np.isin(grp, members)
        out.append(f"  F1 MAE {gname:8s}: {table(mask, 0, 'mae')}")
    for k in (1, 2, 3):
        out.append(f"  F{k + 1} MAE all     : {table(everyone, k, 'mae')}")
        out.append(f"  F{k + 1} DR  all     : {table(everyone, k, 'dr')}")

    r, s2 = f0[a]["ref"], f0[a]["speaker"]
    rv = np.isfinite(r) & (r > 0) & in_tier(s2)

    def rpa_hits(n):
        e = f0[n]["est"]
        ok = np.isfinite(e) & (e > 0) & rv
        h = np.zeros(len(r), bool)
        h[ok] = np.abs(cents_error(e[ok], r[ok])) <= RPA_CENTS
        return h

    ha, hb = rpa_hits(a), rpa_hits(b)
    out += ["", f"PTDB-TUG f0 RPA, {a} vs {b}"]
    for nm, mask in [("all frames", rv), ("modal", rv & (labels == "modal")),
                     ("modal < 85 Hz", rv & (labels == "modal") & (r < 85))]:
        sp = np.unique(s2[mask])
        idx = {s: np.flatnonzero(mask & (s2 == s)) for s in sp}
        d = []
        for _ in range(N_BOOT):
            sel = np.concatenate([idx[s] for s in rng.choice(sp, len(sp))])
            d.append(100 * (hb[sel].mean() - ha[sel].mean()))
        lo, hi = np.percentile(d, [2.5, 97.5])
        A, B = 100 * ha[mask].mean(), 100 * hb[mask].mean()
        out.append(f"  {nm:14s}: {A:5.1f} {B:5.1f}  diff {B - A:+5.1f} [{lo:+.1f}, {hi:+.1f}]  "
                   f"{'WORSE' if hi < 0 else 'better' if lo > 0 else 'within noise'}  (n {mask.sum()})")
    return out


def signed(cache: str | Path, names: list[str]) -> list[str]:
    """Signed Hillenbrand error per group from the prediction caches (voice-analyser's `hill_signed.py`): median of
    model minus reference over tokens, F1-F3, in Hz and cents. Hillenbrand's references are whole-vowel LPC
    measurements, not closed-phase ones. The caches hold whatever tiers they were scored on."""
    cache = Path(cache)
    out = ["Hillenbrand, model minus reference, median over tokens: F1 / F2 / F3 (Hz) | (cents)"]
    for name in names:
        f = cache / f"{name}__hillenbrand.npz"
        if not f.exists():
            out.append(f"  {name}: no cache")
            continue
        d = np.load(f, allow_pickle=True)
        for grp in np.unique(d["group"]):
            m = d["group"] == grp
            hz, ce = [], []
            for j in range(3):
                ok = m & np.isfinite(d["ref"][:, j]) & np.isfinite(d["est"][:, j]) & (d["ref"][:, j] > 0)
                hz.append(np.median(d["est"][ok, j] - d["ref"][ok, j]))
                ce.append(np.median(1200 * np.log2(d["est"][ok, j] / d["ref"][ok, j])))
            out.append(f"  {name:24s} {grp:6s} " + " / ".join(f"{x:+6.1f}" for x in hz) + "  | "
                       + " / ".join(f"{x:+5.1f}" for x in ce))
    return out


# ----------------------------------------------------------------------------- reading reports

_NUM = r"[+-]?[\d.]+|nan"
_ROW = re.compile(rf"^\s+(?P<label>\S.*?)\s*:\s+(?P<a>{_NUM})\s+(?P<b>{_NUM})\s+diff\s+(?P<diff>{_NUM})"
                  rf"\s+\[(?P<lo>{_NUM}),\s*(?P<hi>{_NUM})\]\s*(?P<verdict>[^(]*?)\s*(?:\(n (?P<n>\d+)\))?\s*$")


def read_paired(path) -> dict[str, dict[str, dict]]:
    """A paired report -> {section: {row label: {a, b, diff, lo, hi, verdict, n}}}. A section is a non-indented line
    ("Hillenbrand, X vs Y (...)" -> "Hillenbrand"); rows are its indented lines with a diff and an interval. Progress
    lines and anything else are skipped. Raises if no row is found."""
    out: dict[str, dict[str, dict]] = {}
    section = None
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line and not line[0].isspace():
            section = line.split(",")[0].strip()
            continue
        m = _ROW.match(line)
        if m and section is not None:
            d = m.groupdict()
            out.setdefault(section, {})[d["label"]] = {
                **{k: float(d[k]) for k in ("a", "b", "diff", "lo", "hi")},
                "verdict": d["verdict"].strip(), "n": int(d["n"]) if d["n"] else None}
    if not out:
        raise ValueError(f"{path}: no paired rows found")
    return out


def main(argv: list[str]) -> int:
    import argparse

    sys.stdout.reconfigure(encoding="utf-8")
    if argv and argv[0] == "signed":
        if len(argv) < 3:
            print(__doc__)
            return 2
        print("\n".join(signed(argv[1], argv[2:])))
        return 0
    p = argparse.ArgumentParser(prog="python -m voice_analyser_bench.eval.paired", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cache")
    p.add_argument("models", nargs=2, metavar="NAME=CKPT")
    p.add_argument("--manifests", help="manifest directory (default: the config's)")
    p.add_argument("--labels-cache", default="runs/baselines_sub", help="where PTDB-TUG's frame labels are cached")
    p.add_argument("--tiers", default=os.environ.get("VA_TIERS", "dev"), help="comma list (default dev, or $VA_TIERS)")
    a = p.parse_args(argv)
    models = dict(m.split("=", 1) for m in a.models)
    lines = compare(a.cache, models, manifests=a.manifests, labels_cache=a.labels_cache,
                    tiers=tuple(a.tiers.split(",")))
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
