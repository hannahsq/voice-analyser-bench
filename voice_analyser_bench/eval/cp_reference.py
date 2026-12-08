"""How biased is the closed-phase reference itself? (voice-analyser D-043; moved here by D-213 from
`scripts/analysis/cp_ref_grid.py`, code unchanged.) The reference method (`closed_phase.analyse`, 10 kHz, order 12,
as `cp_frames` uses it) on audio with known resonances, over the conditions of real voices.

    python -m voice_analyser_bench.eval.cp_reference OUT_DIR [--smoke | --high] [--workers 12]
    python -m voice_analyser_bench.eval.cp_reference summarise GRID.tsv OUT.txt

Grid: two tract sizes (men 17.5 cm, women 15 cm) x f0 (100-330 Hz) x open quotient (0.45 / 0.57 / 0.70: PTDB-TUG dev
women's EGG open quotient, 10th / 50th / 90th percentile) x closed-phase gap (0, 5, 10 % of the peak area), Story's
10 vowels each, 1 s static. Render: the interactive tube renderer with the load's feedback ("D"), Rosenberg area
pulse; at gap 0 also without feedback ("C"), which separates the feedback's effect. EGG = the negated glottal area,
so the instants are ideal and only the method is tested.

Per render: median over 0.3-0.7 s of the closed-phase F1-F3 minus the closed-glottis poles (Hz), and the share of
frames the method returns. Output: one row per render (tsv) and a summary by condition (median over vowels, vowel
bootstrap 95 % interval). --high: women's size, f0 330-800 Hz, cycle detection up to 1,000 Hz, orders 12 and 8.
"""

from __future__ import annotations

import itertools
import sys
import time
from pathlib import Path

import numpy as np

FS, FS_CP, ORDER, DUR = 16000, 10000, 12, 1.0
SIZES = {"men": (17.5, 1.0, 1.0), "women": (15.0, (15 / 17.46) ** 2, (15 / 17.46) ** 0.3)}  # L, area scale, pharynx
F0S = (100.0, 140.0, 180.0, 220.0, 270.0, 330.0)
OQS = (0.45, 0.57, 0.70)
GAPS = (0.0, 0.05, 0.10)  # closed-phase area as a fraction of the peak
TIMES = np.arange(0.3, 0.71, 0.01)
HIGH_F0S = (330.0, 400.0, 500.0, 600.0, 700.0, 800.0)
HIGH_F0_RANGE = (50.0, 1000.0)
COLUMNS = "size f0 oq gap vowel render order coverage dF1 dF2 dF3".split()


def render_one(size, f0, oq, gap, vowel, render):
    """One static render at FS: (pressure scaled to peak 0.5, glottal area in cm^2, closed-glottis poles F, B)."""
    from voice_analyser_synth.synth import interactive as it
    from voice_analyser_synth.synth import tract, tube
    from voice_analyser_synth.synth.coupling import Glottis

    L, asc, phar = SIZES[size]
    s = L / 17.5
    g = Glottis(0.12 * s * s, -0.1, 1.4 * s, 0.3 * s, 8000.0, 1 / s)  # as voice-analyser D-026's render check
    n = int(DUR * FS)
    sh = tube.build_shape(*tube.STORY_VOWELS[vowel], L, pharynx_ratio=phar, area_scale=asc)
    F, B = tube.poles(sh, tract.F_MAX_HZ)
    area = g.peak_area_cm2 * it.area_pulse(np.arange(n) * f0 / FS, oq, 1.3, gap)
    nb = n // 16 + 1
    y = it.render(area, [it.tract_responses(sh, FS, sub_scale=1 / s)], np.zeros(nb, int), np.zeros(nb), g,
                  coupled=render == "D")["pressure"]
    return 0.5 * y / np.abs(y).max(), area, F, B


def one(job):
    """(size, f0, oq, gap, vowel, render, order) -> the job, coverage, dF1, dF2, dF3."""
    from scipy.signal import resample_poly

    from . import closed_phase as cp

    size, f0, oq, gap, vowel, render, order = job
    y, area, F, _ = render_one(size, f0, oq, gap, vowel, render)
    kw = {} if f0 <= 500 and order == ORDER else {"f0_range": HIGH_F0_RANGE}
    r = cp.analyse(resample_poly(y, FS_CP, FS), resample_poly(-area, FS_CP, FS), FS_CP, TIMES, order=order, **kw)
    ok = np.isfinite(r["cp"][:, 0])
    err = np.nanmedian(r["cp"][:, :3], 0) - F[:3] if ok.any() else np.full(3, np.nan)
    return (*job, float(ok.mean()), *map(float, err))


def jobs(mode: str = "grid") -> list[tuple]:
    from voice_analyser_synth.synth import tube

    vowels = list(tube.STORY_VOWELS)
    if mode == "smoke":
        return [("women", 220.0, 0.57, 0.05, vowels[0], "D", ORDER), ("women", 330.0, 0.70, 0.10, vowels[1], "D", ORDER)]
    if mode == "high":
        return [("women", f0, oq, gp, v, "D", o) for o, f0, oq, gp, v in itertools.product((ORDER, 8), HIGH_F0S, OQS, GAPS, vowels)]
    out = [(sz, f0, oq, gp, v, "D", ORDER) for sz, f0, oq, gp, v in itertools.product(SIZES, F0S, OQS, GAPS, vowels)]
    return out + [(sz, f0, oq, 0.0, v, "C", ORDER) for sz, f0, oq, v in itertools.product(SIZES, F0S, OQS, vowels)]


def summarise(rows, with_order: bool = True) -> list[str]:
    """with_order=False: D-043's first layout (before its addendum added the order), "D men f0 ..." lines."""
    rng = np.random.default_rng(0)
    lines = ["D-043: closed-phase reference minus closed-glottis poles (Hz), median over 10 vowels [vowel bootstrap 95 %];",
             "coverage = share of frames returned (mean over vowels)", ""]
    keys = sorted({r[:4] + r[5:7] for r in rows}, key=lambda k: (k[5], k[4], k[0], k[3], k[2], k[1]))
    for size, f0, oq, gap, render, order in keys:
        sel = [r for r in rows if r[:4] == (size, f0, oq, gap) and r[5:7] == (render, order)]
        e = np.array([r[8:11] for r in sel], float)
        cov = np.mean([r[7] for r in sel])
        cells = []
        for k in range(3):
            x = e[np.isfinite(e[:, k]), k]
            if len(x) < 3:
                cells.append("   n/a")
                continue
            bs = np.median(x[rng.integers(0, len(x), (2000, len(x)))], 1)
            cells.append(f"{np.median(x):+6.1f} [{np.percentile(bs, 2.5):+5.1f}, {np.percentile(bs, 97.5):+5.1f}]")
        head = f"{render} order {order:2d} " if with_order else f"{render} "
        lines.append(f"{head}{size:5s} f0 {f0:5.0f} OQ {oq:.2f} gap {gap:.2f}  cov {cov:.2f}  "
                     f"F1 {cells[0]}  F2 {cells[1]}  F3 {cells[2]}")
    return lines


def read_tsv(path) -> tuple[list[tuple], bool]:
    """Rows of a grid tsv, typed as `one` returns them, and whether the table had an order column (D-043's first
    grid didn't: its rows get order 12, the order it used)."""
    lines = Path(path).read_text().splitlines()
    has_order = "order" in lines[0].split("\t")
    rows = []
    for line in lines[1:]:
        v = line.split("\t")
        if not has_order:
            v = v[:6] + [str(ORDER)] + v[6:]
        rows.append((v[0], float(v[1]), float(v[2]), float(v[3]), v[4], v[5], int(v[6]), *map(float, v[7:11])))
    return rows, has_order


def main(argv: list[str]) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    if argv[:1] == ["summarise"] and len(argv) == 3:
        rows, has_order = read_tsv(argv[1])
        lines = summarise(rows, with_order=has_order)
        Path(argv[2]).write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines))
        return 0
    if not argv:
        print(__doc__)
        return 2
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    mode = "smoke" if "--smoke" in argv else "high" if "--high" in argv else "grid"
    n_workers = int(argv[argv.index("--workers") + 1]) if "--workers" in argv else 12
    js = jobs(mode)
    t0 = time.time()
    if n_workers > 1:
        from multiprocessing import Pool

        with Pool(n_workers) as pool:
            rows = pool.map(one, js, chunksize=4)
    else:
        rows = [one(j) for j in js]
    print(f"{len(rows)} renders in {time.time() - t0:.0f} s", flush=True)
    name = {"smoke": "cp_ref_grid_smoke", "high": "cp_ref_grid_high"}.get(mode, "cp_ref_grid")
    (out / f"{name}.tsv").write_text("\t".join(COLUMNS) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    if mode == "smoke":
        for r in rows:
            print(r)
        return 0
    lines = summarise(rows)
    (out / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
