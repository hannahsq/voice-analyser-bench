"""voice-analyser D-213: the modules moved in from voice-analyser's scripts. Unit tests on made-up data; with the
voice-analyser checkout's data present (VA_ROOT, or the current directory), checks that they reproduce what the
scripts reported."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from voice_analyser_bench.eval import cp_frames as C
from voice_analyser_bench.eval import cp_reference as CR
from voice_analyser_bench.eval import paired
from voice_analyser_bench.eval.datasets import birkholz2019 as BZ
from voice_analyser_bench.eval.datasets import openglot as OG
from voice_analyser_bench.eval.probes import length_f0 as LF
from voice_analyser_bench.eval.probes import noise_gaps as NG
from voice_analyser_bench.eval.probes import tract_paths as P
from voice_analyser_bench.eval.probes import vowelplane as VP

VA = Path(os.environ.get("VA_ROOT", "."))


# ----------------------------------------------------------------------------- unit

def test_every_keeps_every_nth_per_key():
    keys = ["a", "a", "b", "a", "b", "b", "a"]
    assert C._every(keys, 2).tolist() == [True, False, True, True, False, True, False]


def test_ptdb_frames_picks_loudest_frames_of_long_runs():
    f0 = np.r_[np.zeros(5), np.full(20, 120.0), np.zeros(5), np.full(5, 120.0)]  # a 200 ms run and a 50 ms one
    t = np.arange(len(f0)) * 0.01 + 0.02
    k = 15
    ts = np.arange(int((t[-1] + 0.05) * 16000)) / 16000
    x16 = np.clip(1 - np.abs(ts - t[k]) / 0.06, 0, None).astype(np.float32)  # loudest at frame k
    out = C.ptdb_frames(f0, x16)
    assert np.allclose(out, t[[k - 2, k, k + 2]])


PAIRED = """\
  [x/hillenbrand] 400/1668
tiers: dev

Hillenbrand, a vs b (paired speaker bootstrap, 95 %)
  F1 MAE women   :    44.4    41.6  diff   -2.8 [-3.5, -2.1]  better
  F2 DR  all     :    98.2    98.3  diff   +0.1 [-0.1, +0.3]  within noise

PTDB-TUG f0 RPA, a vs b
  modal < 85 Hz :  86.9  86.9  diff  +0.0 [-0.0, +0.4]  within noise  (n 11014)
"""


def test_read_paired(tmp_path):
    p = tmp_path / "a_vs_b.txt"
    p.write_text(PAIRED, encoding="utf-8")
    r = paired.read_paired(p)
    assert r["Hillenbrand"]["F1 MAE women"] == {"a": 44.4, "b": 41.6, "diff": -2.8, "lo": -3.5, "hi": -2.1,
                                                "verdict": "better", "n": None}
    assert r["PTDB-TUG f0 RPA"]["modal < 85 Hz"]["n"] == 11014
    with pytest.raises(ValueError):
        (tmp_path / "empty.txt").write_text("nothing\n")
        paired.read_paired(tmp_path / "empty.txt")


def test_raster_and_timing():
    r0, r1 = P.raster(0), P.raster(1)
    assert r0.shape == (P.N_PATH, 2) and np.allclose(r0[:, ::-1], r1)
    assert r0.min() >= 0 and r0.max() <= 1
    F = np.column_stack([np.geomspace(300, 600, 11), np.full(11, 1500.0)])
    t = P.timing(F, 25.0)
    assert t[0] == 0 and np.allclose(t[-1], 1200 * np.log2(2) / 25 * 0.01)


def test_vowelplane_measures_on_a_perfect_tracker():
    T = np.column_stack([np.geomspace(300, 800, 400), np.geomspace(2200, 900, 400), np.full(400, 2800.0),
                         np.full(400, 3500.0)])
    m = VP.measures(T, T.copy(), np.full((400, 4), 30.0), np.ones(400))
    assert m["F1_slope"] == pytest.approx(1) and m["F2_slope"] == pytest.approx(1)
    assert m["F1_median_abs_error_cents"] == 0 and m["fold_F2_to_F3"] == 0 and m["fold_F1_to_F2"] == 0
    assert m["hole_share"] == 0 and m["sonorant_share"] == 1


def test_length_f0_slope_within_cells():
    x = np.tile(np.log2([100.0, 200.0, 400.0]), 4)
    cell = np.repeat(np.arange(4), 3)
    y = 5.0 * cell + 0.3 * x  # cell offsets must not leak into the slope
    assert LF._slope(x, y, cell) == pytest.approx(0.3)
    assert LF.file_tag("I") == "I^" and LF.file_tag("i") == "i"


def test_cp_reference_tables_both_layouts(tmp_path):
    rows = [("women", 220.0, 0.57, 0.0, v, "D", 12, 1.0, float(k), 2.0 * k, -1.0) for k, v in enumerate("aeiou")]
    new = tmp_path / "new.tsv"
    new.write_text("\t".join(CR.COLUMNS) + "\n" + "".join("\t".join(map(str, r)) + "\n" for r in rows))
    old = tmp_path / "old.tsv"
    cols = [c for c in CR.COLUMNS if c != "order"]
    old.write_text("\t".join(cols) + "\n" + "".join("\t".join(map(str, r[:6] + r[7:])) + "\n" for r in rows))
    rn, hn = CR.read_tsv(new)
    ro, ho = CR.read_tsv(old)
    assert hn and not ho and rn == ro
    assert CR.summarise(rn)[-1].startswith("D order 12 women f0   220")
    assert CR.summarise(ro, with_order=False)[-1].startswith("D women f0   220")


def test_openglot_scan(tmp_path):
    for p in ("RepositoryII_male/Male_AE_110Hz_large.wav", "RepositoryII_female/Female_I_220Hz_small.wav",
              "RepositoryIII/Male_A/Male_A_120Hz.wav", "RepositoryIII/Male_A/notes.wav"):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / p).write_bytes(b"")
    files = OG.scan(tmp_path)
    assert [(f.repository, f.sex, f.vowel, f.f0) for f in files] == [
        ("II", "Female", "i", 220), ("II", "Male", "ae", 110), ("III", "Male", "a", 120)]
    assert files[0].adduction_cm == 0.05 and files[1].resonances == (693, 1521, 2435, 3252)
    assert files[2].replica == "Male_A" and files[2].resonances is None


def test_birkholz_paths():
    rows = BZ.scan("root")
    assert len(rows) == 20 and len(BZ.AREA_MM2) == 5 and BZ.AREA_MM2[0] == pytest.approx(11.27)
    assert BZ.lf_path("root", "y").name == "LF-vowel-ue.wav"
    assert BZ.sequence_path("root", "simulations", "cylinder").name == "cylinder-sequence.wav"


def test_profile_without_results_says_so(tmp_path):
    from voice_analyser_bench.profile import USES, profile

    lines, js = profile("nobody", probes=tmp_path)
    assert set(js["uses"]) == set(USES)
    assert sum("not scored" in ln for ln in lines) >= sum(len(v) for v in USES.values())


# ----------------------------------------------------------------------------- against voice-analyser's records

def _need(*paths):
    for p in paths:
        if not (VA / p).exists():
            pytest.skip(f"{VA / p} not here (set VA_ROOT to a voice-analyser checkout)")


def test_cp_tables_match_the_scripts():
    """cp_dev.py's numbers (D-213's check printed them in full; spot values here)."""
    _need("cache/m3w/ptdb_egg_sub.npz", "cache/m3w/arctic_egg_sub.npz")
    lines = C.table_dev(VA / "cache/m3w", ["d040_5b_s1_b20k"], [], ("dev",))
    assert "PTDB-TUG dev f: 3867 frames, 6 speakers; F1 - closed phase, median signed (|err|)" in lines
    assert "  d040_5b_s1_b20k        +4.3 ( 28.5)" in lines


@pytest.mark.slow
def test_vowelplane_measures_match_committed_json():
    _need("data/probes/vowelplane_v1/meta.json", "reports/probes/vowelplane/d040_5b_s1_b20k_raw.npz")
    old = json.loads((VA / "reports/probes/vowelplane/d040_5b_s1_b20k.json").read_text())
    new = VP.model_measures("d040_5b_s1_b20k", cache=VA / "data/probes/vowelplane_v1", raw=VA / "reports/probes/vowelplane")
    for k, v in new.items():
        o = old[k]["each"][0] if isinstance(old[k], dict) else old[k][0]
        assert v == pytest.approx(o, abs=0, rel=0), k


@pytest.mark.slow
def test_noise_gaps_reproduce_d133():
    _need("data/probes/noise_gaps_v1/meta.json", "reports/probes/noise_gaps/d040_5b_s1_b20k.npz",
          "reports/analysis/d133/d133.txt")
    res = NG.model_measures("d040_5b_s1_b20k", cache=VA / "data/probes/noise_gaps_v1", raw=VA / "reports/probes/noise_gaps")
    txt = (VA / "reports/analysis/d133/d133.txt").read_text(encoding="utf-8")
    m = res["white -40 dB"]
    share = ", ".join(f"{k} s {v:4.0%}" for k, v in m["sonorant_share_by_distance_s"].items())
    assert f"    {'d040_5b_s1_b20k':22s} {share}" in txt


def test_reference_grid_summary_reproduces_d043():
    _need("reports/analysis/d043/cp_ref_grid.tsv")
    for name in ("cp_ref_grid", "cp_ref_grid_high"):
        rows, has_order = CR.read_tsv(VA / f"reports/analysis/d043/{name}.tsv")
        want = (VA / f"reports/analysis/d043/{name}.txt").read_text(encoding="utf-8")
        assert "\n".join(CR.summarise(rows, with_order=has_order)) + "\n" == want
