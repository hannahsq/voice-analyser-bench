"""The acceptance scorer's plumbing (voice_analyser_bench.accept) and the adapter's optional attributes (voice_analyser_bench.model).
D-164's phase 4 checks the scoring itself against D-163's reports."""

import json
import sys
import types

import numpy as np
import pytest

from voice_analyser_bench import accept
from voice_analyser_bench import model as M


def _spec(tmp_path, **kw):
    s = {"name": "D-x", "title": "test",
         "candidate": {"label": "cand", "short": "c", "models": {"a1": "ck/a1.pt", "a2": "ck/a2.pt"}},
         "baseline": {"label": "base", "short": "b", "models": {"b1": "ck/b1.pt", "b2": "ck/b2.pt"}},
         "cache": "cache", "out": "out", "probes": "probes", "seed": 7} | kw
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(s), encoding="utf-8")
    return accept.Spec(p)


def test_spec_resolves_paths_against_its_file(tmp_path):
    S = _spec(tmp_path)
    assert S.models == ("a1", "a2", "b1", "b2")
    assert S.cache == (tmp_path / "cache").resolve()
    assert S.ckpt["b2"] == str((tmp_path / "ck/b2.pt").resolve())
    assert S.cp_path == S.cache / "closed_phase.npz"
    assert not S.fallback and S.seed == 7


def test_probe_measures_kinds():
    d = {"F1/slope": {"point": 0.9, "ideal": 1.0}, "F2/inv": {"point": 0.1, "ideal": 0.0, "null_low": -0.2, "null_high": 0.3},
         "meta": "x"}
    m = accept.probe_measures("bandwidth", d)
    assert m["F1/slope"] == {"point": 0.9, "ideal": 1.0, "null": None}
    assert m["F2/inv"]["null"] == 0.3 and "meta" not in m
    ch = accept.probe_measures("channel", {"phone/F1/change_cents": [12.0, 0], "phone/F1/sigma_change": [1.0]})
    assert list(ch) == ["phone/F1/change_cents"]
    rv = accept.probe_measures("reversal", {"F1": {"leak": 3.5}, "n": 4})
    assert rv == {"F1/leak": {"point": 3.5, "ideal": 0.0, "null": None}}


def test_probe_tally_counts_against_thresholds(tmp_path, monkeypatch):
    S = _spec(tmp_path)
    th = {"probes": {"bandwidth": {"x/F1": {"ideal": 1.0, "threshold": 0.05}, "x/B2": {"ideal": 1.0, "threshold": 0.05},
                                   "x/VTL": {"ideal": 1.0, "threshold": 0.05}}}}
    tp = tmp_path / "th.json"
    tp.write_text(json.dumps(th), encoding="utf-8")
    monkeypatch.setattr(accept, "THRESHOLDS", tp)
    pts = {"a1": (0.80, 1.0), "a2": (0.80, 1.0), "b1": (0.98, 0.70), "b2": (0.98, 0.70)}  # F1 worse, B2 better
    (S.probes / "bandwidth").mkdir(parents=True)
    for m, (f1, b2) in pts.items():
        j = {"x/F1": {"point": f1, "ideal": 1.0}, "x/B2": {"point": b2, "ideal": 1.0}, "x/VTL": {"point": 0.0, "ideal": 1.0}}
        (S.probes / "bandwidth" / f"{m}.json").write_text(json.dumps(j), encoding="utf-8")
    lines, res = accept._probes(S)
    t = res["tally"]
    assert (t["F1"]["worse"], t["F1"]["better"], t["F1"]["n"]) == (1, 0, 1)
    assert (t["bandwidths"]["worse"], t["bandwidths"]["better"]) == (0, 1)
    assert t["F1"]["p"] == 0.5 and res["regressions"] == []  # one flagged measure cannot reach p < 0.05
    assert "c's seed mean" in lines[0] and "than b's" in lines[0]


def test_adapter_optional_attributes(monkeypatch):
    bare = types.ModuleType("_va_bare_adapter")
    bare.load = lambda ck, dev: ("model", ck)
    bare.analyse = lambda model, audio, device, **kw: kw
    monkeypatch.setitem(sys.modules, "_va_bare_adapter", bare)
    monkeypatch.setenv(M.ENV, "_va_bare_adapter")
    assert M.default_window() is None and M.version_tag() == ""
    assert M.load_with_info("x.pt", "cpu") == (("model", "x.pt"), {})
    assert "x.pt" in M.describe("x.pt", 5, "abc")
    from voice_analyser_bench.eval.model_eval import _split_window
    assert _split_window("r/ck.pt") == ("r/ck.pt", None)
    assert _split_window("r/ck.pt@w200") == ("r/ck.pt", 200)
    assert _split_window("r/ck.pt@w0") == ("r/ck.pt", None)

    full = types.ModuleType("_va_full_adapter")
    full.__dict__.update(load=bare.load, analyse=bare.analyse, DEFAULT_WINDOW=400,
                         load_with_info=lambda ck, dev: ("m", {"step": 9}), version_tag=lambda: "-fp32",
                         describe=lambda ck, step, v: f"d {step} {v}")
    monkeypatch.setitem(sys.modules, "_va_full_adapter", full)
    monkeypatch.setenv(M.ENV, "_va_full_adapter")
    assert M.default_window() == 400 and M.version_tag() == "-fp32"
    assert M.load_with_info("x", "cpu") == ("m", {"step": 9}) and M.describe("x", 9, "v") == "d 9 v"
    assert _split_window("r/ck.pt") == ("r/ck.pt", 400)


def test_missing_adapter_is_an_error(monkeypatch):
    monkeypatch.delenv(M.ENV, raising=False)
    with pytest.raises(RuntimeError):
        M.adapter()


def test_thresholds_ship_with_the_package():
    th = json.loads(accept.THRESHOLDS.read_text(encoding="utf-8"))
    assert set(th["probes"]) >= {"channel", "reversal", "bandwidth", "valley"}


def test_a_missing_formant_is_not_a_perfect_one():
    """A frame one model gives no value for used to count as an error of 0 for it, which rewarded dropping hard frames."""
    spk = np.repeat(["a", "b"], 4)
    full = np.array([10.0, 20, 30, 40, 10, 20, 30, 40])
    drops = full.copy()
    drops[[3, 7]] = np.nan  # leaves out its worst frames
    stat, found = accept._mean_error(spk, {"full": full, "drops": drops}, np.ones(8, bool), np.random.default_rng(0))
    assert stat["full"][0] == stat["drops"][0] == 20  # the same six frames for both
    assert found == {"full": 1.0, "drops": 0.75}
    with pytest.raises(ValueError, match="no frame"):
        accept._mean_error(spk, {"full": full, "none": np.full(8, np.nan)}, np.ones(8, bool), np.random.default_rng(0))


def test_mean_error_is_unchanged_when_nothing_is_missing():
    rng = np.random.default_rng(3)
    spk, e = np.repeat(np.arange(5).astype(str), 10), {m: rng.random(50) for m in "xy"}
    mask = rng.random(50) < 0.8
    stat, found = accept._mean_error(spk, e, mask, np.random.default_rng(7))
    sp, sums = accept._per_speaker(spk, {**e, "n": np.ones(50)}, mask)
    old = accept._ratio_stat({m: sums[m] for m in e}, sums["n"], accept._boot_idx(len(sp), np.random.default_rng(7)))
    assert all(np.array_equal(stat[m], old[m]) for m in e) and set(found.values()) == {1.0}
