"""Evaluation tiers (decisions D-024): fixed, speaker-disjoint, balanced, and enforced by the filter."""

import json

import pytest

from voice_analyser_bench.data.manifest import ManifestRow
from voice_analyser_bench.eval import tiers


def _rows(ids, split="gold"):
    return [ManifestRow(f"{i}.wav", i.split(":")[0], i, split, 16000, 1.0, "x") for i in ids]


def test_assignment_is_deterministic_and_balanced_within_groups():
    ids = [f"hillenbrand:{g}{n:02d}" for g in "bgmw" for n in range(1, 21)] + [f"ptdb_tug:{s}{n:02d}" for s in "FM" for n in range(1, 11)]
    a, b = tiers.assign(ids), tiers.assign(list(reversed(ids)))
    assert a == b
    for prefix in ("hillenbrand:b", "hillenbrand:w", "ptdb_tug:F", "ptdb_tug:M"):
        group = [t for s, t in a.items() if s.startswith(prefix)]
        assert group.count("dev") == round(0.6 * len(group)) and set(group) == {"dev", "semi"}


def test_dev_only_and_lockbox_corpora():
    a = tiers.assign(["cmu_arctic:bdl", "cmu_arctic:slt", "mocha_timit:fsew0"])
    assert a == {"cmu_arctic:bdl": "dev", "cmu_arctic:slt": "dev", "mocha_timit:fsew0": "lockbox"}


def test_lockbox_speakers_override_their_corpus():
    a = tiers.assign(["usc75:sub002", "usc75:sub001"])
    assert a["usc75:sub002"] == "lockbox" and a["usc75:sub001"] in ("dev", "semi")
    assert tiers.tier_of("usc75:sub075", {"usc75:sub075": "dev"}) == "lockbox"


def test_filter_keeps_training_rows_and_drops_other_tiers(opened):
    opened("semi", "hillenbrand")
    t = {"hillenbrand:w01": "dev", "hillenbrand:w02": "semi"}
    rows = _rows(["hillenbrand:w01", "hillenbrand:w02"]) + _rows(["vocalset:female1"], split="train")
    kept = {r.speaker_id for r in tiers.filter_rows(rows, ("dev",), t)}
    assert kept == {"hillenbrand:w01", "vocalset:female1"}
    assert {r.speaker_id for r in tiers.filter_rows(rows, ("semi",), t)} == {"hillenbrand:w02", "vocalset:female1"}


def test_committed_file_covers_every_gold_speaker():
    t = tiers.load()
    assert set(t.values()) <= set(tiers.TIERS) | set(tiers.OFF_TIERS)
    hb = [s for s in t if s.startswith("hillenbrand:")]
    assert len(hb) == 139 and sum(t[s] == "dev" for s in hb) == 83
    assert sorted(t[s] for s in t if s.startswith("ptdb_tug:")).count("dev") == 12


def test_suite_report_reads_only_the_named_tiers(tmp_path, opened):
    """`va baselines` / `va eval teacher` score dev speakers unless told otherwise; the analysis scripts' path (tiers
    None) now means dev too; it used to return semi-private speakers with no lock."""
    from pathlib import Path

    from voice_analyser_bench.data.manifest import write_manifest
    from voice_analyser_bench.eval import report

    opened("semi", "hillenbrand")
    t = tiers.load()
    dev = next(s for s in sorted(t) if s.startswith("hillenbrand:") and t[s] == "dev")
    semi = next(s for s in sorted(t) if s.startswith("hillenbrand:") and t[s] == "semi")
    m = write_manifest(_rows([dev, semi]), tmp_path / "hillenbrand.csv")
    assert report._ask("hillenbrand", None) == ("dev",)
    assert {r.speaker_id for r in report._rows(m, ("dev",))} == {dev}
    assert {r.speaker_id for r in report._rows(m, ("dev", "semi"))} == {dev, semi}
    assert report._cache_path(Path("c"), "praat", "hillenbrand") == Path("c/praat__hillenbrand.npz")
    assert report._cache_path(Path("c"), "praat", "hillenbrand", ("dev",)) == Path("c/praat__hillenbrand__dev.npz")
    assert report._key({"a": 1}, None) == {"a": 1} and report._key({"a": 1}, ("semi", "dev"))["tiers"] == ["dev", "semi"]
    assert "Includes" not in report._tiers_line(["dev"])
    assert "semi-private" in report._tiers_line(["dev", "semi"]) and "every gold speaker" in report._tiers_line(None)


def test_usc75_tiers_nest_with_vtl_mri_split():
    """D-125 (swapping D-035 / D-066): vtl-mri V-012's 25 test-only speakers lockbox, the 16 Annot-16 speakers semi,
    the other 34 dev."""
    ids = [f"usc75:sub{n:03d}" for n in range(1, 76)]
    a = tiers.assign(ids)
    assert {s for s in ids if a[s] == "lockbox"} == tiers.LOCKBOX_SPEAKERS and len(tiers.LOCKBOX_SPEAKERS) == 25
    assert {s for s in ids if a[s] == "semi"} == tiers.USC75_SEMI and len(tiers.USC75_SEMI) == 16
    assert sum(a[s] == "dev" for s in ids) == 34
    t = tiers.load()
    assert {s: t[s] for s in ids} == a


def test_artspeech_tiers():
    """D-069 amendment 1: ArtSpeech's P1 and P7 (vtl-mri's training speakers) are dev, the other 8 lockbox."""
    ids = [f"artspeech:P{n}" for n in range(1, 11)]
    dev = {"artspeech:P1", "artspeech:P7"}
    want = {s: "dev" if s in dev else "lockbox" for s in ids}
    assert tiers.assign(ids) == want
    assert {s: tiers.tier_of(s, {}) for s in ids} == want


def test_off_tiers_never_pass_the_filter(opened):
    """D-095: "reserve" and "excluded" speakers are in the file but no tier selection reads them."""
    opened("lockbox", "saarbruecken")
    t = {"saarbruecken:1": "reserve", "saarbruecken:2": "excluded", "saarbruecken:3": "lockbox"}
    assert {r.speaker_id for r in tiers.filter_rows(_rows(list(t)), ("dev", "lockbox"), t)} == {"saarbruecken:3"}


SETS = {"set:a": "dev", "set:b": "semi", "set:c": "lockbox", "set:d": "reserve", "set:e": "excluded"}


def test_the_fitting_group_is_for_fitting_only():
    """D-370: no evaluation may ask for it, a recording of theirs is refused, and only `fitting_group` names them."""
    t = {"set:a": "dev", "set:b": "fitting", "set:c": "semi"}
    assert tiers.fitting_group("set", "abc", t) == ["b"] and tiers.pick("set", "abc", tiers=t) == ["a"]
    with pytest.raises(tiers.TierLocked, match="never read"):
        tiers.pick("set", "abc", ("dev", "fitting"), t)
    one = next(s for s, x in tiers.load().items() if x == "fitting")
    with pytest.raises(tiers.TierLocked, match="never read"):
        tiers.guard(one)


def test_moves_between_tiers_are_recorded_and_never_loosen():
    """Everyone a move names is in the tier it says, and nobody has gone from dev to a tier that confirms."""
    f = json.loads(tiers.TIER_FILE.read_text(encoding="utf-8"))
    for m in f["moves"]:
        kinds = [k for k in m if "_to_" in k]
        assert set(kinds) <= {"dev_to_fitting", "semi_to_dev", "semi_to_fitting"} and kinds
        for k in kinds:
            assert {f["speakers"][f"{m['corpus']}:{p}"] for p in m[k]} == {k.split("_to_")[1]}


def test_dev_needs_nothing_and_the_rest_is_locked():
    assert tiers.pick("set", "abcde", tiers=SETS) == ["a"]
    for t in ("semi", "lockbox"):
        with pytest.raises(tiers.TierLocked, match="shut"):
            tiers.pick("set", "abcde", (t,), SETS)
        with pytest.raises(tiers.TierLocked):
            tiers.filter_rows(_rows(SETS), ("dev", t), SETS)


def test_reserved_and_excluded_speakers_are_always_refused(opened):
    opened("semi", "hillenbrand")
    for t in tiers.OFF_TIERS:
        with pytest.raises(tiers.TierLocked, match="never read"):
            tiers.unlock((t,), ("hillenbrand",))


def test_a_speaker_without_a_tier_is_an_error():
    with pytest.raises(KeyError):
        tiers.pick("set", ["z"], tiers=SETS)


def test_the_commands_ask_before_reading_anything(tmp_path):
    from types import SimpleNamespace

    from voice_analyser_bench import accept
    from voice_analyser_bench.eval import report

    (tmp_path / "gold_semi.json").write_text("{}")
    S = SimpleNamespace(name="x", A=("a",), B=("b",), out=tmp_path)
    for call in (lambda: accept.cmd_gold(S, "semi"), lambda: accept.cmd_report(S, "semi"), lambda: accept.cmd_reported(S),
                 lambda: report.build_report(None, tmp_path / "r.md", None, False, tiers=("semi",))):
        with pytest.raises(tiers.TierLocked):
            call()
