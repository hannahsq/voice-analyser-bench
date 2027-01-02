"""Speaker counts: built from invented lists, each person once, no ids or dates kept, and history that unlocks nothing."""

import json

import pytest

from voice_analyser_bench.eval import openings, speakers, tiers
from voice_analyser_bench.eval.datasets import mdb_stem_synth
from voice_analyser_bench.eval.speakers import Cell

HEAD = "AufnahmeID,AufnahmeTyp,AufnahmeDatum,Diagnose,SprecherID,Geburtsdatum,Geschlecht,Pathologien\n"


def _overview(tmp_path, **rows):
    """The five lists; rows: (recording, recorded, speaker, born, sex)."""
    for stem in speakers.SAARBRUECKEN_GROUPS:
        body = "".join(f"{i},n,{rec},SECRETNOTE,{who},{born},{sex},SECRETNOTE\n" for i, rec, who, born, sex in rows.get(stem, ()))
        (tmp_path / f"{stem}.csv").write_text(HEAD + body, encoding="utf-8")
    return tmp_path


def _cells():
    return [Cell("ptdb_tug", "dev", "F", "not recorded", ("general",), True, 6), Cell("ptdb_tug", "semi", "F", "not recorded", ("general",), True, 4),
            Cell("ptdb_tug", "semi", "M", "not recorded", ("general",), True, 3), Cell("hillenbrand", "semi", "F", "under 18", ("general",), True, 2),
            Cell("saarbruecken", "semi", "F", "60+", ("healthy",), True, 5), Cell("saarbruecken", "semi", "F", "60+", ("healthy",), False, 7),
            Cell("saarbruecken", "semi", "F", "60+", ("paresis", "healthy"), True, 1), Cell("saarbruecken", "reserve", "M", "18-39", ("paresis",), True, 9)]


def _run(monkeypatch, capsys, *argv, cells=None):
    monkeypatch.setattr(speakers, "load_cells", lambda: cells or _cells())
    monkeypatch.setattr(speakers, "check", lambda cells: [])
    assert speakers.main(list(argv)) == 0
    return capsys.readouterr().out


def test_saarbruecken_ages_groups_and_held(tmp_path, monkeypatch):
    monkeypatch.setattr(speakers, "SAARBRUECKEN_HEALTHY_HELD", 2)
    ov = _overview(tmp_path, healthy=[(30, "2001-05-10", 3, "1983-05-11", "w"), (10, "2001-05-10", 1, "1983-05-10", "m"), (20, "2001-05-10", 2, "1941-05-10", "w"),
                                      (40, "2010-01-01", 1, "1983-05-10", "m")],
                   Rekurrensparese=[(99, "2001-05-09", 3, "1941-05-10", "w")], Phonasthenie=[(98, "2001-05-10", 4, "1961-05-11", "m")])
    got = speakers.saarbruecken_people(ov)
    assert got["1"] == {"sex": "M", "age": "18-39", "voice": ("healthy",), "held": True}  # 18 that day; two recordings, one person
    assert got["2"]["age"] == "60+"
    assert got["3"] == {"sex": "F", "age": "under 18", "voice": ("paresis", "healthy"), "held": True}  # youngest age; held through the disorder zip
    assert got["4"]["age"] == "18-39"  # a day before 40


def test_healthy_people_past_the_archives_end_are_not_held(tmp_path, monkeypatch):
    monkeypatch.setattr(speakers, "SAARBRUECKEN_HEALTHY_HELD", 1)
    got = speakers.saarbruecken_people(_overview(tmp_path, healthy=[(9, "2001-01-01", 1, "1950-01-01", "w"), (10, "2001-01-01", 2, "1950-01-01", "w")]))
    assert got["1"]["held"] and not got["2"]["held"]  # ordered as numbers, not as text


def test_build_counts_each_person_once_and_keeps_no_ids(tmp_path):
    people = {"saarbruecken": {"777001": {"sex": "F", "age": "60+", "voice": ("paresis", "healthy"), "held": True}, "777002": {"sex": "F", "age": "60+", "voice": ("paresis", "healthy"), "held": True}},
              "mir1k": {"somename": {}}}
    cells = speakers.build(people, {"saarbruecken:777001": "semi", "saarbruecken:777002": "semi", "mir1k:somename": "dev"})
    assert sum(c.n for c in cells) == 3 and len(cells) == 2
    speakers.save(cells, tmp_path / "c.json")
    text = (tmp_path / "c.json").read_text(encoding="utf-8")
    assert "777001" not in text and "somename" not in text
    assert speakers.load_cells(tmp_path / "c.json") == cells


def test_build_refuses_a_list_that_disagrees_with_the_tiers():
    with pytest.raises(ValueError, match="1 people in the tiers but not in its list, 0 the other way"):
        speakers.build({"mir1k": {"a": {}}}, {"mir1k:a": "dev", "mir1k:b": "semi"})
    with pytest.raises(ValueError, match="0 people in the tiers but not in its list, 1 the other way"):
        speakers.build({"mir1k": {"a": {}, "b": {}}}, {"mir1k:a": "dev"})
    with pytest.raises(ValueError):
        speakers.build({}, {"mir1k:a": "dev"})


def test_check_finds_a_moved_speaker():
    cells = speakers.build({"mir1k": {"a": {}, "b": {}}}, {"mir1k:a": "dev", "mir1k:b": "semi"})
    assert speakers.check(cells, {"mir1k:a": "dev", "mir1k:b": "semi"}) == []
    assert speakers.check(cells, {"mir1k:a": "dev", "mir1k:b": "dev"}) == ["mir1k dev: 1 counted, 2 in the tiers", "mir1k semi: 1 counted, 0 in the tiers"]


def test_filters():
    n = lambda **k: sum(c.n for c in speakers.choose(_cells(), **k))  # noqa: E731
    assert n(who=["women"]) == 23 and n(who=["girls"]) == 2  # children are not counted as women
    assert n(voice=["healthy"]) == 12  # someone also in a disorder group is not "healthy"
    assert n(voice=["paresis"]) == 10 and n(voice=["paresis", "healthy"]) == 22
    assert n(recording=["read sentences"], who=["women"]) == 10 and n(reference=["hand-checked formants"]) == 2


def test_need_counts_only_people_we_hold(monkeypatch, capsys):
    out = _run(monkeypatch, capsys, "--corpus", "saarbruecken", "--voice", "healthy", "--need", "6")
    assert "12 (5 held)" in out and "semi: no, 5" in out


def test_report_shows_history_and_off_tiers(monkeypatch, capsys):
    out = _run(monkeypatch, capsys)
    assert "reserve" in out and "excluded" not in out  # off-tier columns only when they hold someone
    assert "ptdb_tug, semi: 4 claims checked (D-024, D-025, D-033, D-163), read 2 more times (D-164)" in out
    assert "hillenbrand, semi: 3 claims checked (D-025, D-033, D-163)" in out
    assert "saarbruecken, semi" not in out and "could share a person" in out


def test_report_shows_uses_since(monkeypatch, capsys, opened):
    use = opened("semi", "ptdb_tug", "hillenbrand")
    out = _run(monkeypatch, capsys)
    assert f"OPEN NOW: {use}" in out and "ptdb_tug, semi: 1 claim checked (D-900)" not in out  # opened, but nobody read yet
    tiers.unlock(("semi",), ("ptdb_tug",))
    out = _run(monkeypatch, capsys)
    assert "ptdb_tug, semi: 1 claim checked (D-900), read 1 time" in out and "hillenbrand, semi: 1 claim checked (D-900)" not in out


def test_chance_against_simulation():
    np = pytest.importorskip("numpy")
    from scipy.stats import t

    rng, n, runs = np.random.default_rng(0), 6, 40000
    x = rng.normal(5, 6, (runs, n))
    low = x.mean(1) - t.ppf(0.975, n - 1) * x.std(1, ddof=1) / n ** 0.5
    assert speakers.chance(n, 5, 6) == pytest.approx((low > 0).mean(), abs=0.01)
    assert speakers.chance(1, 5, 6) == 0
    assert speakers.chance(4, 5, 6) < speakers.chance(40, 5, 6)
    assert speakers.chance(10 ** 5, 5, 6, seed_sd=6) < 0.2  # no number of speakers makes up for one training run
    assert speakers.chance(8, 5, 6, seed_sd=6, seeds=6) > speakers.chance(8, 5, 6, seed_sd=6)


def test_effect_needs_a_spread(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        speakers.main(["--effect", "5"])
    assert "too hopeful" in _run(monkeypatch, capsys, "--effect", "5", "--speaker-sd", "6", "--need", "4")


def test_history_unlocks_nothing(monkeypatch):
    """Phase one's uses must never open a tier, even if the log and the ledger are pointed straight at them."""
    monkeypatch.setenv(tiers.LOG_ENV, str(speakers.HISTORY_FILE))
    assert tiers.logged_uses() == []
    monkeypatch.setenv(openings.LEDGER_ENV, str(speakers.HISTORY_FILE))
    monkeypatch.setenv(openings.KEY_ENV, "x")
    for use in {u["decision"] for u in speakers.load_history()["uses"]}:
        monkeypatch.setenv(openings.USE_ENV, use)
        with pytest.raises((tiers.TierLocked, ValueError)):
            tiers.unlock(("semi",), ("ptdb_tug",))


def test_stale_counts_stop_the_command(monkeypatch, capsys):
    monkeypatch.setattr(speakers, "load_cells", _cells)  # not the tier file's totals
    assert speakers.main([]) == 1
    assert "run `build` again" in capsys.readouterr().err


def test_mdb_singers(tmp_path):
    (tmp_path / "vocal_stems.txt").write_text("A_x_STEM_01.RESYN\nA_y_STEM_01.RESYN\nB_x_STEM_02.RESYN\nC_x_STEM_01.RESYN\n", encoding="utf-8")
    meta = {"A_x": {"A_x_STEM_01.RESYN": "male singer", "A_x_STEM_02.RESYN": "flute"}, "A_y": {"A_y_STEM_01.RESYN": "female singer"},
            "B_x": {"B_x_STEM_01.RESYN": "male singer", "B_x_STEM_02.RESYN": "female singer"}, "C_x": {"C_x_STEM_01.RESYN": "choir"}}
    out = mdb_stem_synth.write_vocal_singers(tmp_path, meta.__getitem__)
    assert speakers.mdb_people(out) == {"A": {"sex": "mixed"}, "B": {"sex": "F"}, "C": {"sex": "not recorded"}}


# --- the committed counts -------------------------------------------------------------------------------------------

def test_committed_counts_agree_with_the_tiers():
    cells = speakers.load_cells()
    assert speakers.check(cells) == []
    assert {c.corpus for c in cells} == set(speakers.CORPORA)


def test_committed_counts_against_known_draws():
    """D-095's, D-125's and D-024's own counts, worked out separately when the tiers were drawn, with D-370's ten moves."""
    cells = speakers.load_cells()

    def n(tier, held=None, **k):
        return sum(c.n for c in speakers.choose(cells, **k) if c.tier == tier and held in (None, c.held))

    healthy = dict(corpus=["saarbruecken"], voice=["healthy"])
    assert [n(t, who=["women"], **healthy) for t in tiers.TIERS] == [50, 175, 181]
    assert [n(t, who=["men"], **healthy) for t in tiers.TIERS] == [50, 171, 174]
    assert [n(t, held=True, **healthy) for t in tiers.TIERS] == [100, 267, 278]
    assert [n("fitting", True, who=[w], **healthy) for w in ("women", "men")] == [5, 5]
    assert [n(t, who=["women"], voice=["paresis"]) for t in tiers.TIERS] == [31, 23, 24]
    assert [n(t, who=["women"], corpus=["hillenbrand"]) for t in tiers.TIERS] == [29, 19, 0]
    assert [n(t, who=["girls"], corpus=["hillenbrand"]) for t in tiers.TIERS] == [11, 8, 0]
    assert [n(t, corpus=["usc75"]) for t in tiers.TIERS] == [34, 16, 25]
