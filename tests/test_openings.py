"""The lock on speakers beyond dev: one claim, named corpora, one job, and shut afterwards. Most tests try to get in."""

import json
import sys
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np
import pytest

from voice_analyser_bench.eval import openings, tiers
from voice_analyser_bench.eval.openings import Refused

ASK = dict(entry="D-900", tier="semi", corpora=["ptdb_tug"], claim="c", approved="Hannah", purpose="confirmation", dev_result="better on dev")
READ = "from voice_analyser_bench.eval import tiers; tiers.unlock(('semi',), ('ptdb_tug',)); tiers.unlock(('semi',), ('ptdb_tug',))"


@pytest.fixture
def books(monkeypatch, tmp_path):
    """A log with D-900's semi-private and lockbox uses, and an empty ledger."""
    log, ledger = tmp_path / "log.jsonl", tmp_path / "ledger.jsonl"
    log.write_text("".join(json.dumps({"entry_id": "D-900", "tier": t, "reason": r}) + "\n" for t, r in (("semi-private", "x"), ("lockbox", "just looking"))), encoding="utf-8")
    ledger.touch()
    monkeypatch.setenv(tiers.LOG_ENV, str(log))
    monkeypatch.setenv(openings.LEDGER_ENV, str(ledger))
    return ledger


def _locked(match, tier="semi", corpora=("ptdb_tug",)):
    with pytest.raises(tiers.TierLocked, match=match):
        tiers.unlock((tier,), corpora)


# --- getting in -----------------------------------------------------------------------------------------------------

def test_an_opening_lets_in_its_tier_and_corpora_only(opened):
    opened("semi", "ptdb_tug", "hillenbrand")
    assert tiers.unlock(("dev", "semi"), ("ptdb_tug",)) == {"dev", "semi"}
    _locked("opens hillenbrand, ptdb_tug, not mir1k", corpora=("ptdb_tug", "mir1k"))
    _locked("opens semi only", "lockbox", ("saarbruecken",))
    _locked("say which corpora", corpora=())


def test_a_logged_use_alone_opens_nothing(books, monkeypatch):
    """The old lock: an entry with a logged use, named in the environment."""
    monkeypatch.setenv(openings.USE_ENV, "D-900")
    _locked("shut")
    monkeypatch.setenv(openings.KEY_ENV, "guess")
    _locked("not an opening")


def test_the_wrong_key_and_the_written_hash_dont_work(opened, monkeypatch):
    use = opened("semi", "ptdb_tug")
    monkeypatch.setenv(openings.KEY_ENV, "guess")
    _locked("isn't its key")
    monkeypatch.setenv(openings.KEY_ENV, next(e["key"] for e in openings.events() if e["id"] == use))
    _locked("isn't its key")


def test_shut_or_out_of_time_or_redrawn(opened, monkeypatch):
    use = opened("semi", "ptdb_tug")
    real = openings._now
    monkeypatch.setattr(openings, "_now", lambda: real().replace(year=real().year + 1))
    _locked("ran out of time")
    monkeypatch.setattr(openings, "_now", real)
    moved = {**tiers.load(), "ptdb_tug:F01": "lockbox"}
    monkeypatch.setattr(tiers, "load", lambda path=None: moved)
    _locked("changed tier")
    monkeypatch.undo()


def test_shut(opened):
    use = opened("semi", "ptdb_tug")
    tiers.unlock(("semi",), ("ptdb_tug",))
    openings.shut(use, 0)
    _locked("has been shut")


def test_filter_and_pick_check_the_corpora_they_would_return(opened):
    from voice_analyser_bench.data.manifest import ManifestRow

    t = {"ptdb_tug:F01": "semi", "mir1k:a": "semi", "mir1k:b": "dev"}
    rows = [ManifestRow(f"{i}.wav", i.split(":")[0], i, "gold", 16000, 1.0, "x") for i in t]
    opened("semi", "ptdb_tug")
    with pytest.raises(tiers.TierLocked, match="not mir1k"):
        tiers.filter_rows(rows, ("semi",), t)
    with pytest.raises(tiers.TierLocked, match="not mir1k"):
        tiers.pick("mir1k", ["a", "b"], ("dev", "semi"), t)
    assert [r.speaker_id for r in tiers.filter_rows([rows[0], rows[2]], ("dev", "semi"), t)] == ["ptdb_tug:F01", "mir1k:b"]


# --- ways round the old lock ----------------------------------------------------------------------------------------

def test_recordings_are_refused_however_they_were_chosen(opened, tmp_path):
    import soundfile as sf

    from voice_analyser_bench.eval.datasets import GoldItem, load_audio

    sf.write(tmp_path / "x.wav", np.zeros(160, np.float32), 16000)
    t = tiers.load()
    who = {k: next(s for s in sorted(t) if s.startswith("ptdb_tug:") and t[s] == k) for k in ("dev", "semi")}
    item = {k: GoldItem(tmp_path / "x.wav", s, np.zeros(1)) for k, s in who.items()}
    assert len(load_audio(item["dev"])) == 160
    with pytest.raises(tiers.TierLocked):
        load_audio(item["semi"])
    with pytest.raises(KeyError):
        load_audio(GoldItem(tmp_path / "x.wav", "ptdb_tug:nobody", np.zeros(1)))
    opened("semi", "ptdb_tug")
    assert len(load_audio(item["semi"])) == 160


def test_stored_predictions_are_refused_too(opened, monkeypatch):
    """These functions gave back a cached semi-private file without asking."""
    from voice_analyser_bench.eval import report

    monkeypatch.setattr(report, "manifest_hash", lambda p: "h")
    monkeypatch.setattr(report, "_load_cache", lambda path, key: {"labels": "secret", "tiers": key["tiers"]})
    monkeypatch.setattr(report, "registry", lambda: {"ptdb_tug": SimpleNamespace(frame_labels=1)})
    cfg, b = SimpleNamespace(data=SimpleNamespace(manifests=".", root=".")), SimpleNamespace(name="b", version="1")
    from pathlib import Path

    calls = {"hillenbrand": lambda t: report.run_formant_baseline(b, cfg, Path("."), False, print, t),
             "ptdb_tug": lambda t: report.run_f0_baseline(b, "ptdb_tug", cfg, Path("."), False, print, t)}
    for corpus, call in calls.items():
        with pytest.raises(tiers.TierLocked):
            call(("semi",))
        assert call(None)["tiers"] == ["dev"]
    with pytest.raises(tiers.TierLocked):
        report.run_frame_labels("ptdb_tug", cfg, Path("."), False, print, ("dev", "semi"))
    opened("semi", "ptdb_tug")
    assert calls["ptdb_tug"](("semi",))["tiers"] == ["semi"]
    with pytest.raises(tiers.TierLocked):
        calls["hillenbrand"](("semi",))


def test_closed_phase_reads_only_open_speakers(opened, monkeypatch, tmp_path):
    """It used to read every PTDB-TUG speaker in the reference."""
    import soundfile as sf

    from voice_analyser_bench import accept
    from voice_analyser_bench.eval import model_eval

    t = tiers.load()
    dev, semi = (next(s.split(":")[1] for s in sorted(t) if s.startswith("ptdb_tug:F") and t[s] == k) for k in ("dev", "semi"))
    np.savez(tmp_path / "ref.npz", speaker=[dev, semi], sex=["f", "f"], utt=["u", "u"], t=[0.0, 0.0], cp=np.ones((2, 3)))
    for s in (dev, semi):
        (tmp_path / "FEMALE" / "MIC" / s).mkdir(parents=True)
        sf.write(tmp_path / "FEMALE" / "MIC" / s / "u.wav", np.zeros(1600), 16000)
    heard = []
    monkeypatch.setattr(model_eval, "_analyse", lambda ckpt, x, sr: heard.append(1) or {"formants": np.full((10, 4), 500.0)})
    S = SimpleNamespace(cp_path=tmp_path / "out.npz", cp_ref=tmp_path / "ref.npz", cp_audio=tmp_path, models=("m",), ckpt={"m": "c"}, cache=tmp_path)
    accept.cmd_closed_phase(S)
    assert len(heard) == 1 and np.isnan(np.load(S.cp_path)["m"][1]).all()
    opened("semi", "ptdb_tug")
    accept.cmd_closed_phase(S)  # fills in the rest, and only that
    assert len(heard) == 2 and np.isfinite(np.load(S.cp_path)["m"]).all()


# --- asking for an opening ------------------------------------------------------------------------------------------

@pytest.mark.parametrize("change, match", [
    ({"tier": "dev"}, "only semi and lockbox"), ({"tier": "reserve"}, "never read"), ({"claim": " "}, "names its claim"), ({"approved": ""}, "who approved"),
    ({"corpora": []}, "no corpus named"), ({"corpora": ["ptdb_tug", "usc"]}, "usc: semi has recordings"), ({"corpora": ["mocha_timit"]}, "mocha_timit: semi"),
    ({"hours": 100}, "up to 72"), ({"dev_result": ""}, "follows a dev result"), ({"purpose": "first-test"}, "it's a confirmation"), ({"purpose": "acceptance"}, "for semi"),
    ({"entry": "D-901"}, "no logged semi use"), ({"purpose": "rerun", "why": "w"}, "never opened"),
    ({"tier": "lockbox", "corpora": ["saarbruecken"], "purpose": "acceptance"}, "names no milestone"),
])
def test_what_is_refused(books, change, match):
    with pytest.raises(Refused, match=match):
        openings.start(**{**ASK, **change})
    assert openings.events() == []


def test_one_claim_once(books):
    use, _ = openings.start(**ASK)
    with pytest.raises(Refused, match="already opened semi"):  # even though the job may have failed
        openings.start(**ASK)
    with pytest.raises(Refused, match="already opened semi"):
        openings.start(**{**ASK, "corpora": ["mir1k"]})
    with pytest.raises(Refused, match="say why"):
        openings.start(**{**ASK, "purpose": "rerun"})
    with pytest.raises(Refused, match="adding corpora"):
        openings.start(**{**ASK, "purpose": "rerun", "why": "crashed", "corpora": ["ptdb_tug", "mir1k"]})
    again, _ = openings.start(**{**ASK, "purpose": "rerun", "why": "crashed"})
    assert (use, again) == ("D-900.1", "D-900.2")


def test_a_missing_ledger_is_not_quietly_started(books, monkeypatch, tmp_path):
    """Otherwise running from another folder would forget every earlier opening."""
    monkeypatch.setenv(openings.LEDGER_ENV, str(tmp_path / "elsewhere.jsonl"))
    with pytest.raises(Refused, match="no ledger"):
        openings.start(**ASK)


def test_a_damaged_ledger_stops_everything(books):
    books.write_text("{broken\n", encoding="utf-8")
    with pytest.raises(ValueError):
        openings.start(**ASK)


# --- jobs -----------------------------------------------------------------------------------------------------------

def _kinds():
    return [e["event"] for e in openings.events()]


def test_run_opens_for_the_job_and_shuts_after_it(books):
    assert openings.run([sys.executable, "-c", READ], **ASK) == 0
    assert _kinds() == ["open", "read", "close"]  # asked twice, one read
    assert openings.uses()[0]["reads"] == {"ptdb_tug": 1} and not openings.uses()[0]["live"]
    _locked("shut")  # the key went to the job, not to us


@pytest.mark.parametrize("command", [[sys.executable, "-c", "raise SystemExit(3)"], ["no-such-program-here"]])
def test_run_shuts_after_a_failure(books, command):
    try:
        assert openings.run(command, **ASK) == 3
    except FileNotFoundError:
        assert command == ["no-such-program-here"]
    assert _kinds() == ["open", "close"]


def test_workers_share_a_read_and_new_processes_count(books):
    """A process's workers inherit its note; two steps of a chain are two reads."""
    child = f"import subprocess, sys; {READ}; subprocess.run([sys.executable, '-c', {READ!r}], check=True)"
    two = f"import subprocess, sys; [subprocess.run([sys.executable, '-c', {child!r}], check=True) for _ in range(2)]"
    assert openings.run([sys.executable, "-c", two], **ASK) == 0
    assert openings.uses()[0]["reads"] == {"ptdb_tug": 2}
    assert openings.use_lines(["ptdb_tug"]) == ["ptdb_tug, semi: 1 claim checked (D-900), read 2 times"]


def test_a_rerun_is_the_same_claim(books):
    openings.run([sys.executable, "-c", READ], **ASK)
    openings.run([sys.executable, "-c", READ], **{**ASK, "purpose": "rerun", "why": "crashed"})
    assert openings.use_lines(["ptdb_tug"]) == ["ptdb_tug, semi: 1 claim checked (D-900), read 2 times"]


def test_writers_take_turns(books):
    with ThreadPoolExecutor(8) as ex:
        list(ex.map(lambda i: openings.shut(f"x{i}", i), range(40)))
    assert sorted(e["exit"] for e in openings.events()) == list(range(40)) and not list(books.parent.glob("*.lock"))


def test_the_ledger_never_holds_the_key(books):
    _, key = openings.start(**ASK)
    assert key not in books.read_text(encoding="utf-8")


def test_check_opens_nothing_and_shows_past_use(books, capsys):
    argv = ["run", "--entry", "D-900", "--tier", "semi", "--corpus", "ptdb_tug", "--claim", "c", "--dev-result", "d", "--approved", "h"]
    assert openings.main([*argv, "--check"]) == 0
    out = capsys.readouterr().out
    assert "ptdb_tug, women: 4" in out and "4 claims checked (D-024" in out and "Nothing was opened" in out and openings.events() == []
    assert openings.main([*argv, "--", sys.executable, "-c", READ]) == 0
    assert openings.main([*argv, "--", sys.executable, "-c", READ]) == 1
    assert "already opened" in capsys.readouterr().err
    assert openings.main(["list"]) == 0 and "ptdb_tug read 1x" in capsys.readouterr().out
