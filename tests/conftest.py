"""No test may use an opening, a log or a ledger from outside, or write to a real one."""

import json

import pytest

from voice_analyser_bench.eval import openings, tiers


@pytest.fixture(autouse=True)
def _nothing_open(monkeypatch, tmp_path):
    for name in (openings.USE_ENV, openings.KEY_ENV, openings.READ_ENV):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv(tiers.LOG_ENV, str(tmp_path / "no_log.jsonl"))
    monkeypatch.setenv(openings.LEDGER_ENV, str(tmp_path / "no_ledger.jsonl"))


@pytest.fixture
def opened(monkeypatch, tmp_path):
    """opened(tier, *corpora): this process holds the key to a fresh opening; gives its id."""
    def make(tier, *corpora, entry="D-900", hours=1.0, **more):
        log, ledger = tmp_path / "log.jsonl", tmp_path / "ledger.jsonl"
        name = {"semi": "semi-private"}.get(tier, tier)
        with open(log, "a", encoding="utf-8") as f:
            f.write(json.dumps({"entry_id": entry, "tier": name, "reason": "M4 acceptance"}) + "\n")
        ledger.touch()
        monkeypatch.setenv(tiers.LOG_ENV, str(log))
        monkeypatch.setenv(openings.LEDGER_ENV, str(ledger))
        purpose = openings.CLAIMS[tier][0]
        said = {"claim": "c", "approved": "a", "purpose": purpose, "dev_result": "d" if purpose == "confirmation" else ""} | more
        use, key = openings.start(entry, tier, corpora, hours=hours, **said)
        monkeypatch.setenv(openings.USE_ENV, use)
        monkeypatch.setenv(openings.KEY_ENV, key)
        monkeypatch.setenv(openings.READ_ENV, "")
        return use
    return make
