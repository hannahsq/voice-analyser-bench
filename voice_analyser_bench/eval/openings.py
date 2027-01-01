"""Opening semi-private or lockbox speakers: one claim, named corpora, one job, then shut again.

    python -m voice_analyser_bench.eval.openings run --entry D-412 --tier semi --corpus ptdb_tug hillenbrand \\
        --claim "..." --dev-result "..." --approved "Hannah, 2027-02-03" -- bash chain.sh
    ... openings run --check ...     # say what would be opened and how often those people have been used; open nothing
    ... openings list                # every opening, and how often each was read

`run` starts the command with a key that exists nowhere else, and shuts the opening when the command ends, however it
ends. Everything that reads gold speakers asks `permit` (through `tiers.unlock`), which wants that key, the tier, every
corpus, an opening that is neither shut nor out of time, and the speaker split it was made for. So an old use, a
variable left in a shell, or another job's opening gets nobody in.

Before opening, the entry must be in the decision log with a use of that tier (`tiers.logged_uses`). Each entry opens a
tier for its claim once. After that only `--purpose rerun` (the job broke before giving a result) or `reproduction`
(decides nothing) will open it, for the same corpora or fewer, with a reason.

Openings, reads and closings are added to a ledger of JSON lines, `docs/tier_openings.jsonl` under the working directory
or $VA_TIER_LEDGER, to be committed with the results. A read is one process (with its workers) that reached those
speakers' recordings or stored predictions, so reading a cache counts.

It stops mistakes and leaves a trail. It can't stop someone who opens the files themselves, and it takes `--approved` at
its word.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterable

LEDGER_ENV, DEFAULT_LEDGER = "VA_TIER_LEDGER", "docs/tier_openings.jsonl"
USE_ENV, KEY_ENV, READ_ENV = "VA_TIER_USE", "VA_TIER_KEY", "VA_TIER_READ"
CLAIMS = {"semi": ("confirmation", "first-test"), "lockbox": ("acceptance",)}  # purposes that use up the entry's one claim
AGAIN = ("rerun", "reproduction")
HOURS, MAX_HOURS = 12.0, 72.0


class Refused(PermissionError):
    """An opening that the rules don't allow."""


def ledger_path(path: str | Path | None = None) -> Path:
    return Path(path or os.environ.get(LEDGER_ENV) or DEFAULT_LEDGER)


def events(path: str | Path | None = None) -> list[dict]:
    """Every line of the ledger, oldest first; none if there is no ledger. A line that can't be read is an error."""
    p = ledger_path(path)
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()] if p.is_file() else []


@contextlib.contextmanager
def _only_writer(p: Path, wait: float = 20.0):
    """Holds `<ledger>.lock`, so that two processes can't write over each other or take the same number."""
    lock, give_up = p.with_name(p.name + ".lock"), time.monotonic() + wait
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL))
            break
        except (FileExistsError, PermissionError):  # Windows gives the second while the file is being deleted
            if time.monotonic() > give_up:
                raise TimeoutError(f"{lock} is in the way; delete it if no job is writing to the ledger") from None
            time.sleep(0.02)
    try:
        yield
    finally:
        lock.unlink()


def _add(p: Path, event: dict) -> None:
    with open(p, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def _now() -> datetime:
    return datetime.now(timezone.utc).replace(microsecond=0)


def _hash(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def split_id() -> str:
    """Names the current speaker split: it changes when anyone's tier does."""
    from . import tiers

    t = tiers.load()
    fixed = sorted([*(f"{s}=dev" for s in tiers.ARTSPEECH_DEV), *(f"{s}=lockbox" for s in tiers.LOCKBOX_SPEAKERS), *tiers.DEV_ONLY, *tiers.LOCKBOX])
    return hashlib.sha256(json.dumps([sorted((s, tiers.tier_of(s, t)) for s in t), fixed]).encode()).hexdigest()[:16]


# --- asking ---------------------------------------------------------------------------------------------------------

def permit(tier: str, corpora: Iterable[str]) -> None:
    """Raises `tiers.TierLocked` unless this process was started by an opening of `tier` that covers every one of `corpora`.
    The first time a process gets in, the read is added to the ledger."""
    from .tiers import TierLocked

    corpora = sorted(set(corpora))
    if not corpora:
        raise TierLocked(f"{tier}: say which corpora, since an opening covers only the ones it names")
    use, key = os.environ.get(USE_ENV), os.environ.get(KEY_ENV)
    if not use or not key:
        raise TierLocked(f"{tier}: shut. Start the job with `python -m voice_analyser_bench.eval.openings run ...`, which opens it for one claim")
    log = events()
    o = next((e for e in log if e["event"] == "open" and e["id"] == use), None)
    if o is None or not secrets.compare_digest(o["key"], _hash(key)):
        raise TierLocked(f"{tier}: {use} is not an opening in {ledger_path()}, or this isn't its key")
    if any(e["event"] == "close" and e["id"] == use for e in log):
        raise TierLocked(f"{tier}: {use} has been shut")
    if _now() >= datetime.fromisoformat(o["until"]):
        raise TierLocked(f"{tier}: {use} ran out of time at {o['until']}")
    if o["tier"] != tier:
        raise TierLocked(f"{tier}: {use} opens {o['tier']} only")
    if set(corpora) - set(o["corpora"]):
        raise TierLocked(f"{tier}: {use} opens {', '.join(o['corpora'])}, not {', '.join(sorted(set(corpora) - set(o['corpora'])))}")
    if o["split"] != split_id():
        raise TierLocked(f"{tier}: speakers have changed tier since {use} was opened")
    noted = set(filter(None, os.environ.get(READ_ENV, "").split(",")))  # inherited by worker processes, so they don't count again
    new = [c for c in corpora if f"{use}:{c}" not in noted]
    if new:
        p = ledger_path()
        with _only_writer(p):
            _add(p, {"event": "read", "id": use, "corpora": new, "by": Path(sys.argv[0] or "python").name, "at": _now().isoformat()})
        os.environ[READ_ENV] = ",".join(sorted(noted | {f"{use}:{c}" for c in new}))


# --- opening and shutting -------------------------------------------------------------------------------------------

def check(entry: str, tier: str, corpora: Iterable[str], claim: str, approved: str, purpose: str, dev_result: str = "", why: str = "",
          hours: float = HOURS, path: str | Path | None = None, log: str | Path | None = None) -> list[dict]:
    """The ledger's events, if this opening may be made; raises `Refused` with the reason if not."""
    from . import speakers, tiers

    corpora = set(corpora)
    if tier not in CLAIMS:
        raise Refused(f"{tier}: only {' and '.join(CLAIMS)} are opened" + (", and this tier is never read" if tier in tiers.OFF_TIERS else ""))
    if purpose not in (*CLAIMS[tier], *AGAIN):
        raise Refused(f"{purpose}: for {tier}, the purpose is one of {', '.join((*CLAIMS[tier], *AGAIN))}")
    if not claim.strip() or not approved.strip():
        raise Refused("an opening names its claim, and who approved it and when")
    if not 0 < hours <= MAX_HOURS:
        raise Refused(f"an opening lasts up to {MAX_HOURS:g} hours")
    there = {c.corpus for c in speakers.load_cells() if c.tier == tier and c.held}
    if not corpora or corpora - there:
        raise Refused(f"{', '.join(sorted(corpora - there)) or 'no corpus named'}: {tier} has recordings of people in {', '.join(sorted(there))}")
    if purpose == "confirmation" and not dev_result.strip():
        raise Refused("a confirmation follows a dev result: give it with --dev-result, or call it a first-test")
    if purpose == "first-test" and dev_result.strip():
        raise Refused("with a dev result it's a confirmation, not a first-test")
    reasons = [r for e, t, r in tiers.logged_uses(log) if e == entry and t == tier]
    if not reasons:
        raise Refused(f"{entry} has no logged {tier} use: log it first")
    if tier == "lockbox" and not any(tiers.MILESTONE.search(r) for r in reasons):
        raise Refused(f"{entry}'s logged reason names no milestone (M4, say): the lockbox opens only at milestone acceptance")
    evs = events(path)
    before = [e for e in evs if e["event"] == "open" and e["entry"] == entry and e["tier"] == tier]
    if purpose in AGAIN:
        if not before:
            raise Refused(f"{purpose}: {entry} has never opened {tier}")
        if corpora - set(before[0]["corpora"]):
            raise Refused(f"{purpose}: {entry} first opened {', '.join(before[0]['corpora'])}; adding corpora is a new claim")
        if not why.strip():
            raise Refused(f"{purpose}: say why with --why")
    elif before:
        raise Refused(f"{entry} has already opened {tier} for its claim ({before[0]['id']}); a new claim needs its own entry")
    return evs


def start(entry: str, tier: str, corpora: Iterable[str], claim: str, approved: str, purpose: str, dev_result: str = "", why: str = "",
          hours: float = HOURS, path: str | Path | None = None, log: str | Path | None = None) -> tuple[str, str]:
    """Writes the opening; gives its id and key. Use `run`, which also shuts it."""
    p = ledger_path(path)
    if not p.is_file():
        raise Refused(f"no ledger at {p}: start from the folder that holds it, or make an empty file there if this is the first")
    with _only_writer(p):
        evs = check(entry, tier, corpora, claim, approved, purpose, dev_result, why, hours, path, log)
        use, key, now = f"{entry}.{sum(e['event'] == 'open' and e['entry'] == entry for e in evs) + 1}", secrets.token_hex(16), _now()
        said = {"dev_result": dev_result, "why": why}
        _add(p, {"event": "open", "id": use, "entry": entry, "tier": tier, "corpora": sorted(set(corpora)), "purpose": purpose, "claim": claim,
                 **{k: v for k, v in said.items() if v.strip()}, "approved": approved, "split": split_id(), "key": _hash(key),
                 "at": now.isoformat(), "until": (now + timedelta(hours=hours)).isoformat()})
    return use, key


def shut(use: str, exit_code: int | None, path: str | Path | None = None) -> None:
    p = ledger_path(path)
    with _only_writer(p):
        _add(p, {"event": "close", "id": use, "exit": exit_code, "at": _now().isoformat()})


def run(command: list[str], **opening) -> int:
    """Opens, runs `command` with the key, and shuts the opening whatever happens; gives the command's exit code."""
    path = ledger_path(opening.get("path")).resolve()
    use, key = start(**opening)
    code = None
    try:
        env = {k: v for k, v in os.environ.items() if k != READ_ENV}
        code = subprocess.run(command, env={**env, USE_ENV: use, KEY_ENV: key, LEDGER_ENV: str(path)}).returncode
    finally:
        shut(use, code, path)
    return code


# --- looking back ---------------------------------------------------------------------------------------------------

def uses(path: str | Path | None = None) -> list[dict]:
    """One per opening: the opening's fields, `reads` (corpus -> times read), `shut`, and `live`."""
    evs = events(path)
    closed = {e["id"] for e in evs if e["event"] == "close"}
    out = []
    for o in (e for e in evs if e["event"] == "open"):
        reads = {c: sum(c in e["corpora"] for e in evs if e["event"] == "read" and e["id"] == o["id"]) for c in o["corpora"]}
        out.append({**o, "reads": reads, "shut": o["id"] in closed,
                    "live": o["id"] not in closed and _now() < datetime.fromisoformat(o["until"])})
    return out


def use_lines(corpora: Iterable[str], path: str | Path | None = None) -> list[str]:
    """One line per corpus and tier opened: claims checked on those people (an opening nobody read counts for nothing), and reads."""
    out, seen = [], uses(path)
    for corpus in sorted(set(corpora)):
        for tier in CLAIMS:
            read = [u for u in seen if u["tier"] == tier and u["reads"].get(corpus)]
            if read:
                entries = sorted({u["entry"] for u in read})  # a rerun is the same claim
                n = sum(u["reads"][corpus] for u in read)
                out.append(f"{corpus}, {tier}: {len(entries)} claim{'s' * (len(entries) != 1)} checked ({', '.join(entries)}), read {n} time{'s' * (n != 1)}")
    return out + [f"OPEN NOW: {u['id']}, {u['tier']}, {', '.join(u['corpora'])}, until {u['until']}" for u in seen if u["live"]]


def _people(tier: str, corpora: Iterable[str]) -> list[str]:
    from . import speakers

    cells = [c for c in speakers.load_cells() if c.tier == tier and c.corpus in corpora]
    groups = speakers.tally(cells, ("corpus", "who"))
    return [f"  {corpus}, {who}: {speakers._count(*d[tier])}" for (corpus, who), d in sorted(groups.items())]


def main(argv: list[str] | None = None) -> int:
    from . import speakers

    argv = sys.argv[1:] if argv is None else argv
    argv, command = (argv[:argv.index("--")], argv[argv.index("--") + 1:]) if "--" in argv else (argv, [])
    p = argparse.ArgumentParser(prog="python -m voice_analyser_bench.eval.openings", description="Open semi-private or lockbox speakers for one claim and one job.")
    sub = p.add_subparsers(dest="do", required=True)
    sub.add_parser("list", help="every opening so far")
    r = sub.add_parser("run", help="open, run the command after --, and shut")
    r.add_argument("--entry", required=True, help="the decision entry that holds the claim and its bar")
    r.add_argument("--tier", required=True, choices=list(CLAIMS))
    r.add_argument("--corpus", nargs="+", required=True, help="every corpus the job reads beyond dev, and no others")
    r.add_argument("--claim", required=True)
    r.add_argument("--purpose", choices=sorted({x for v in CLAIMS.values() for x in v} | set(AGAIN)), help="default: confirmation, or acceptance for the lockbox")
    r.add_argument("--dev-result", default="", help="what dev showed; needed for a confirmation")
    r.add_argument("--why", default="", help="needed for a rerun or reproduction")
    r.add_argument("--approved", required=True, help="who said yes, and when")
    r.add_argument("--hours", type=float, default=HOURS, help=f"default {HOURS:g}, at most {MAX_HOURS:g}")
    r.add_argument("--check", action="store_true", help="only say what would be opened")
    a = p.parse_args(argv)
    if a.do == "list":
        for u in uses():
            state = "open" if u["live"] else "shut" if u["shut"] else "out of time, never shut"
            print(f"{u['id']}  {u['tier']}  {u['purpose']}  {u['at'][:10]}  {state}  "
                  + ", ".join(f"{c} read {n}x" for c, n in u["reads"].items()) + f"\n    {u['claim']}")
        return 0
    o = dict(entry=a.entry, tier=a.tier, corpora=a.corpus, claim=a.claim, approved=a.approved, purpose=a.purpose or CLAIMS[a.tier][0],
             dev_result=a.dev_result, why=a.why, hours=a.hours)
    try:
        check(**o)
        print(f"{a.entry} asks for {a.tier}, {o['purpose']}: {a.claim}\nPeople:", *_people(a.tier, a.corpus), "Used before:", sep="\n")
        before = [*speakers.history_lines(a.corpus, speakers.load_history()), *use_lines(a.corpus)]
        print(*(f"  {x}" for x in before or ["never"]), sep="\n", flush=True)
        if a.check:
            print("Nothing was opened.")
            return 0
        if not command:
            p.error("put the command to run after --")
        return run(command, **o)
    except Refused as e:
        print(f"Refused: {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
