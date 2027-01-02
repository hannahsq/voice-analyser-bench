"""Evaluation tiers (decisions D-024): which gold speakers may inform which decisions.

- dev: used for every comparison and decision.
- semi: semi-private. Confirms a decision made on dev ("does it replicate?"), never makes one; each use is logged in
  docs/decisions.md.
- lockbox: opened only at milestone acceptance, with the rule set beforehand; each opening is logged.
- reserve / excluded (OFF_TIERS): in the file, never allowed by `filter_rows`.
- fitting (D-370; also in OFF_TIERS): a few speakers moved out of dev for fitting settings on (`fitting_group`). Never scored on,
  and never fed to a model. tiers.json's "moves" says who moved, and when.

The lock (`unlock`): anything beyond dev needs an opening made for one claim, its corpora and one job (`openings`).

Gold sets used before 2026-10-11 are split 60 / 40 (dev / semi) by speaker, balanced within groups (Hillenbrand:
men, women, boys, girls; PTDB-TUG: women, men). Corpora too small to split by speaker, or used as analysis tools
(ARCTIC, OPENGLOT, Birkholz 2019), are dev only. Sets not yet looked at go to the lockbox, or are split semi / lockbox
when large enough. The assignment is written once (`va tiers`) to tiers.json next to this file and committed, so it
never changes silently.
"""

from __future__ import annotations

import json
import os
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from ..data.manifest import ManifestRow
from .openings import USE_ENV  # noqa: F401  (names the opening a job runs in)

TIERS = ("dev", "semi", "lockbox")
# Values tiers.json may hold that no evaluation ever reads (D-095): "reserve", drawn and unopened, kept for a later
# decision (training or evaluation) without a re-draw; "excluded", out of every tier (Saarbruecken's under-18s); "fitting",
# for fitting settings only (D-370)
OFF_TIERS = ("reserve", "excluded", "fitting")
TIER_FILE = Path(__file__).with_name("tiers.json")
LOG_ENV, DEFAULT_LOG = "VA_TIER_LOG", "docs/decisions.jsonl"
LOGGED_AS = {"semi-private": "semi"}  # the log's name for a tier -> ours
MILESTONE = re.compile(r"\bM\d+\b")
DEV_FRAC = 0.6
SEED = 20261011
DEV_ONLY = ("cmu_arctic", "openglot", "birkholz2019")  # too few speakers to split, or analysis tools
LOCKBOX = ("mocha_timit", "artspeech")  # not yet looked at, too small to split (artspeech: D-069)
# Single speakers kept in the lockbox whatever their corpus's split (D-125, swapping D-035 and D-066): the USC
# 75-speaker MRI set's 25 speakers in vtl-mri's evaluation set (V-012's split: seeded, stratified by sex, fixed before
# any of them was labelled or measured), test-only there, so their MRI reference is held out
LOCKBOX_SPEAKERS = frozenset(f"usc75:sub{n:03d}" for n in (2, 3, 4, 5, 7, 20, 21, 25, 27, 31, 32, 35, 36, 38, 41, 45, 46,
                                                           48, 49, 50, 53, 62, 69, 73, 75))
# Semi-private (D-125): the 16 speakers with hand-drawn contours in 75-Speaker Annot-16, densely hand-labelled; in
# vtl-mri's training folds, with out-of-fold predictions. The other 34, sparsely labelled, are dev (D-066).
USC75_SEMI = frozenset(f"usc75:sub{n:03d}" for n in (9, 13, 22, 23, 28, 30, 34, 43, 47, 61, 64, 68, 70, 71, 72, 74))
# ArtSpeech's two speakers whose images vtl-mri trains on (its V-023), dev here (D-069 amendment 1): their MRI reference
# is in-sample, so they serve method building on dev and the held-out eight keep the lockbox pessimistic
ARTSPEECH_DEV = frozenset(("artspeech:P1", "artspeech:P7"))


def _group(speaker_id: str) -> str:
    corpus, local = speaker_id.split(":", 1)
    if corpus == "hillenbrand":
        return local[0]  # b, g, m, w
    if corpus == "ptdb_tug":
        return local[0]  # F, M
    return ""


def assign(speakers: Iterable[str], dev_frac: float = DEV_FRAC, seed: int = SEED) -> dict[str, str]:
    """Gold speakers -> tier. Within each corpus and group, a seeded shuffle; the first round(dev_frac * n) are dev,
    the rest semi. DEV_ONLY corpora are all dev, LOCKBOX corpora and LOCKBOX_SPEAKERS all lockbox (except ARTSPEECH_DEV); the USC set's
    other speakers follow USC75_SEMI."""
    groups: dict[tuple[str, str], list[str]] = defaultdict(list)
    out: dict[str, str] = {}
    for s in sorted(set(speakers)):
        if s in LOCKBOX_SPEAKERS:
            out[s] = "lockbox"
            continue
        if s in ARTSPEECH_DEV:
            out[s] = "dev"
            continue
        if s.startswith("usc75:"):
            out[s] = "semi" if s in USC75_SEMI else "dev"
            continue
        groups[(s.split(":", 1)[0], _group(s))].append(s)
    for (corpus, grp), members in sorted(groups.items()):
        if corpus in DEV_ONLY or corpus in LOCKBOX:
            out.update({s: "dev" if corpus in DEV_ONLY else "lockbox" for s in members})
            continue
        rng = random.Random(f"{seed}:{corpus}:{grp}")
        shuffled = members[:]
        rng.shuffle(shuffled)
        n_dev = round(dev_frac * len(shuffled))
        out.update({s: ("dev" if i < n_dev else "semi") for i, s in enumerate(shuffled)})
    return out


def load(path: str | Path = TIER_FILE) -> dict[str, str]:
    return json.loads(Path(path).read_text(encoding="utf-8"))["speakers"]


def tier_of(speaker_id: str, tiers: dict[str, str] | None = None) -> str:
    """A gold speaker's tier. Corpora missing from the file are an error, except DEV_ONLY and LOCKBOX corpora;
    LOCKBOX_SPEAKERS are lockbox and ARTSPEECH_DEV dev whatever the file says."""
    tiers = load() if tiers is None else tiers
    if speaker_id in LOCKBOX_SPEAKERS:
        return "lockbox"
    if speaker_id in ARTSPEECH_DEV:
        return "dev"
    if speaker_id in tiers:
        return tiers[speaker_id]
    corpus = speaker_id.split(":", 1)[0]
    if corpus in DEV_ONLY:
        return "dev"
    if corpus in LOCKBOX:
        return "lockbox"
    raise KeyError(f"{speaker_id}: no tier assigned; run `va tiers` and commit tiers.json")



class TierLocked(PermissionError):
    """Speakers outside dev were asked for without an opening that covers them."""


def logged_uses(log: str | Path | None = None) -> list[tuple[str, str, str]]:
    """(entry id, tier, reason) of every logged tier use. It opens nothing; `openings.check` wants one before an opening. The JSON lines of `log` (default: $VA_TIER_LOG, else
    docs/decisions.jsonl under the working directory) that have an "entry_id" and a "tier". No file: none."""
    path = Path(log or os.environ.get(LOG_ENV) or DEFAULT_LOG)
    if not path.is_file():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if '"tier"' not in line:
                continue
            d = json.loads(line)
            if d.get("entry_id") and d.get("tier"):
                out.append((str(d["entry_id"]), LOGGED_AS.get(d["tier"], d["tier"]), str(d.get("reason") or "")))
    return out


def unlock(allowed: Iterable[str], corpora: Iterable[str] = ()) -> set[str]:
    """The tiers in `allowed`, if this process may read them in every one of `corpora`; raises otherwise.

    dev is always open. Semi-private and the lockbox need an opening that covers each corpus (`openings`), and the read is
    written down. Reserved and excluded speakers can't be asked for. Call it before stored predictions are read too."""
    from .openings import permit

    allowed, corpora = set(allowed), set(corpora)
    if allowed & set(OFF_TIERS):
        raise TierLocked(f"{sorted(allowed & set(OFF_TIERS))}: never read by any evaluation")
    unknown = allowed - set(TIERS)
    if unknown:
        raise ValueError(f"unknown tiers {sorted(unknown)}; expected some of {TIERS}")
    for tier in sorted(allowed - {"dev"}):
        permit(tier, corpora)
    return allowed


def guard(speaker_id: str) -> None:
    """Raises unless this gold speaker may be read now. `datasets.load_audio` asks it for every recording, so a script that
    chose its speakers some other way is stopped here."""
    unlock((tier_of(speaker_id),), (speaker_id.split(":", 1)[0],))


def _choose(speakers: Iterable[str], allowed: Iterable[str], tiers: dict[str, str] | None) -> set[str]:
    """The gold speakers in an allowed tier, each tier unlocked for the corpora it would be read in."""
    allowed = unlock(set(allowed) & {"dev"}) | (set(allowed) - {"dev"})
    tiers = load() if tiers is None else tiers
    found = {s: tier_of(s, tiers) for s in set(speakers)}
    for tier in sorted(allowed - {"dev"}):
        unlock((tier,), {s.split(":", 1)[0] for s, t in found.items() if t == tier})
    return {s for s, t in found.items() if t in allowed}


def pick(corpus: str, ids: Iterable[str], allowed: Iterable[str] = ("dev",), tiers: dict[str, str] | None = None) -> list[str]:
    """The ids of `corpus`'s speakers in an allowed tier, in order: for sets without a manifest (MRI folders, archives).
    An id with no tier is an error."""
    ids = list(ids)
    kept = _choose((f"{corpus}:{i}" for i in ids), allowed, tiers)
    return [i for i in ids if f"{corpus}:{i}" in kept]


def fitting_group(corpus: str, ids: Iterable[str], tiers: dict[str, str] | None = None) -> list[str]:
    """The ids of `corpus`'s speakers in the fitting group, in order, for scripts that fit settings. Nothing is scored on them,
    and they never train a model. Results on the corpus's other speakers should say that its room and microphone were seen."""
    tiers = load() if tiers is None else tiers
    return [i for i in ids if tier_of(f"{corpus}:{i}", tiers) == "fitting"]


def filter_rows(rows: Iterable[ManifestRow], allowed: Iterable[str] = ("dev",), tiers: dict[str, str] | None = None) -> list[ManifestRow]:
    """Gold rows whose speaker is in an allowed tier; non-gold rows (training pools) pass unchanged. Tiers beyond dev need
    an opening that covers those speakers' corpora (`unlock`)."""
    rows = list(rows)
    kept = _choose((r.speaker_id for r in rows if r.split == "gold"), allowed, tiers)
    return [r for r in rows if r.split != "gold" or r.speaker_id in kept]


def write(rows: Iterable[ManifestRow], path: str | Path = TIER_FILE) -> dict[str, str]:
    speakers = assign(r.speaker_id for r in rows if r.split == "gold")
    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for s, t in speakers.items():
        counts[s.split(":", 1)[0]][t] += 1
    Path(path).write_text(json.dumps({"seed": SEED, "dev_frac": DEV_FRAC, "counts": counts, "speakers": dict(sorted(speakers.items()))},
                                     indent=1) + "\n", encoding="utf-8")
    return speakers
