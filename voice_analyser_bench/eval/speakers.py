"""How many speakers could answer a question, by tier, and how often they have been used.

    python -m voice_analyser_bench.eval.speakers                          # every corpus: who is in which tier
    ... speakers --corpus saarbruecken --by who age                       # one corpus, split another way
    ... speakers --who women --recording "read sentences" --need 4        # are there four women in each tier?
    ... speakers --who women --recording "read sentences" --effect 5 --speaker-sd 8 [--seed-sd 4 --seeds 3]
                                                                          # could they settle a 5 Hz difference?

It reads counts only (`speaker_counts.json`), holds no speaker ids and never opens a recording. Each cell there is a
number of people with the same corpus, tier, sex, age band and kind of voice, and whether we hold a recording of them.
A person is counted once, however many recordings or disorder groups they have. Two corpora could share a person without
saying so, so totals across corpora are upper limits.

Use before phase two is in `use_history.json`. It is history only: nothing that opens a tier reads it, and it uses other
field names so that it can't be mistaken for a log. Use since then comes from the ledger of openings (`openings`).

`build` remakes the counts from each corpus's own speaker list, after a change of tiers:

    python -m voice_analyser_bench.eval.speakers build --saarbruecken DIR --usc75 Subjects.xlsx --mdb vocal_singers.tsv

Saarbruecken's birth and recording dates are turned into an age band in memory and never written; its diagnosis notes
are never read.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree

from . import openings, tiers

COUNTS_FILE = Path(__file__).with_name("speaker_counts.json")
HISTORY_FILE = Path(__file__).with_name("use_history.json")
UNKNOWN = "not recorded"
AGES = ("under 18", "18-39", "40-59", "60+", "adult", UNKNOWN)  # "adult": the corpus says so, without an age
WHO = {("F", False): "women", ("M", False): "men", ("F", True): "girls", ("M", True): "boys"}

# What each corpus can be asked about. `recording`: what people did. `reference`: what an answer is compared with.
CORPORA = {
    "hillenbrand": {"recording": ("single words",), "reference": ("hand-checked formants",)},
    "ptdb_tug": {"recording": ("read sentences",), "reference": ("EGG", "f0")},
    "cmu_arctic": {"recording": ("read sentences",), "reference": ("EGG",)},
    "mir1k": {"recording": ("singing",), "reference": ("f0",)},
    "mdb_stem_synth": {"recording": ("singing",), "reference": ("f0",)},
    "saarbruecken": {"recording": ("sustained vowels", "one read sentence"), "reference": ("EGG",)},
    "mocha_timit": {"recording": ("read sentences",), "reference": ("EGG",)},
    "usc75": {"recording": ("speech in an MRI scanner",), "reference": ("MRI",)},
    "usc_timit": {"recording": ("speech in an MRI scanner",), "reference": ("MRI",)},
    "artspeech": {"recording": ("speech in an MRI scanner",), "reference": ("MRI",)},
}
NOT_PEOPLE = ("openglot", "birkholz2019")  # synthetic or physical models: no speakers to count

SAARBRUECKEN_GROUPS = {"Rekurrensparese": "paresis", "Funktionelle_Dysphonie": "functional dysphonia",
                       "Hypofunktionelle_Dysphonie": "hypofunctional dysphonia", "Phonasthenie": "phonasthenia",
                       "healthy": "healthy"}
# Our healthy.zip holds the overview's first 687 recordings by id; the four disorder zips are complete (D-095)
SAARBRUECKEN_HEALTHY_HELD = 687
# Corpora whose tiers are not in tiers.json. ArtSpeech has five women and five men, and its two dev speakers are one of
# each (D-069). USC-TIMIT's split is private by choice (D-124), so only its totals are here; we hold six of the ten.
ARCTIC = {"bdl": "M", "jmk": "M", "slt": "F"}
MOCHA = {"fsew0": "F", "msak0": "M", "maps0": "M"}


@dataclass(frozen=True)
class Cell:
    """`n` people alike in everything the counts record."""

    corpus: str
    tier: str
    sex: str  # F, M, "mixed" (several singers under one name) or UNKNOWN
    age: str
    voice: tuple[str, ...]  # "general" where the corpus doesn't record it; several for a person in two groups
    held: bool  # we have at least one recording of them
    n: int = 1

    @property
    def who(self) -> str:
        return WHO.get((self.sex, self.age == "under 18"), "several singers" if self.sex == "mixed" else UNKNOWN)

    @property
    def healthy(self) -> bool:
        return self.voice == ("healthy",)


# --- building -------------------------------------------------------------------------------------------------------

def age_band(years: float) -> str:
    return "under 18" if years < 18 else "18-39" if years < 40 else "40-59" if years < 60 else "60+"


def _years(birth: str, recorded: str) -> int:
    b, r = date.fromisoformat(birth), date.fromisoformat(recorded)
    return r.year - b.year - ((r.month, r.day) < (b.month, b.day))


def saarbruecken_people(overview: str | Path) -> dict[str, dict]:
    """Speaker id -> sex, age band at the first recording, voice groups, held. Needs the five overview lists."""
    seen: dict[str, dict] = {}
    for stem, voice in SAARBRUECKEN_GROUPS.items():
        with open(Path(overview) / f"{stem}.csv", encoding="utf-8-sig", newline="") as f:
            rows = sorted(csv.DictReader(f), key=lambda r: int(r["AufnahmeID"]))
        for i, r in enumerate(rows):
            p = seen.setdefault(r["SprecherID"], {"sex": set(), "years": [], "voice": [], "held": False})
            p["sex"].add({"w": "F", "m": "M"}[r["Geschlecht"]])
            p["years"].append(_years(r["Geburtsdatum"], r["AufnahmeDatum"]))
            if voice not in p["voice"]:
                p["voice"].append(voice)
            p["held"] |= voice != "healthy" or i < SAARBRUECKEN_HEALTHY_HELD
    return {k: {"sex": p["sex"].pop() if len(p["sex"]) == 1 else UNKNOWN, "age": age_band(min(p["years"])),
                "voice": tuple(p["voice"]), "held": p["held"]} for k, p in seen.items()}


def usc75_people(sheet: str | Path) -> dict[str, dict]:
    """Speaker id -> sex and age band, from columns A, B and D of the corpus's Subjects.xlsx (nothing else is kept)."""
    ns = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
    with zipfile.ZipFile(sheet) as z:
        shared = ["".join(t.text or "" for t in si.iter(ns + "t")) for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml"))]
        rows = list(ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml")).iter(ns + "row"))
    out = {}
    for row in rows[1:]:
        got = {}
        for c in row:
            v, col = c.find(ns + "v"), c.get("r").rstrip("0123456789")
            if v is not None and col in ("A", "B", "D"):
                got[col] = shared[int(v.text)] if c.get("t") == "s" else v.text
        if got.get("A"):
            out[got["A"]] = {"sex": got.get("B", UNKNOWN), "age": age_band(float(got["D"])) if got.get("D") else UNKNOWN}
    return out


def mdb_people(singers: str | Path) -> dict[str, dict]:
    """Artist -> sex, from the list `datasets.mdb_stem_synth.write_vocal_singers` makes."""
    with open(singers, encoding="utf-8", newline="") as f:
        return {r["artist"]: {"sex": r["sex"]} for r in csv.DictReader(f, delimiter="\t")}


def _letter_people(ids: Iterable[str]) -> dict[str, dict]:
    """Hillenbrand's and PTDB-TUG's ids start with the group."""
    groups = {"m": ("M", "adult"), "w": ("F", "adult"), "b": ("M", "under 18"), "g": ("F", "under 18"),
              "F": ("F", UNKNOWN), "M": ("M", UNKNOWN)}
    return {i: dict(zip(("sex", "age"), groups[i[0]])) for i in ids}


def build(people: dict[str, dict[str, dict]], assigned: dict[str, str] | None = None) -> list[Cell]:
    """Cells from `people` (corpus -> local id -> facts) and the tier file. Everyone in the tier file must be in their corpus's
    list and the reverse, except that corpora missing from `people` are an error too: a gap would read as "nobody"."""
    assigned = tiers.load() if assigned is None else assigned
    by_corpus: dict[str, dict[str, str]] = defaultdict(dict)
    for s, t in assigned.items():
        corpus, local = s.split(":", 1)
        by_corpus[corpus][local] = tiers.tier_of(s, assigned)
    cells: Counter[Cell] = Counter()
    for corpus, members in by_corpus.items():
        facts = people.get(corpus)
        if facts is None or set(facts) != set(members):
            missing, extra = len(set(members) - set(facts or ())), len(set(facts or ()) - set(members))
            raise ValueError(f"{corpus}: {missing} people in the tiers but not in its list, {extra} the other way")
        for local, tier in members.items():
            f = {"sex": UNKNOWN, "age": UNKNOWN, "voice": ("general",), "held": True} | facts[local]
            cells[Cell(corpus, tier, **f, n=0)] += 1
    return sorted((replace(c, n=n) for c, n in cells.items()), key=lambda c: (c.corpus, c.tier, c.sex, c.age, c.voice, c.held))


def fixed_cells() -> list[Cell]:
    """The corpora outside tiers.json."""
    def cell(corpus, tier, sex, n=1, held=True):
        return Cell(corpus, tier, sex, UNKNOWN, ("general",), held, n)

    return [*(cell("cmu_arctic", "dev", s, n) for s, n in sorted(Counter(ARCTIC.values()).items())),
            *(cell("mocha_timit", "lockbox", s, n) for s, n in sorted(Counter(MOCHA.values()).items())),
            *(cell("artspeech", "dev", s) for s in "FM"), *(cell("artspeech", "lockbox", s, 4) for s in "FM"),
            cell("usc_timit", "dev", UNKNOWN, 2), cell("usc_timit", "semi", UNKNOWN, 4), cell("usc_timit", "semi", UNKNOWN, 4, held=False)]


def save(cells: Iterable[Cell], path: str | Path = COUNTS_FILE) -> None:
    rows = [json.dumps({k: getattr(c, k) for k in ("corpus", "tier", "sex", "age", "voice", "held", "n")}) for c in cells]
    Path(path).write_text('{"about": "Numbers of people only; made by `python -m voice_analyser_bench.eval.speakers build`",\n "cells": [\n  '
                          + ",\n  ".join(rows) + "\n ]}\n", encoding="utf-8", newline="\n")


def load_cells(path: str | Path = COUNTS_FILE) -> list[Cell]:
    return [Cell(**{**c, "voice": tuple(c["voice"])}) for c in json.loads(Path(path).read_text(encoding="utf-8"))["cells"]]


def check(cells: Iterable[Cell], assigned: dict[str, str] | None = None) -> list[str]:
    """Where the counts disagree with the tier file (empty: they agree)."""
    assigned = tiers.load() if assigned is None else assigned
    want = Counter((s.split(":", 1)[0], tiers.tier_of(s, assigned)) for s in assigned)
    got: Counter[tuple[str, str]] = Counter()
    for c in cells:
        got[c.corpus, c.tier] += c.n
    corpora = {c for c, _ in want}
    got = Counter({k: n for k, n in got.items() if k[0] in corpora})
    return [f"{c} {t}: {got[c, t]} counted, {want[c, t]} in the tiers" for c, t in sorted(set(want) | set(got)) if got[c, t] != want[c, t]]


# --- asking ---------------------------------------------------------------------------------------------------------

def choose(cells: Iterable[Cell], corpus=(), who=(), age=(), voice=(), recording=(), reference=()) -> list[Cell]:
    """Cells that match every filter given. "healthy" means in no disorder group; a disorder matches anyone in that group."""
    def ok(c: Cell) -> bool:
        about = CORPORA[c.corpus]
        return ((not corpus or c.corpus in corpus) and (not who or c.who in who) and (not age or c.age in age)
                and (not voice or any(c.healthy if v == "healthy" else v in c.voice for v in voice))
                and (not recording or bool(set(recording) & set(about["recording"])))
                and (not reference or bool(set(reference) & set(about["reference"]))))
    return [c for c in cells if ok(c)]


def _facet(c: Cell, name: str) -> str:
    if name in ("recording", "reference"):
        return " + ".join(CORPORA[c.corpus][name])
    return " + ".join(c.voice) if name == "voice" else getattr(c, name)


def tally(cells: Iterable[Cell], by: Iterable[str]) -> dict[tuple[str, ...], dict[str, tuple[int, int]]]:
    """Group -> tier -> (people, people we hold a recording of)."""
    out: dict[tuple[str, ...], dict[str, list[int]]] = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for c in cells:
        got = out[tuple(_facet(c, b) for b in by)][c.tier]
        got[0] += c.n
        got[1] += c.n * c.held
    return {g: {t: (a, h) for t, (a, h) in d.items()} for g, d in out.items()}


def chance(n: int, effect: float, speaker_sd: float, seed_sd: float = 0.0, seeds: int = 1) -> float:
    """How often `n` speakers would show a real difference of `effect`: the chance that its two-sided 95 % t interval
    (n - 1 degrees of freedom) clears zero on the right side. `speaker_sd`: spread of the paired difference between speakers.
    `seed_sd`: spread of its mean between training runs, averaged over `seeds`; more speakers don't reduce it. Approximate:
    it treats the two as one normal error of known make-up."""
    if n < 2:
        return 0.0
    from scipy.stats import nct, t

    se = (speaker_sd ** 2 / n + seed_sd ** 2 / seeds) ** 0.5
    return 1.0 if se == 0 else float(nct.sf(t.ppf(0.975, n - 1), n - 1, abs(effect) / se))


def load_history(path: str | Path = HISTORY_FILE) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def history_lines(corpora: Iterable[str], history: dict) -> list[str]:
    """One line per corpus and tier beyond dev that has been read, for the corpora asked about."""
    lines = []
    for corpus in sorted(set(corpora)):
        uses = [u for u in history["uses"] if corpus in u["corpora"]]
        for where in sorted({u["where"] for u in uses}):
            claims = [u["decision"] for u in uses if u["where"] == where and u["purpose"] == "confirmation"]
            again = [u for u in uses if u["where"] == where and u["purpose"] != "confirmation"]
            lines.append(f"{corpus}, {where}: {len(claims)} claim{'s' * (len(claims) != 1)} checked ({', '.join(claims) or 'none'})"
                         + (f", read {len(again)} more time{'s' * (len(again) != 1)} ({', '.join(sorted({u['decision'] for u in again}))})" if again else ""))
        if corpus in history["seen_before_tiers"]["corpora"]:
            lines.append(f"{corpus}: everyone was scored before the tiers were drawn ({history['seen_before_tiers']['until']})")
    return lines


# --- the command ----------------------------------------------------------------------------------------------------

def _table(groups: dict, by: list[str], shown: list[str]) -> list[str]:
    rows = [[*by, *shown]]
    total = {t: [0, 0] for t in shown}
    for g, d in sorted(groups.items()):
        rows.append([*g, *(_count(*d.get(t, (0, 0))) for t in shown)])
        for t in shown:
            total[t] = [a + b for a, b in zip(total[t], d.get(t, (0, 0)))]
    rows.append(["total", *[""] * (len(by) - 1), *(_count(*total[t]) for t in shown)])
    w = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return ["  ".join(x.ljust(w[i]) if i < len(by) else x.rjust(w[i]) for i, x in enumerate(r)).rstrip() for r in rows]


def _count(people: int, held: int) -> str:
    return str(people) if held == people else f"{people} ({held} held)"


def report(args: argparse.Namespace, cells: list[Cell], history: dict, since: list[str]) -> list[str]:
    picked = choose(cells, args.corpus, args.who, args.age, args.voice, args.recording, args.reference)
    if not picked:
        return ["Nobody matches."]
    known = [*tiers.TIERS, *tiers.OFF_TIERS]
    shown = [t for t in known if t in tiers.TIERS or any(c.tier == t for c in picked)]
    shown += sorted({c.tier for c in picked} - set(known))
    lines = _table(tally(picked, args.by), args.by, shown)
    held = {t: sum(c.n for c in picked if c.tier == t and c.held) for t in tiers.TIERS}
    if args.need:
        lines += ["", f"At least {args.need} people with a recording we hold?"]
        lines += [f"  {t}: {'yes' if n >= args.need else 'no'}, {n}" for t, n in held.items()]
    if args.effect is not None:
        lines += ["", f"Chance of showing a real difference of {args.effect:g}, if it varies by {args.speaker_sd:g} between speakers"
                  + (f" and {args.seed_sd:g} between training runs ({args.seeds} averaged)" if args.seed_sd else "") + ":"]
        asked = [("those needed", args.need)] if args.need else []
        lines += [f"  {t}: {100 * chance(n, args.effect, args.speaker_sd, args.seed_sd, args.seeds):.0f} % with {n}" for t, n in [*held.items(), *asked]]
        if not args.seed_sd:
            lines.append("  Training runs differ too: without --seed-sd these are too hopeful for a retrained model.")
    corpora = {c.corpus for c in picked}
    lines += ["", "Used beyond dev before phase two (history, unlocks nothing):"]
    lines += [f"  {x}" for x in history_lines(corpora, history)] or ["  none recorded"]
    if since:
        lines += ["", "Used since (from the ledger of openings):"] + [f"  {x}" for x in since]
    if len(corpora) > 1:
        lines += ["", "Totals add corpora up. Two corpora could share a person without saying so."]
    return lines


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m voice_analyser_bench.eval.speakers", description="Count speakers by tier, and show how often they have been used. Reads counts only. `build` remakes them.")
    about = CORPORA.values()
    for name, choices in (("corpus", sorted(CORPORA)), ("who", ["women", "men", "girls", "boys", "several singers", UNKNOWN]), ("age", AGES),
                          ("voice", ["general", *SAARBRUECKEN_GROUPS.values()]), ("recording", sorted({r for c in about for r in c["recording"]})),
                          ("reference", sorted({r for c in about for r in c["reference"]}))):
        p.add_argument(f"--{name}", nargs="+", default=[], choices=choices, metavar=name.upper(), help="any of: " + ", ".join(choices))
    p.add_argument("--by", nargs="+", default=["corpus", "who"], choices=["corpus", "who", "age", "voice", "recording", "reference"], help="what to split the table by")
    p.add_argument("--need", type=int, help="ask whether each tier has this many people with a recording we hold")
    p.add_argument("--effect", type=float, help="the difference to settle; needs --speaker-sd, in the same unit")
    p.add_argument("--speaker-sd", type=float, help="how much that difference varies between speakers (standard deviation)")
    p.add_argument("--seed-sd", type=float, default=0.0, help="how much it varies between training runs")
    p.add_argument("--seeds", type=int, default=1, help="training runs averaged")
    return p


def build_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="python -m voice_analyser_bench.eval.speakers build")
    p.add_argument("--saarbruecken", required=True, help="folder with the five overview lists")
    p.add_argument("--usc75", required=True, help="Subjects.xlsx")
    p.add_argument("--mdb", required=True, help="vocal_singers.tsv")
    p.add_argument("--out", default=str(COUNTS_FILE))
    a = p.parse_args(argv)
    local: dict[str, list[str]] = defaultdict(list)
    for s in tiers.load():
        local[s.split(":", 1)[0]].append(s.split(":", 1)[1])
    people = {"saarbruecken": saarbruecken_people(a.saarbruecken), "usc75": usc75_people(a.usc75), "mdb_stem_synth": mdb_people(a.mdb),
              "hillenbrand": _letter_people(local["hillenbrand"]), "ptdb_tug": _letter_people(local["ptdb_tug"]),
              "mir1k": {i: {} for i in local["mir1k"]}}  # the corpus doesn't say which singer is which, and we don't guess from names
    cells = [*build(people), *fixed_cells()]
    wrong = check(cells)
    if wrong:
        print("\n".join(wrong), file=sys.stderr)
        return 1
    save(cells, a.out)
    print(f"{sum(c.n for c in cells)} people in {len(cells)} groups, agreeing with the tiers -> {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["build"]:
        return build_main(argv[1:])
    p = parser()
    args = p.parse_args(argv)
    if args.effect is not None and not args.speaker_sd:
        p.error("--effect needs --speaker-sd: how much the difference varies between speakers")
    if (args.need is not None and args.need < 1) or args.seeds < 1 or args.seed_sd < 0 or (args.speaker_sd or 0) < 0:
        p.error("--need and --seeds start at 1, and spreads can't be negative")
    cells = load_cells()
    wrong = check(cells)
    if wrong:
        print("The counts are out of date; run `build` again:\n  " + "\n  ".join(wrong), file=sys.stderr)
        return 1
    picked = choose(cells, args.corpus, args.who, args.age, args.voice, args.recording, args.reference)
    print("\n".join(report(args, cells, load_history(), openings.use_lines({c.corpus for c in picked}))))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
