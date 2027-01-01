"""MDB-stem-synth: f0 labels exact by resynthesis (Salamon et al. 2017).

Layout (ASSUMPTION, from the corpus README):
    <root>/audio_stems/<Artist>_<Track>_STEM_<nn>.RESYN.wav
    <root>/annotation_stems/<same stem>.csv      rows "time,f0" (0 = unvoiced)

The corpus contains instrument stems as well as voice. Only stems listed in
<root>/vocal_stems.txt (one stem name per line, built from the MedleyDB
metadata) are used; without that file every stem is included and a warning
is logged in the manifest step (D-005).
The singer is not identified, so speaker_id = artist (conservative for leakage).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from ...data.manifest import ManifestRow, audio_info, speaker_key
from . import GoldItem

CORPUS = "mdb_stem_synth"
LICENCE = "CC-BY-NC-4.0"
VOCAL_LIST = "vocal_stems.txt"


def _stem(wav: Path) -> str:
    return wav.name.removesuffix(".wav")


def vocal_allowlist(root: Path) -> set[str] | None:
    p = root / VOCAL_LIST
    if not p.exists():
        return None
    return {line.strip().removesuffix(".wav") for line in p.read_text(encoding="utf-8").splitlines() if line.strip()}


METADATA_URL = "https://raw.githubusercontent.com/marl/medleydb/{commit}/medleydb/data/Metadata/{track}_METADATA.yaml"
MEDLEYDB_COMMIT = "537bb7bad0601fc58e4fff8404f71658b86ef60e"
SINGING_INSTRUMENTS = {"male singer", "female singer", "vocalists", "choir"}


def _track_instruments(track: str) -> dict[str, str]:
    """Stem -> instrument, from MedleyDB's metadata for one track."""
    import urllib.request

    import yaml

    with urllib.request.urlopen(METADATA_URL.format(commit=MEDLEYDB_COMMIT, track=track), timeout=60) as resp:
        meta = yaml.safe_load(resp.read())
    return {Path(s["filename"]).stem + ".RESYN": s.get("instrument", "") for s in (meta.get("stems") or {}).values()}


def write_vocal_allowlist(root: str | Path, log=print) -> Path:
    """Build vocal_stems.txt from the MedleyDB per-track metadata (instrument per stem)."""
    root = Path(root)
    stems = sorted(_stem(w) for w in (root / "audio_stems").glob("*.wav") if not w.name.startswith("._"))
    tracks = sorted({s.split("_STEM_")[0] for s in stems})
    keep, instruments = [], {}
    for track in tracks:
        instruments.update(_track_instruments(track))
    for stem in stems:
        inst = instruments.get(stem)
        if inst is None:
            log(f"  {stem}: not in MedleyDB metadata, excluded")
        elif inst in SINGING_INSTRUMENTS:
            keep.append(stem)
    out = root / VOCAL_LIST
    out.write_text("".join(f"{s}\n" for s in keep), encoding="utf-8")
    log(f"[{CORPUS}] {len(keep)} of {len(stems)} stems are singing voice -> {out}")
    return out


VOCAL_SINGERS = "vocal_singers.tsv"


def singer_sex(instruments: Iterable[str]) -> str:
    """F or M as MedleyDB labels an artist's singing stems; "mixed" with both, "not recorded" with neither."""
    found = {{"female singer": "F", "male singer": "M"}.get(i) for i in instruments} - {None}
    return found.pop() if len(found) == 1 else "mixed" if found else "not recorded"


def write_vocal_singers(root: str | Path, tracks_of=_track_instruments) -> Path:
    """Build vocal_singers.tsv (artist, sex) for the speaker counts. Needs vocal_stems.txt; reads no audio."""
    root = Path(root)
    found: dict[str, set[str]] = {}
    stems = vocal_allowlist(root)
    if stems is None:
        raise FileNotFoundError(f"{root / VOCAL_LIST}: run write_vocal_allowlist first")
    for track in sorted({s.split("_STEM_")[0] for s in stems}):
        found.setdefault(track.split("_")[0], set()).update(i for s, i in tracks_of(track).items() if s in stems)
    out = root / VOCAL_SINGERS
    out.write_text("artist\tsex\n" + "".join(f"{a}\t{singer_sex(i)}\n" for a, i in sorted(found.items())), encoding="utf-8")
    return out


def scan(root: str | Path) -> list[ManifestRow]:
    root = Path(root)
    allow = vocal_allowlist(root)
    rows = []
    for wav in sorted(w for w in (root / "audio_stems").glob("*.wav") if not w.name.startswith("._")):
        stem = _stem(wav)
        if allow is not None and stem not in allow:
            continue
        if not (root / "annotation_stems" / f"{stem}.csv").exists():
            continue
        sr, dur = audio_info(wav)
        artist = stem.split("_")[0]
        rows.append(ManifestRow(wav.relative_to(root).as_posix(), CORPUS, speaker_key(CORPUS, artist), "gold", sr, round(dur, 4), LICENCE))
    return rows


def load(root: str | Path, row: ManifestRow) -> GoldItem:
    root = Path(root)
    data = np.loadtxt(root / "annotation_stems" / f"{_stem(Path(row.path))}.csv", delimiter=",", ndmin=2)
    return GoldItem(audio_path=root / row.path, speaker_id=row.speaker_id, times=data[:, 0], f0=data[:, 1])
