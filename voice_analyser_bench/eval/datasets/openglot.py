"""OPENGLOT repositories II and III (Alku, Murtola, Malinen, Kuortti, Story, Airaksinen, Salmi, Vilkman & Geneid
2019, Speech Communication 107, 38-47; free for research use with citation; evaluation only, never redistributed).
Moved here by D-213 (voice-analyser) from the file lists nine of its scripts built their own way, and from
`openglot_sweeps.py`.

Not a gold set with frame labels: files with known resonances, read whole.

- Repository II: physically modelled vowels with source-tract interaction; male and female, four vowels, four f0s,
  three degrees of vocal-fold adduction (vocal-process separation: men 0.03 / 0.06 / 0.09 cm, women 0.05 / 0.07 /
  0.09 cm for small / medium / large; wider = breathier). Resonances: the paper's Table 2 (`FR_REP2`).
- Repository III: LF excitation played through a loudspeaker into 3D-printed vocal-tract replicas (no glottis, so
  no source-tract coupling); f0 100-360 Hz in 10 Hz steps. Resonances: digitised from each replica's measured sweep
  plot (`sweep_resonances`, needs pypdf). The radiated pressure is the second channel, against the readme (which
  says the first).

    root/RepositoryII_female/Female_AE_175Hz_large.wav ...   root/RepositoryIII/Male_A/Male_A_120Hz.wav ...
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

CORPUS = "openglot"
LICENCE = "free for research use with citation (OPENGLOT project page); evaluation only"
FR_REP2 = {  # Table 2: calculated resonances fR1-fR4 (Hz)
    "Male": {"a": (752, 1095, 2616, 3169), "i": (340, 2237, 2439, 3668), "u": (367, 1180, 2395, 3945),
             "ae": (693, 1521, 2435, 3252)},
    "Female": {"a": (848, 1210, 2923, 3637), "i": (379, 2634, 4256, 5395), "u": (420, 1264, 2714, 4532),
               "ae": (795, 1700, 2692, 3740)}}
ADDUCTION_CM = {"Male": {"small": 0.03, "medium": 0.06, "large": 0.09},
                "Female": {"small": 0.05, "medium": 0.07, "large": 0.09}}
_REP2 = re.compile(r"(Male|Female)_([A-Za-z]+)_(\d+)Hz_(small|medium|large)$")
_REP3 = re.compile(r"(Male|Female)_([A-Za-z]+)_(\d+)Hz$")


@dataclass(frozen=True)
class File:
    path: Path
    repository: str  # "II" or "III"
    sex: str  # "Male" / "Female"
    vowel: str  # lower case
    f0: int  # Hz
    gap: str | None = None  # repository II: small / medium / large
    replica: str | None = None  # repository III: e.g. "Male_A"

    @property
    def adduction_cm(self) -> float | None:
        return ADDUCTION_CM[self.sex][self.gap] if self.gap else None

    @property
    def resonances(self) -> tuple[int, ...] | None:
        """Repository II's calculated resonances (Hz); None for III (see `sweep_resonances`)."""
        return FR_REP2[self.sex].get(self.vowel) if self.repository == "II" else None


def scan(root: str | Path, repository: str | None = None) -> list[File]:
    """Every file of repositories II and III (or one of them), in sorted path order (as the scripts read them)."""
    root = Path(root)
    out = []
    if repository in (None, "II"):
        for f in sorted(root.glob("RepositoryII_*/**/*.wav")):
            if m := _REP2.match(f.stem):
                out.append(File(f, "II", m.group(1), m.group(2).lower(), int(m.group(3)), gap=m.group(4)))
    if repository in (None, "III"):
        for f in sorted((root / "RepositoryIII").glob("*/*Hz.wav")):
            if m := _REP3.match(f.stem):
                out.append(File(f, "III", m.group(1), m.group(2).lower(), int(m.group(3)),
                                replica=f"{m.group(1)}_{m.group(2)}"))
    return out


def read(f: File, sr: int = 16000, peak: float = 0.5) -> np.ndarray:
    """The radiated pressure (II: the first channel; III: the second), resampled to `sr`, scaled to `peak`."""
    import soundfile as sf
    from scipy.signal import resample_poly

    x, fsr = sf.read(f.path)
    if x.ndim == 2:
        x = x[:, 1] if f.repository == "III" else x[:, 0]
    x = resample_poly(x, sr, fsr).astype(np.float32)
    return peak * x / (np.abs(x).max() + 1e-12)


def _paths(data: str) -> list[list[tuple[float, float]]]:
    out, cur = [], []
    for tok in re.finditer(r"([-\d.]+)\s+([-\d.]+)\s+(m|l)\b|(\bS\b|\bf\b|\bn\b)", data):
        if tok.group(3):
            if tok.group(3) == "m" and cur:
                out.append(cur)
                cur = []
            cur.append((float(tok.group(1)), float(tok.group(2))))
        elif cur:
            out.append(cur)
            cur = []
    return out


def sweep_resonances(root: str | Path, max_hz: float = 5000.0, prominence_db: float = 3.0,
                     log=None) -> dict[str, list[int]]:
    """Repository III replicas' resonances (Hz), digitised from the vector sweep plots (`*_sweep.pdf`: average
    amplitude response, 80-7350 Hz, log frequency axis). The curve's end points give the frequency axis; the dB axis
    comes from the horizontal grid lines (0 to -50 dB in 10 dB steps). Peaks with at least 3 dB prominence below 5 kHz.
    {replica: [peak Hz, ...]}."""
    from pypdf import PdfReader
    from scipy.signal import find_peaks

    res = {}
    for pdf in sorted((Path(root) / "RepositoryIII").glob("*/*_sweep.pdf")):
        ps = _paths(PdfReader(pdf).pages[0].get_contents().get_data().decode("latin-1"))
        curve = np.array(max(ps, key=len))
        x, y = curve[:, 0], curve[:, 1]
        lf = np.log10(80.0) + (x - x[0]) / (x[-1] - x[0]) * (np.log10(7350.0) - np.log10(80.0))
        horiz = sorted({round(p[0][1], 2) for p in ps
                        if len(p) == 2 and abs(p[0][1] - p[1][1]) < 1e-3 and abs(p[0][0] - p[1][0]) > 20})
        if len(horiz) >= 2:
            db = -(y - horiz[0]) / np.median(np.diff(horiz)) * 10.0
        else:
            db = -(y - y.min()) / (y.max() - y.min()) * 50.0
        grid = np.logspace(np.log10(80), np.log10(7350), 4000)
        dbg = np.interp(np.log10(grid), lf, db)
        pk, _ = find_peaks(dbg, prominence=prominence_db)
        res[pdf.parent.name] = [round(float(grid[i])) for i in pk if grid[i] < max_hz]
        if log:
            log(f"{pdf.parent.name:10s} peaks: {res[pdf.parent.name]}")
    return res


if __name__ == "__main__":
    import json
    import sys

    if len(sys.argv) != 3:
        raise SystemExit("python -m voice_analyser_bench.eval.datasets.openglot ROOT OUT.json   (repository III's resonances)")
    json.dump(sweep_resonances(sys.argv[1], log=print), open(sys.argv[2], "w"), indent=1)
