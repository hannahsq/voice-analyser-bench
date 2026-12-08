# voice-analyser-bench

An evaluation suite for voice analysers that estimate f0, voicing, and formants F1-F4 with bandwidths. It covers:
- **Gold sets and tiers**: loaders for Hillenbrand, PTDB-TUG, MIR-1K, MDB-stem-synth, CMU ARCTIC and others, with a
  fixed speaker split into tiers. *dev* decides, *semi-private* confirms (each use logged), and the *lockbox* opens only
  at milestone acceptance (`voice_analyser_bench/eval/tiers.json`, fixed once written).
- **Metrics**: detection rate within tolerance, MAE and raw pitch accuracy, with paired speaker bootstraps.
- **References**: closed-phase formant references from EGG, and QCP.
- **Probes**: an invariance and equivariance probe suite. It resynthesises clips with one factor changed (f0, tract
  length, voice quality, channel, timing, reversal, scale, and more) and measures what the analyser's outputs do.
- **Baselines**: Praat (defaults, a ceiling sweep, FastTrack), TVLP, CREPE and others.

It was split from [voice-analyser](https://github.com/hannahsq/voice-analyser) at its `m3-accept` tag (commit `8f8bb83`;
decision D-164 in that repo's `docs/decisions.md`), with the history of the moved files kept. Commit messages before the
split refer to that decision log (D-xxx). Synthesis comes from
[voice-analyser-synth](https://github.com/hannahsq/voice-analyser-synth).

## No data here

The repository holds code and manifests only. Each corpus is fetched from its original source (`voice_analyser_bench.data.download`)
into a data root you choose (`configs/default.yaml`, `data.root`), under that corpus's own licence. Several gold sets are
for research use only.

## Scoring a model

Models are scored through an adapter: a module with `load(checkpoint, device)` and `analyse(model, audio, device, ...)`
(see `voice_analyser_bench/model.py`), named by `VOICE_ANALYSER_BENCH_ADAPTER`. For example:

    VOICE_ANALYSER_BENCH_ADAPTER=vocal_analysis.bench_adapter python -m voice_analyser_bench.eval.probes.run score shift <checkpoint>

An adapter may also set `DEFAULT_WINDOW`, `load_with_info`, `version_tag` and `describe`, which go into cache keys and
report descriptions (`voice_analyser_bench/model.py`). `voice_analyser_bench.eval.model_eval` scores a checkpoint on the gold sets and the
synthetic hard-case suite.

## Comparing models, closed phase, and what a model is fit for

Added in 1.1 (voice-analyser's D-213), from evaluation scripts every model comparison there used:

- `python -m voice_analyser_bench.eval.paired CACHE A=CKPT B=CKPT`: two models on Hillenbrand formants and PTDB-TUG
  f0 accuracy, B minus A, with paired speaker bootstrap intervals; `read_paired` reads a report back.
- `python -m voice_analyser_bench.eval.cp_frames build | add | report`: closed-phase reference frames on PTDB-TUG and
  CMU ARCTIC (from the laryngograph), a model's F1-F3 at those frames, and bias tables by sex, voice and F1 range.
- Three more probes beside D-050's (`render`, `score NAME CKPT`, `measures NAME`):
  `eval.probes.vowelplane` (formant tracking across the whole vowel plane at 100-400 Hz f0, moving, reverberant and
  after a change of voice), `eval.probes.length_f0` (does a tract-length reading follow pitch or the vowel?) and
  `eval.probes.noise_gaps` (are long noise-only stretches called sonorant?).
- `python -m voice_analyser_bench.profile MODEL`: a suitability profile. Probe and real-voice results are grouped by
  use: tract length, formants at high f0, long or messy recordings, phone or codec audio, breathy or atypical voices.
  It is descriptive, with no pass or fail. The probes are rendered with voice-analyser-synth, so models trained on
  those synthesisers have a home advantage on them; the real-voice rows are the check.
- Loaders for two evaluation-only sets, OPENGLOT (repositories II and III; the replicas' resonances from their sweep
  plots, with the `openglot` extra) and Birkholz et al. 2019's supplementary audio; the closed-phase reference's own
  bias on renders with known resonances (`eval.cp_reference`); inference speed (`eval.speed`).

Each reproduces the voice-analyser script it came from: reports line for line, renders bit for bit, and model outputs
to about one part in a million on the CPU.

## Milestone acceptance

`python -m voice_analyser_bench.accept SPEC <command>` compares a candidate's seed mean with a baseline's: the gold sets with
paired speaker bootstraps (dev decides; semi-private confirms), the closed-phase F1 bias, the hard-case suite and the
probe tally against the probes' thresholds (`voice_analyser_bench/eval/probes/thresholds.json`). The spec is a JSON file that
names the models, checkpoints and directories; the module's docstring gives its format and the commands. The rule is
the one voice-analyser's M3 was accepted under (D-163).

Version 1.0's test was that it reproduces that decision's reports. Each printed number must agree to 3 significant
figures, or within one unit of its last printed decimal where that is coarser, and every pass and fail must be identical.
Exact equality isn't promised, because GPU inference isn't bit-reproducible from run to run. In that gate, one number
differed: a bootstrap bound printed -2.27 against -2.26 (voice-analyser's D-164, amendment 3). The gate ran at
`v1.0.0rc1`; 1.0.0 differs from it only by the package's rename from voice-bench.

## Install and test

    git submodule update --init      # TVLP baseline (voice-dataset-labeler)
    pip install -e ".[dev,baselines,probes]"
    python -m pytest -q

torch is not a dependency of the package: install it from the index that suits your machine.

To work on voice-analyser-synth from a local clone as well, install it after the bench. The bench pins the synth to its
git tag, and pip won't accept a local copy in its place in the same command (`pip install -e ../voice-analyser-synth -e .`
fails with ResolutionImpossible). Installed afterwards, the editable copy replaces the tagged one:

    pip install -e ".[dev,baselines,probes]"
    pip install -e ../voice-analyser-synth

## Licence

MIT (`LICENSE`). The corpora keep their own licences.
