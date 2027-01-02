# voice-analyser-bench

An evaluation suite for voice analysers that estimate f0, voicing, and formants F1-F4 with bandwidths. It covers:
- **Gold sets and tiers**: loaders for Hillenbrand, PTDB-TUG, MIR-1K, MDB-stem-synth, CMU ARCTIC and others, with a
  fixed speaker split into tiers. *dev* decides, *semi-private* confirms (one claim at a time), and the *lockbox* opens only
  at milestone acceptance (`voice_analyser_bench/eval/tiers.json`, fixed once written). The code enforces this: see
  [Tiers beyond dev](#tiers-beyond-dev).
- **Metrics**: detection rate within tolerance, MAE and raw pitch accuracy, with paired speaker bootstraps.
- **References**: closed-phase formant references from EGG, and QCP.
- **Probes**: an invariance and equivariance probe suite. It resynthesises clips with one factor changed (f0, tract
  length, voice quality, channel, timing, reversal, scale, and more) and measures what the analyser's outputs do.
- **Baselines**: Praat (defaults, a ceiling sweep, FastTrack), TVLP, CREPE and others.

It was split from voice-analyser at its `m3-accept` tag (commit `8f8bb83`; decision D-164 in that repo's
`docs/decisions.md`), with the history of the moved files kept. Commit messages before the split refer to that decision log
(D-xxx). That repo is private since 2027-01-01. Synthesis comes from
[voice-analyser-synth](https://github.com/hannahsq/voice-analyser-synth).

## No data here

The repository holds code and manifests only. Each corpus is fetched from its original source (`voice_analyser_bench.data.download`)
into a data root you choose (`configs/default.yaml`, `data.root`), under that corpus's own licence. Several gold sets are
for research use only.

## Tiers beyond dev

dev is always open. Semi-private and lockbox speakers are opened for one claim, named corpora and one job, and shut when the
job ends, however it ends:

    python -m voice_analyser_bench.eval.openings run --entry D-412 --tier semi --corpus ptdb_tug hillenbrand \
        --claim "..." --dev-result "..." --approved "who said yes, and when" -- bash chain.sh

Add `--check` to see who would be opened and how often they have been used, without opening anything. `openings list` shows
every opening and how often each was read.

- **Before:** the entry must have a use of that tier in the decision log: a line of `docs/decisions.jsonl` (or `VA_TIER_LOG`) with
  `{"entry_id": "D-412", "tier": "semi-private", "reason": "..."}`. For the lockbox the reason names the milestone (`M4`).
- **The key:** only the job gets it. An entry named in the environment opens nothing, and neither does an earlier opening.
- **Once:** an entry opens a tier for its claim once. Later openings are a `rerun` or a `reproduction`, with a reason, for the same
  corpora or fewer.
- **The ledger:** openings, reads and closings go to `docs/tier_openings.jsonl` (or `VA_TIER_LEDGER`); commit it with the results. Make
  an empty one to begin with. Reading stored predictions counts as a read.
- **Where it's checked:** `tiers.unlock`, `filter_rows` and `pick`, before stored predictions are read, and again for each recording
  in `datasets.load_audio`. Code that opens files its own way should call `tiers.guard(speaker_id)`.

Speakers marked `reserve`, `excluded` or `fitting` are always refused. The fitting group is a few speakers kept for fitting settings on:
`tiers.fitting_group` names them, nothing is scored on them, and they never train a model. This stops mistakes and leaves a trail. It can't stop someone who
opens the files themselves, and it takes `--approved` at its word.

**Changed in 2.0:** a logged use alone (`VA_TIER_USE`) no longer opens anything, `tiers.unlock` takes the corpora instead of
`use=`, and a report asked for no particular tier reads dev only. Work that relies on the old lock should stay on 1.0.2, where a
missing formant still counts as an error of 0 in the acceptance scorer.

## How many speakers are there?

Before planning a test, ask whether there are enough people for it:

    python -m voice_analyser_bench.eval.speakers                                            # everyone, by corpus and tier
    python -m voice_analyser_bench.eval.speakers --who women --recording "read sentences" --need 4
    python -m voice_analyser_bench.eval.speakers --who women --recording "read sentences" --effect 5 --speaker-sd 8 --seed-sd 4 --seeds 3

Filters are corpus, who (women, men, girls, boys), age band, kind of voice, kind of recording and reference; `--by` splits the
table another way. "Held" counts people with a recording we have. `--effect` gives the chance that the people there are would
show a difference of that size. The command also says how often each corpus's speakers beyond dev have been read. It reads
`speaker_counts.json`, which holds numbers of people and no ids, and stops if that disagrees with the tiers; the module's
docstring says how to remake it. Earlier uses come from `use_history.json`, which never unlocks anything.

## Scoring a model

Models are scored through an adapter: a module with `load(checkpoint, device)` and `analyse(model, audio, device, ...)`
(see `voice_analyser_bench/model.py`), named by `VOICE_ANALYSER_BENCH_ADAPTER`. For example:

    VOICE_ANALYSER_BENCH_ADAPTER=vocal_analysis.bench_adapter python -m voice_analyser_bench.eval.probes.run score shift <checkpoint>

An adapter may also set `DEFAULT_WINDOW`, `load_with_info`, `version_tag` and `describe`, which go into cache keys and
report descriptions (`voice_analyser_bench/model.py`). `voice_analyser_bench.eval.model_eval` scores a checkpoint on the gold sets and the
synthetic hard-case suite.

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
