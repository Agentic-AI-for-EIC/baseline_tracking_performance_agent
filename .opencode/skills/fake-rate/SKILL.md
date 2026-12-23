---
name: fake-rate
description: >-
  Compute ePIC craterlake fake-track rate — fraction of reconstructed
  CentralCKFTracks with no strict-majority truth match (best association weight <= 0.5), binned in the
  track's OWN reconstructed p (log) and eta (0.5 bins) — deliberately no
  species axis (a fake track has no true species) — then compared between the
  clean (Type 1) and +background (Type 2, bkg26071) datasets. Use when asked
  about fake tracks, ghost/background track rates, or reconstruction
  combinatorics under beam background. Warns that single-particle-gun samples
  are invalid for this metric.
---

# Fake rate

## What I do
Runs `python -m trkperf fake-rate ...` on the clean26071 and bkg26071 reproduction datasets,
then the clean-vs-bkg comparison. Output is one row per (p_bin, eta_bin) —
**no species axis** — with `n_tracks`, `n_fake`, `fake_rate`,
`fake_rate_err`, `insufficient_stats`.

## When to use me
Any request about fake/ghost tracks, the fraction of reconstructed tracks
with no genuine truth match, or combinatorics/occupancy effects of beam
background on the reconstruction output. For the file discovery / escalation /
comparison / provenance details that apply to every metric, load the
`trkperf-grid-workflow` skill too.

## Metric definition
A reconstructed track is "fake" when its BEST
`CentralCKFTrackAssociations` weight is <= 0.5 - i.e. no single truth
particle contributed a strict majority of the track's hits (matching.py
uses strict `>` for a genuine match, so a 50/50-shared track is a fake). fake_rate = n_fake / n_tracks per
reconstructed-(p, eta) bin, with binomial errors. Two deliberate
conventions:
Fake/universe grain: one row per reconstructed track; the universe is
tracks passing the DEFAULT reco-side quality floor (>= 4 tracking hits of
the track's own region, >= 3 silicon - config.RECO_MIN_HITS/SILICON, same
rule as truth acceptance; --min-reco-hits 0 --min-reco-si-hits 0 to lift).

- Binned in the **reconstructed** track's own (p, eta) — a fake has no true
  momentum, so truth binning is impossible.
- **No species axis** — a fake track has no true species by construction.
  Never bin fake rate by species.
- Optional `--prompt-primary` (`--max-vtx-dr`, `--max-vtx-dz`, default 1.0 mm):
  excludes reconstructed tracks that have a genuine match (`weight > 0.5`) to a
  non-prompt truth particle (GEANT4 secondaries, displaced weak decays, or
  overlaid background particles) from BOTH numerator and denominator
  (`n_non_prompt_tracks_excluded`), so fake rate remains pure pattern-recognition
  ghost fraction on the prompt-primary track sample.

## Procedure
Follow `trkperf-grid-workflow` for discovery/escalation/compare. The commands:

Type 1 (clean; local 26071 reproduction over the login00 xrootd tunnel, strict):
```sh
python -m trkperf fake-rate --file-list filelists/clean26071_local.txt \
    --dataset-tag clean26071 --min-q2-tier 1
```
Type 2 (+background; same local tunnel; keep --cache-dir + tolerate transient tunnel drops):
```sh
python -m trkperf fake-rate --file-list filelists/bkg26071_local.txt \
    --dataset-tag bkg26071 --min-q2-tier 1 \
    --max-file-failures 20 --cache-dir cache/bkg_files
```
Batch bkg launches: `scripts/launch_bkg.sh` (detached; cheap to relaunch
after session teardown via the cache).

Compare:
```sh
python -m trkperf compare --metric fake-rate_26071 \
    --clean output/fake-rate_clean26071.json \
    --bkg output/fake-rate_bkg26071.json --out-dir output
```

Local, network-free smoke test first:
```sh
python -m trkperf fake-rate --file data/dataset_small/signal/RECO/*.root \
    --dataset-tag clean26071 --min-q2-tier 1
```

## Metric-specific rules
- **NEVER use a single-particle-gun sample** (e.g. a single-track-gun test
  file) for fake rate: it has ~0 fakes by construction and is not a
  meaningful measurement. This metric is invalid without real DIS pileup +
  beam background.
- Statistics floor: `n_tracks >= 50` per bin; below that `insufficient_stats`.
- Small fake rates are best read on the log-y companion plot
  (`fake-rate_<tag>_vs_p_logy.png`, ymin pinned at 1e-5).
- Outputs: `output/fake-rate_clean26071,bkg26071.{json,md,root,png}` (linear +
  log-y plots) and `output/fake-rate_comparison.{json,md}`.

## Definition of done
- Every quoted bin has >= 50 tracks or is explicitly flagged insufficient
  with the escalation tier attempted.
- The dataset/minQ2 tier(s) and file counts are named (fake rate is acutely
  sensitive to the background overlay and event topology).
- Trends are physically sensible; the clean sample should show a low,
  smoothly varying fake rate, and the bkg sample the expected occupancy
  increase. Always state dataset type(s), campaign, minQ2 tier(s), file
  counts, matching threshold (0.5), and the command used.