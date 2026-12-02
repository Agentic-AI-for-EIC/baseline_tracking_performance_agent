---
name: momentum-resolution
description: >-
  Compute ePIC craterlake momentum resolution: sigma of a ROOT Gaussian core
  fit (TH1F.Fit(TF1("gaus")), two-pass refit) to Delta(p)/p between
  reconstructed and true central tracks, for truth-matched pairs, binned in
  truth momentum p (log) and truth eta (0.5 bins) per species, then compared between
  the clean (Type 1) and +background (Type 2, bkg26071) datasets. Covers the
  R<1 physical-maximum convention, fit_converged handling, and the
  clean-vs-bkg comparison. Use when asked about momentum resolution,
  resolution sigma vs p, or a resolution-vs-background study.
---

# Momentum resolution

## What I do
Runs `python -m trkperf resolution ...` on the clean26071 and bkg26071 reproduction datasets,
then the clean-vs-bkg comparison. Output is one row per (species, p_bin,
eta_bin) with `n_matched`, `mu`, `sigma`, `mu_err`, `sigma_err`, `chi2_ndf`,
`fit_converged`, `insufficient_stats`.

## When to use me
Any request about momentum resolution, resolution-vs-p trends, or the
impact of beam background on momentum reconstruction. For the file discovery /
escalation / comparison / provenance details that apply to every metric, load
the `trkperf-grid-workflow` skill too.

## Metric definition
Resolution is defined on **total momentum p specifically**: Delta(p)/p =
(p_reco - p_truth) / p_truth, consistent with the p/eta binning used
everywhere. Only truth-matched pairs enter (strict weight > 0.5 via
`CentralCKFTrackAssociations`), and only those whose reconstructed track
passes the DEFAULT reco-side floor (>= 4 tracking hits of its own region,
>= 3 silicon - config.RECO_MIN_HITS/SILICON; 0/0 lifts it), same as
fake-rate/efficiency. Per bin, the Delta(p)/p distribution is fit
to its Gaussian core with **ROOT** (`TH1F.Fit(TF1("gaus"), "S Q R N L")` —
binned likelihood, two-pass core
refit over +/- `RESOLUTION_FIT_CORE_SIGMA` sigma) — not scipy, so a human
re-fit in a ROOT session reproduces the numbers. Reported errors are the
core bound sigma/sqrt(2*n_core) FLOORED UP by a 40-trial seeded bootstrap
of the whole two-pass protocol (mu_err scaled by the same factor): tail
fraction jitters the pass-2 window, so the pure bound is ~1.2-1.45x
optimistic on tail-heavy bins (MC-measured); the old default Pearson chi2
additionally inflated par errors 50-200% and biased sigma up in 50-130-entry
bins
chi2/ndf is the binned Poisson (Baker-Cousins) deviance G^2 at the ML
minimum (asymptotically chi2). A failed
pass-2 core refit makes the bin non-converged - pass 1's tail-contaminated
width is never reported as a core resolution. Error bars on plots are 1
sigma (fraction metrics use TEfficiency Clopper-Pearson 95% CL,
asymmetric; y-axes say which).

The reported sigma is physically bounded to [0, 1] on Delta(p)/p
(`RESOLUTION_MAX_SIGMA` = 1.0 means 100% resolution). A fit whose sigma pins
against the bound is reported `fit_converged=False`, never as a big number.

Reco momentum comes from `CentralCKFTrackParameters` (`qOverP`, `theta`,
`phi`) — never from `CentralCKFTracks.momentum.*`, which is all zeros in
every campaign file (AGENTS.md).

## Procedure
Follow `trkperf-grid-workflow` for discovery/escalation/compare. The commands:

Type 1 (clean; local 26071 reproduction over the login00 xrootd tunnel, strict):
```sh
python -m trkperf resolution --file-list filelists/clean26071_local.txt \
    --dataset-tag clean26071 --min-q2-tier 1
```
Type 2 (+background; same local tunnel; keep --cache-dir + tolerate transient tunnel drops):
```sh
python -m trkperf resolution --file-list filelists/bkg26071_local.txt \
    --dataset-tag bkg26071 --min-q2-tier 1 \
    --max-file-failures 20 --cache-dir cache/bkg_files
```
Batch bkg launches: `scripts/launch_bkg.sh` (detached; cheap to relaunch
after session teardown via the cache).

Compare:
```sh
python -m trkperf compare --metric resolution_26071 \
    --clean output/resolution_clean26071.json \
    --bkg output/resolution_bkg26071.json --out-dir output
```

Local, network-free smoke test first:
```sh
python -m trkperf resolution --file data/dataset_small/signal/RECO/*.root \
    --dataset-tag clean26071 --min-q2-tier 1
```

## Metric-specific rules
- Statistics floor: `n_matched >= 50` per bin; below that the fit is skipped
  and the bin flagged `insufficient_stats` (mu/sigma NaN, fit_converged
  False).
- Check `chi2_ndf` for non-converged / poor fits: a chi2/ndf far from order 1
  is a red flag even when `fit_converged` is True.
- `sigma` must always lie in [0, 1]; if a bin's raw width exceeds that it is
  flagged non-converged, not reported as a huge number.
- Outputs: `output/resolution_clean26071,bkg26071.{json,md,root,png}` (the
  linear + log-y sigma-vs-p plots) and `output/resolution_comparison.{json,md}`.

## Definition of done
- Every quoted bin has >= 50 matched entries or is explicitly flagged
  insufficient with the escalation tier attempted.
- Converged fits have chi2/ndf ~ 1 and sigma within [0, 1].
- Trends are physically sensible (resolution degrades roughly with 1/p and
  worsens with background in the expected phase space); a wildly
  non-monotonic point is flagged, not silently reported.
- Always state dataset type(s), campaign, minQ2 tier(s), file counts,
  matching threshold (0.5), and the command used.