# Tracking Performance Analysis — Project Plan
Location: /home/wxie/eic/baseline_tracking_performance_agent/

Status: implemented — metric package + clean (Type 1) results done; the
+background (Type 2) grid runs for all five metrics (200 files, minQ2=1) are
now COMPLETE and so are all five clean-vs-bkg comparisons (steps 12-14).
Statistics escalation (step 15) was evaluated and left as a documented
decision point. This file is the as-built record of the plan agreed across
the planning conversation, kept for documentation purposes (checklist below
tracks what has actually been carried out).

## 0. Goal
Measure ePIC craterlake tracking performance — geometric acceptance, momentum
resolution, track-finding efficiency, fake rate — as a function of momentum
(p), pseudorapidity (eta), and truth particle species, by matching
true GEANT tracks (MCParticles) to reconstructed tracks (CentralCKFTracks).
All four metrics are computed for BOTH dataset types (clean / +background);
the primary deliverable per metric is the comparison (ratio + difference)
between them, quantifying the impact of beam-induced background.

Tracking scope covers three detector regions — central, forward (hadron
endcap) and backward (electron endcap) — see §4.1. Acceptance and the
within-acceptance efficiency denominator are defined per region; resolution,
fake rate and pid-confusion are region-agnostic (binned in η everywhere, so
the endcap bins were always present but thin).

## 1. opencode setup
- Self-contained /home/wxie/eic/baseline_tracking_performance_agent/opencode.jsonc:
  - "model": "nrp/Qwen3"
  - "small_model": "nrp/gemma-small"
  - providers: NRP LLM (OpenAI-compatible) + Google, tokens via
    ~/.nrp-llm-token and ~/.gemini-token
  - mcp block: uproot/xrootd/rucio remote servers on 127.0.0.1:9101-9103
    (same eic-mcp instance already running for /home/wxie/eic)
- .github/copilot-instructions.md:
  one line, "Follow the project rules in AGENTS.md."
- Rationale: opencode discovers AGENTS.md/opencode.json by walking UP from
  cwd, not down — so this directory needs its own copies rather than relying
  on inheritance from /home/wxie/eic. Launch opencode with
  baseline_tracking_performance_agent itself as the root.

## 2. Project layout
```
/home/wxie/eic/baseline_tracking_performance_agent/
├── AGENTS.md
├── PLAN.md                             # this file
├── opencode.jsonc
├── .github/copilot-instructions.md
├── .opencode/skills/
│   ├── acceptance/SKILL.md
│   ├── momentum-resolution/SKILL.md
│   ├── track-efficiency/SKILL.md
│   ├── fake-rate/SKILL.md
│   ├── pid-confusion/SKILL.md
│   ├── pid-ml/SKILL.md
│   ├── pid-performance/SKILL.md
│   └── trkperf-grid-workflow/SKILL.md
├── data/dataset_small/                 # symlinks -> existing local files
│   ├── signal/{GEANT4,RECO}/...        # campaign 26.02.0, clean
│   └── signal_BKG_mix/{GEANT4,RECO}/...# campaign 26.07.1, +background
├── trkperf/                            # importable, modularized analysis package
│   ├── __init__.py
│   ├── config.py         # species PDG table; p/eta bin edges; match-weight threshold;
│   │                      # acceptance N_min; dataset registry (paths + minQ2 tiers + escalation order)
│   ├── io.py              # open local path or root:// URL with uproot; generic jagged->flat
│   │                      # DataFrame helper; no physics
│   ├── truth.py           # MCParticles -> p/eta/species; truth-hit counts for acceptance
│   ├── reco.py            # CentralCKFTracks -> reconstructed p/eta/charge/pdg
│   ├── matching.py        # CentralCKFTrackAssociations -> shared truth<->reco matched-pairs table,
│   │                      # and the fake-track finder
│   ├── binning.py         # bin-edge assignment, Gaussian-core fit helper
│   ├── metrics/
│   │   ├── acceptance.py, resolution.py, efficiency.py, fake_rate.py
│   │   # (pid-confusion lives in pid/confusion.py below; the ML PID pipeline
│   │   # itself is the top-level pid/ package, documented in PLAN_pid.md)
│   ├── compare.py         # reads two same-metric JSON results (clean, bkg), aligns bins,
│   │                      # emits per-bin ratio + difference (+propagated uncertainty)
│   ├── pid/                # PID-confusion metric (consumes matching.py's
│   │                       # matched-pairs table) + pointer to the top-level
│   │                       # pid/ ML package
│   ├── report.py          # JSON + markdown-table + plot writers
│   └── cli.py              # `python -m trkperf <metric|compare|plot> ...`
├── tests/                   # unittest smoke tests against data/dataset_small (no network)
├── filelists/               # frozen file lists for grid runs (clean_150, bkg_200, full tiers)
├── scripts/                 # launch_bkg.sh, run_metric.sh, run_comparisons.sh, job_report.sh, watch_jobs.sh
├── runs/                    # per-job logs + pidfiles (not committed)
├── cache/                   # per-file read-cache pickles for flaky-endpoint runs (not committed)
├── pid/                     # ML particle-ID pipeline (see PLAN_pid.md)
└── output/                  # JSON/plots/tables (committed run artifacts)
```

## 3. Datasets

| Sample | Campaign | minQ2 bin(s) | Files available | Events/file | Total events | File size |
|---|---|---|---|---|---|---|
| Type 1: clean | 26.02.0 | 1 (fixed) | 4,609 | 1,083 | ~4.99M | 192.6 MB |
| Type 2: +background | 26.07.1 | 1 | 1,463 | 99 | ~145k | 546.9 MB |
| Type 2: +background | 26.07.1 | 10 | 902 | ~99* | ~89k* | ~547 MB* |
| Type 2: +background | 26.07.1 | 100 | 547 | ~99* | ~54k* | ~547 MB* |
| Type 2: +background | 26.07.1 | 1000 | 551 | ~99* | ~55k* | ~547 MB* |

(*minQ2=10/100/1000 event-count/size assumed ~ minQ2=1's; only minQ2=1 was
opened and verified with uproot.)

Confirmed real xrootd replicas (via `rucio replica list file`):
- Type 1: root://dtn-eic.jlab.org:1094//volatile/eic/EPIC/RECO/26.02.0/epic_craterlake/DIS/NC/10x100/minQ2=1/...
- Type 2: root://hpceph-xrootd.twgrid.org:1094//cephfs/epic/RECO/26.07.1/epic_craterlake/Bkg_Exact1S_2us/GoldCt/10um/DIS/NC/10x100/minQ2={1,10,100,1000}/...

Adaptive escalation strategy:
1. Start: Type 1 = 150 files (minQ2=1, ~162k events). Type 2 = minQ2=1 files,
   scaling up toward all 1,463 as needed (~145k events max there).
2. Type 2 is the statistics bottleneck (~11x fewer events/file than Type 1) —
   matching file COUNTS between types does not mean matching statistics.
3. If a (pT,eta,species) bin is still below the ~50-entry floor: (a) add more
   files from the current minQ2 tier first; (b) only once all files in that
    tier are used, add the next minQ2 tier (1 -> 10 -> 100 -> 1000) for Type 2
    only. Type 1 stays at minQ2=1 (matches how it was produced).
4. Every result records which tier was actually reached.

Caveat (methodological honesty): Type 1 (26.02.0) and Type 2 (26.07.1) are
different production campaigns, not the same campaign with background
toggled — a measured difference could in principle reflect campaign-level
software/geometry drift, not only the background overlay. `acceptance` is
purely truth/geometry-level and should be background-independent; treat it as
a built-in cross-check.

Reproduction pair (2026-09-25/26, the current primary comparison, supersedes
the mixed-campaign one for all quoted results): tags `clean26071` +
`bkg26071`, BOTH campaign 26.07.1, local copies on
gautschi.rcac.purdue.edu:/scratch/gautschi/wxie/eIC_data_small_set/{clean,
  bkg/reco} (300 files x 1409 events; 500 files x 99 events, extended from
  275 on 2026-09-29 - same minQ2=1 production), streamed via a
localhost-only xrootd daemon + ssh tunnel pinned to login00 (the bare
hostname round-robins over 4 login nodes; the daemon binds 127.0.0.1 on one
node only). File lists filelists/{clean26071,bkg26071}_local.txt carry
root://localhost:1294//<absolute path> URLs. WARNING: the JLab 26.02.0
/volatile replicas above are PURGED as of 2026-09-25 (tape only) — treat
that path as unavailable; the old mixed-campaign outputs remain in output/
for reference but are no longer quoted.

## 4. Data model (verified live against real files this session)
- MCParticles: .PDG, .generatorStatus, .momentum.x/y/z (double), .mass (double)
- CentralCKFTracks (edm4eic::TrackData): .momentum.x/y/z (float), .charge,
  .pdg, .chi2, .ndf, plus measurements/tracks/trajectory relations
- CentralCKFTrackParameters (edm4eic::TrackParametersData): .type, .surface,
  .loc.a/b, .theta, .phi, .qOverP, .time, .pdg, .covariance.covariance[21]
  (the ONLY source of reconstructed momentum here: CentralCKFTracks.momentum
  is all zeros in these productions, so p = 1/|qOverP| with px/py/pz from
  theta/phi - see trkperf/reco.py)
- CentralCKFTrackAssociations (edm4eic::MCRecoTrackParticleAssociationData):
  .weight + relations _..._rec (-> CentralCKFTracks), _..._sim (-> MCParticles)
- Truth tracking hits (edm4hep::SimTrackerHitData), each with a
  `_<Collection>_particle` relation to MCParticles: SiBarrelHits,
  VertexBarrelHits, TrackerEndcapHits, MPGDBarrelHits, OuterMPGDBarrelHits,
  BackwardMPGDEndcapHits, ForwardMPGDEndcapHits.

Acceptance (2026-10 update) = >= 4 **individual** truth hits, of which >= 3 in
the silicon tracker (`SiBarrelHits`, `VertexBarrelHits`, `TrackerEndcapHits`) —
the CKF seed requirement — counted over the region's truth-hit collection set.
This replaces the earlier collection-level ">= 4 of 7 layers" proxy; the hit
counts come from the per-collection truth-hit entries, so no decoded cellID
layer number is needed (out of scope).

### 4.1 Tracking regions: central, forward (hadron endcap), backward (electron endcap)

There is no ForwardCKFTracks/BackwardCKFTracks collection in these
productions: endcap tracks are reconstructed as `CentralCKFTracks` (the CKF
extends through the endcap disks), so efficiency/resolution/fake-rate need no
new reconstruction chain — but the central acceptance rule (>= 4 total truth
hits, >= 3 silicon) calls nearly
every endcap particle out-of-acceptance (backward e⁻: 0.002), which is
correct yet useless. Acceptance and the within-acceptance efficiency
denominator are therefore defined per region (`trkperf.config.TRACKING_REGIONS`,
`--region` on the acceptance/efficiency CLI):

| region | truth-hit collections counted | acceptance rule |
|---|---|---|
| central | SiBarrelHits, VertexBarrelHits, TrackerEndcapHits, MPGDBarrelHits, OuterMPGDBarrelHits, BackwardMPGDEndcapHits, ForwardMPGDEndcapHits, TOFBarrelHits (2026-11-30) | ≥4 INDIVIDUAL hits, ≥3 in silicon |
| backward (electron endcap) | VertexBarrelHits, SiBarrelHits, BackwardMPGDEndcapHits, TrackerEndcapHits, TOFEndcapHits | ≥4 INDIVIDUAL hits, ≥3 in silicon |
| forward (hadron endcap) | VertexBarrelHits, SiBarrelHits, ForwardMPGDEndcapHits, TrackerEndcapHits, TOFEndcapHits | ≥4 INDIVIDUAL hits, ≥3 in silicon |

Rationale (2026-10 rule, 2026-11 option-B amendment; superseding the retired
collection-proxy "≥ N of M collections" / N_min=2 table that stood here — the
proxy counted a collection once no matter how many layers it held and could
not express the CKF silicon-seed requirement): a particle is accepted when it
leaves ≥4 individual GEANT truth hits in the region's collection set with ≥3
of them in silicon. The endcap sets include the barrel silicon
(VertexBarrelHits, SiBarrelHits): the vertex barrel reaches |η|≈2.9, so
transition tracks at 1.5<|η|<~2.9 genuinely seed on barrel + endcap silicon
and CKF really reconstructs them — counting barrel hits there keeps truth
acceptance consistent with the reconstruction (above |η|≈2.9 no barrel hits
exist, so the added collections contribute 0). The same floor now applies to
reconstructed tracks (config.RECO_MIN_HITS=4 / RECO_MIN_SILICON_HITS=3,
region-scoped, applied to fake-rate, resolution and efficiency numerators).
TOF hits count in their own region
(2026-11-30): TOFEndcapHits in the endcaps, TOFBarrelHits in central -
cluster hits are folded into the track fit (26.07.1), so they are
tracking-relevant space points, not calorimetry - and the reco side mirrors
each region's TOF. The far-forward
spectrometer stations (ForwardOffM, Roman Pots) remain excluded (2026-09-25)
— a separate detector system, not endcap tracking. A collection whose branch
is absent in a campaign degrades to 0 hits with a printed NOTE rather than
aborting the run.

Region tiling (no overlap by construction): bin centres fall at +-0.25,
+-0.75, ..., so +-1.5 (`trkperf.config.BARREL_ETA_MAX`, a bin EDGE) splits
cleanly between bins. Particle flow follows its region's rule - each eta
bin is judged exactly once (boundary moved from 1.0 to 1.5 on 2026-10-06,
see 8.6):

| eta range | region | rule file |
|---|---|---|
| [-4.0, -1.5] (5 bins) | backward endcap | acceptance_backward_<tag> |
| [-1.5, +1.5] (6 bins) | barrel | acceptance_<tag> (central rule, legacy name) |
| [+1.5, +4.0] (5 bins) | forward endcap | acceptance_forward_<tag> |

Shared collections across rules (TrackerEndcapHits in all three,
TOFEndcapHits in both endcap rules) do not double-count: every plotted
number applies a single rule to its own region slice. Verified live:
at pT 0.55, pi+ eta=-1.25 scores 0.0015 under the backward rule but 0.44
under the central rule - the eta=-1.25 transition "hole" is rule-specific
(endcap disks miss it; barrel layers still fire), not a detector gap.

Explicitly out of scope (measured, not assumed):
- `B0TrackerCKFTracks` (+ its associations/parameters) exist but are EMPTY
  (0 entries/event) in these DIS files — B0 sees diffractive far-forward
  protons, absent here. B0 metrics need a diffractive sample, not code.
- `TaggerTrackerHits` is likewise empty in DIS (beam tagger) and excluded
  from the backward set for the same reason.
- No `SiEndcapTrackerHits` truth relation exists under that name, so silicon
  endcap disks enter only via `TrackerEndcapHits`.

Momentum resolution is defined on total momentum p specifically: Delta(p)/p =
(p_reco - p_truth) / p_truth, consistent with binning everything in p/eta
(2026-10: swept pT -> p across all performance tables/plots).

## 5. Skills (.opencode/skills/<name>/SKILL.md)
The four tracking skills (acceptance, momentum-resolution, track-efficiency,
fake-rate) plus pid-confusion share one workflow: discover files for the
current tier via `rucio` MCP -> run
`python -m trkperf <metric> --file-list ... --species ... --dataset-tag
{clean,bkg_mixed} --min-q2-tier ...` on Type 1 AND Type 2 -> escalate per the
order above if under-populated -> run `python -m trkperf compare --metric <metric>
--clean ... --bkg ...` -> report JSON/table/plot with provenance. Grouped
plots (eta regions barrel/forward/backward endcap × merged species e±/π±/K±
with p/pbar kept separate, recomputed from summed counts) re-render from any
result JSON with `python -m trkperf plot --json ... --grouped`.

## 6. Environment/tooling already confirmed working
- GitHub Copilot provider: authenticated (oauth); 17 models available.
- eic-mcp servers (uproot/xrootd/rucio) running on 127.0.0.1:9101-9103.
- Python environment has uproot, awkward, numpy, pandas, scipy, matplotlib
  (no pytest — tests use the stdlib `unittest` module instead).

## 7. Execution checklist (all steps below were carried out)
- [x] 1. Deleted stray /home/wxie/opencode.jsonc (accidental side effect from an
   earlier `eic-mcp config opencode` invocation).
- [x] 2. Verified exact branch schema for CentralCKFTrackParameters,
   CentralCKFTrackAssociations, CentralCKFTracks, and the truth-hit ->
   MCParticles relations directly against a real local file before writing
   any code that depends on them.
- [x] 3. Created the directory tree in section 2.
- [x] 4. Wrote opencode.jsonc, .github/copilot-instructions.md.
- [x] 5. Symlinked data/dataset_small/{signal,signal_BKG_mix}.
- [x] 6. Wrote AGENTS.md.
- [x] 7. Wrote this PLAN.md.
- [x] 8. Wrote the trkperf package (config.py, io.py, truth.py, reco.py,
   matching.py, binning.py, metrics/*.py, compare.py, pid/__init__.py,
   report.py, cli.py) with module/function docstrings and inline comments
   at every physics-choice constant.
- [x] 9. Wrote tests/ smoke suite (unittest) against data/dataset_small.
- [x] 10. Wrote the four SKILL.md files.
- [x] 11. Ran the tests locally to confirm the package works before any grid access.

## 8. Analysis execution state (as-built, beyond the original checklist)

Type 1 (clean) results for all five metrics are final and live in `output/`
(150 files, minQ2=1, matching threshold 0.5; per-metric JSON + markdown +
ROOT TNtuple for every metric, plus PNG plots for the four binnable metrics —
pid-confusion has no plots by design, its two-species-axis matrix is delivered
as JSON/markdown):
`acceptance_clean`, `efficiency_clean` (absolute + within-acceptance),
`resolution_clean`, `fake-rate_clean`, `pid-confusion_clean`.

Type 2 (+background, `bkg_mixed`) runs are the statistics bottleneck and the
overseas endpoint (hpceph-xrootd.twgrid.org) intermittently fails mid-read
with `[ERROR] Operation expired` / `Socket timeout`. Per AGENTS.md the Type 2
runs use `--max-file-failures` to skip transiently failing files; the launch
used a higher tolerance (60/200) than the AGENTS.md default (5-20) because the
endpoint was heavily degraded at launch time — every skip is printed to the
run log and the resulting bins are independently checked against
`MIN_ENTRIES_PER_BIN` (50) so under-fed bins are reported as insufficient
statistics rather than numbers.

Teardown discovery (this session): the background bkg jobs launched on
2026-09-03 16:30 (PIDs 2935712-2935716) all died unused shortly after the
session that launched them ended — this project's sessions run inside an
Apptainer container (`eic_xl-nightly.sif`) that is torn down when the
launching `opencode run`/`eic-shell` exits, taking background children with
it (`Terminating squashfuse_ll after timeout`). No `_bkg_mixed` output was
produced; nothing was recoverable. Two responses: (1) `scripts/launch_bkg.sh`
now launches each job with `setsid` + `nohup` + `</dev/null` so it is in its
own session and attached to no terminal; (2) `trkperf` gained a per-file
**read cache** (opt-in `--cache-dir`; bkg runs use `cache/bkg_files`) that pickles every
successfully read (file, branch-set) table and re-stamps `file_id` on load —
so a job interrupted mid-list restarts for free over the files it already
read (local pickle instead of the flaky network) and only downloads the
unfinished tail. Progress therefore accumulates across sessions instead of
being reset. Cache pickles live under the project dir (a /home host bind
mount), so they survive container teardown.

- [x] 12. Launched all five +background metric runs
   (`acceptance`, `efficiency`, `resolution`, `fake-rate`, `pid-confusion`)
   on `filelists/bkg_200.txt` (200 files, minQ2=1), detached, via
   `scripts/launch_bkg.sh` (logs `runs/<metric>_bkg_mixed.log`, PID files
   `runs/<metric>_bkg_mixed.pid`). Command shape:
   `python -m trkperf <metric> --file-list filelists/bkg_200.txt
   --dataset-tag bkg_mixed --min-q2-tier 1 --max-file-failures 60
   --cache-dir cache/bkg_files`.
   Each run writes `output/<metric>_bkg_mixed.{json,md,root}` (+ plots) on
   completion. Expected wall time is many hours (the bkg endpoint reads
   ~5.6x slower than JLab; ~3.6 min per readable 550 MB file for acceptance),
and the job may need re-launching across sessions per the teardown note
    above — the read cache makes each re-launch cheap.

    Follow-up (OOM fix): the first completed cycle showed the +background
    MCParticles tables are ~350 MB per file (~7M particles/file; a 30 GB box
    cannot hold 200 files' worth of frames). Per AGENTS.md ("extend the
    package"), `trkperf` therefore gained a per-file primary-only truth
    filter: `read_flat_multi(per_file_filter=...)` (applied AFTER the cache
    stash, so the cache stays RAW) and `read_truth_particles(primary_only=...)`
    (`generator_status == 1`); all four heavy metrics
    (`metrics/{acceptance,efficiency,resolution}.py`,
    `pid/confusion.py`) pass `primary_only=True`, which is semantically
    identical because each already did `truth.select_primary` immediately
    after reading. New tests in `tests/test_synthetic.py`
    (`TestPerFileFilter`): filter applied to returned rows, cache stashes RAW
    not filtered, and the truth wiring; `python -m unittest discover -s tests -v`
    passes 41/41 (re-verified 2026-09-20). `efficiency` still peaked at ~18 GB during its compute/merge
    (pd.concat on the full association tables) and was OOM-killed once (empty
    log) — it completed on the second launch once the earlier
    acceptance/comparison jobs had freed RAM (peak RSS 18.2 GB, all 200 files
    read from cache).
- [x] 13. Recorded the actual number of files read vs skipped for each bkg
   run, from each run log's `[io] WARNING: ... files skipped` banner:
   acceptance 200 read / 0 skipped (606 bins, 390 flagged insufficient);
   efficiency 200 / 0 on the final run (606 bins, 545 flagged; an earlier
   attempt OOM-killed during compute after reading 200/4 skipped);
   resolution 200 / 1 skipped (546 bins, 376 flagged); pid-confusion 200 / 3
   skipped (546 bins, 377 flagged); fake-rate 200 / 0 (110 bins, 34 flagged).
   This is recorded in the logs and is reproducible from
   `runs/<metric>_bkg_mixed.log`; each result's `max_file_failures=60`
   tolerance is documented in its JSON metadata.
- [x] 14. Ran the clean-vs-bkg comparison for every metric (all five complete,
   `output/<m>_comparison.{json,md}`):
   acceptance 706 bins compared, efficiency 706, resolution 666,
   pid-confusion 4138, fake-rate 118. Command shape as documented;
   `scripts/run_comparisons.sh` no longer skips anything.
- [x] 15. Checked every (pT, eta, species) bin against
   `MIN_ENTRIES_PER_BIN` (=50). Flagged insufficient-statistics bin counts per
   metric are listed in step 13 above (highest: efficiency 545/606). These
   are already reported as flagged rather than as numbers. ESCALATION — adding
   the remaining 1,263 minQ2=1 files and/or the minQ2 10/100/1000 tiers — has
   NOT been run; it remains an open decision (see step 17).
- [x] 16. Restored the local `data/dataset_small/` reference files (the
`{signal,signal_BKG_mix}` symlinks previously dangled — targets under
/home/wxie/eic/data/ no longer existed). Re-downloaded byte-exact via
`xrdcp` (clean 187,481,964 B from `dtn-eic.jlab.org`, campaign 26.02.0
hiDiv_1.0004; bkg 554,148,903 B from `hpceph-xrootd.twgrid.org`, campaign
26.07.1 hiDiv_1.2631) into /home/wxie/eic/data/dataset_small/{signal,
signal_BKG_mix}/RECO. `tests/test_local_data.py` (12 tests) passes again
network-free.

## 8.1 Endcap regions — implemented, local-pair results in hand

`--region {central,backward,forward}` on the acceptance/efficiency CLI
(`trkperf.config.TRACKING_REGIONS`; central keeps the legacy
`<metric>_<tag>` names, endcaps write `<metric>_<region>_<tag>`).
Resolution/fake-rate/pid-confusion are region-agnostic already. Local-pair
smoke (1 file each, `python -m trkperf {acceptance,efficiency} --region
{backward,forward}` + compares):

- backward e⁻ (pT ~1.07, η −2.75): acceptance 1.000 clean (n=575) and 1.000
  bkg (n=51) — vs 0.001 under the central rule; efficiency within 0.995/1.0.
- forward π⁺ (pT ~2.08, η +2.75): n=11 clean / 0 bkg on one file —
  insufficient statistics, as expected; endcap-hadron bins need grid files.
- `tests/test_synthetic.py::TestTrackingRegions` (3 tests) pins the
  registry, the region plumbing, and the unknown-region error.

Grid follow-up (not yet run): acceptance/efficiency `--region
backward/forward` on `filelists/clean_150.txt` (clean, strict) and
`filelists/bkg_200.txt` (`--max-file-failures 60 --cache-dir
cache/bkg_files`, as §8), then `trkperf compare --metric
acceptance-backward` (etc.). B0/tagger stay excluded (empty in DIS).

Incident 2026-09-23 (probe flake): the first `efficiency_forward_bkg_mixed`
run printed `[truth] NOTE: ForwardMPGDEndcapHits/TrackerEndcapHits/
TOFEndcapHits has no ... branch` and completed with the forward rule
degraded to OffM+RomanPot only — but a direct uproot probe showed all six
branches PRESENT in 26.07.1: the `_collection_present` single-file probe had
failed to OPEN file 0 (transient `[ERROR] Operation expired`) and mistaken
it for genuine absence. Those outputs were deleted as wrong, never plotted.
Fix: the probe now skips unopenable files (first successfully opened file
decides; all-unopenable returns True so reads fail loudly via the failure
budget), and `read_truth_hit_counts` reports `found_collections`,
recorded in every acceptance/efficiency JSON's `collections_found` metadata.
`acceptance_backward/efficiency_backward_bkg_mixed` finished WITHOUT probe
NOTEs (12/17 files skipped, recorded) and are valid; `acceptance_forward`
aborted on budget (61/60) and both forward jobs were relaunched on the
fixed code. Covered by `TestCollectionProbe` (3 tests) + a
`found_collections` assertion on the local file.

Per-region plots: `trkperf plot --json ... --grouped [--eta-region
{barrel,"forward endcap","backward endcap"}]` draws species-group curves
for one detector region (or all three); pair the barrel plot with central
JSONs and each endcap plot with its `<region>`-rule JSON.

## 8.2 Eta-region-grouped plots (2026-09-22, no grid access)

The 16-eta-bin vs-pT plots were unreadable when overlaid (up to 120
series/panel). `trkperf` gained eta-region grouping for plotting only
(no recomputation, no new numbers):
- `report.eta_region()` + `report.SPECIES_GROUPS`: barrel
  (|eta| < `config.BARREL_ETA_MAX` = 1.5; was 1.0 until 2026-10-06, see
  8.6), backward/forward endcap beyond; the split sits on a bin edge so no
  0.5-grid bin straddles. Species merge e+/e-, pi+/pi-, K+/K- pairs with proton and
  antiproton kept separate (beam-charge asymmetry).
- `report.aggregate_eta_species(df, value, err, count_cols)`: exact
  re-aggregation for count ratios (summed numerators/denominators, Wilson
  errors recomputed, 50-entry floor re-applied; a kept numerator column
  missing from older JSONs is recovered as sum(value*denom) with a loud
  NOTE); n_matched-weighted mean for resolution sigmas
  (approximate, non-converged fits excluded; the earlier inverse-variance
  weighting was self-referential through sigma/N and biased grouped curves).
- `python -m trkperf plot --json ... --grouped --eta-region
  {barrel,"forward endcap","backward endcap"}` writes one plot per detector
  region (`<base>_<suffix>_grouped_<region>.png`, spaces slugged to
  underscores): 5 curves (e+/e-, pi+/pi-, K+/K- merged pairs + proton +
  antiproton separate), region-restricted bins only — never mixed-region
  points. Pair barrel plots with central JSONs, endcap plots with the
  matching `<region>`-rule JSONs (acceptance/efficiency); resolution and
  fake-rate have no region rule so all three region plots slice the single
  central JSON. Rendered 2026-09-23: acceptance 4 (clean x3 regions + bkg
  barrel), efficiency 8 (absolute + within x same), resolution 12, fake-rate
  12 (both datasets x3 regions x lin/logy); bkg endcap acceptance/efficiency
  plots pending the §8.1 grid jobs. Stale mixed-region `*_grouped.png`
  files were deleted.
- Covered by `tests/test_synthetic.py::TestEtaRegions` (7 tests).

## 8.3 Tracking-code audit (2026-09-23, after the region/grouped update)

Read all of trkperf (report, binning, config, io, truth, reco, matching,
all five metrics, compare, cli) plus numeric spot-checks. Two real bugs
found and fixed, both with regression tests:
- `compare._JOIN_KEY_CANDIDATES` omitted `truth_species`: a clean (pi+->K+)
  row joined a bkg (pi-->K+) row, so `pid-confusion_comparison.json`
  compared different truth species. One-line fix + `TestCompareMetric`
  regression test; comparison regenerated (666 bins, keys verified).
- `pid/confusion.py` never joined the full bin grid: unobserved
  (bin, truth, reco) pairs were silent gaps, violating the Definition of
  done. Now emits the full 128 x 8 x 9 grid (zero pairs explicit: exact
  0.0 where the truth species is present, NaN + insufficient_stats where
  absent; row fractions sum to 1, asserted on the local file). The
  empty-matches early return now carries the standard columns so `to_root`
  cannot choke on a zero-branch TNtuple. Clean grid rerun launched
  (`runs/pid-confusion_clean_fullgrid.log`); bkg rerun deferred to a
  calmer endpoint window (current storm drops >25% of files).
- Minor observations, no change: efficiency's single insufficient flag can
  drop a trustworthy absolute point when the within denominator is thin
  (conservative direction); io cache keys are URL-based with no content
  hash (grid files are effectively immutable); `--grouped` help text now
  states the per-region filename convention.
- Interpretation caveat (verified on acceptance_clean): region curves at the
  barrel-endcap transition can be driven by a single edge bin — e.g. the
  backward e- point at pT 7.82 (acc 0.821, n=771) is entirely the eta=-1.25
  bin; deeper backward bins have no high-pT electrons. Stiff transition
  tracks cross many central layers, so acceptance there rises steeply with
  pT while the deep endcap stays ~0 under the central acceptance rule.

## 8.4 Same-campaign 26.07.1 reproduction (2026-09-26, as-built)

Driver `scripts/run_reproduction_26071.sh` (sequential, resumable,
tunnel watchdog): all 16 metric runs (acceptance/efficiency x3 regions +
resolution + fake-rate, both tags), 8 clean-vs-bkg comparisons, 42
per-region grouped plots. Pure compute ~4 h (clean ~2 h, bkg ~2 h with the
failed attempt's reads reused via cache); single 17 MB/s tunnel stream is
the bottleneck, first passes pay network, repeats replay from disk.

- Access: login00 pin (see §3); remote daemon needs
  `LD_LIBRARY_PATH=<...>/4.2.1/lib64` (`libXrdServer.so.2`); a stale
  daemon holding port 1294 from a killed session must be cleared first.
- OOM #1: the truth-hit-count reader (`.read_truth_hit_counts`) hoarded every raw background hit
  row before the nunique groupby - bkg acceptance OOM-killed at 65 min on
  the 15 GB box. Fix: `keep_particles` (the truth table the caller merges
  onto) filters rows per-file inside `read_flat_multi`'s accumulation,
  after the raw cache stash; bit-identical (proven by
  `TestHitCountKeepFilter`). Bkg acceptance then finished in ~70 s.
- Chunking (`--chunk-files`, default 0 = historical path): efficiency
  splits into `_chunk_counts` (counts merged before ratios), resolution
  into `_chunk_residuals` (residuals merged before fits; the non-finite
  filter stays inside the fitter so `n_matched` is unchanged). Proven
  bit-identical (`TestChunkedMetrics` synthetic + `TestChunkedEquivalence`
  on real files + full-size bkg efficiency diff vs the committed JSON).
  Heavy clean runs use `--chunk-files 80` (300/4, tunable).
- Driver resilience: `ensure_stack()` verifies the data path with a real
  uproot read (port checks lie on half-dead tunnels), restarts tunnel then
  daemon; 10 cached-replay attempts per metric; failures collected, never
  abort the stream; existence-checked compares/plots.
- Headline (trusted bins): acceptance 0.259 clean vs 0.257 bkg (cross-check
  passes, no campaign artifact); resolution sigma median 1.4% -> 2.4%;
  fake rate 0.000 -> 0.217; within-acceptance efficiency 0.724 -> 0.718.
- Rerun 2026-09-29 on the extended bkg sample (275 -> 500 files, same
  minQ2=1 production; URL format preserved so the 95 GB read cache stayed
  valid): 8 bkg metrics in ~1h45m, 0 skipped, 0 FAILs; comparisons/plots
  regenerated. Headlines stable (resolution ~1.3% -> ~2.1%, fake ~0 ->
  ~0.12, efficiency ~0.90 -> ~0.89).

## 8.5 Acceptance survey plots + composition findings (2026-09-26/27)

`report.aggregate_species_eta_bin()` + `trkperf plot --eta-slices`: per
region-rule JSON, one figure per species group (e, pi, K, proton,
antiproton separate) with ALL of that rule's own eta bins as curves
(5/6/5 since the 2026-10-06 boundary change, was 6/4/6; Δη = 0.5, ordered "eta bin" legend, trusted bins only) - 15
figures, clean only (acceptance is background-free). Legend fix en route:
`plot_metric_vs_p` (then `plot_metric_vs_pt`) built its colour map only with a marker column, so
marker-less multi-curve figures shipped legend-free; colour+legend now
follow the named group alone (regression-tested).

Measured (backward, clean; bkg identical within errors):
- Hadrons "fall" with pT (pi 0.56 -> 0.03 from 0.15 to 4 GeV) because the
  denominator migrates into the eta=-1.25 hole: its share of backward
  pions rises 0.40 -> 0.94 (E = pT*cosh(eta) forces energetic backward
  hadrons to the least-backward edge). Deep-backward bins stay ~0.9 at all
  pT where populated - high-pT hadrons are not harder to detect, there are
  just (almost) none deep backward.
- Electrons "peak" (~1.0 at pT 1-2 GeV, 0.02 at 8 GeV): low pT is soft
  pair production spread over eta; pT 0.5-4 is the scattered beam electron
  at eta -2.75/-2.25 (233k entries, acc 0.993); above ~4 GeV kinematics
  forbid deep-backward electrons (E would exceed the 10 GeV beam), leaving
  only the eta=-1.25 edge bin.
- Forward composition (1.35M primaries: 81% pi, 8% K, 8% p, 2% pbar,
  0.6% e): current-jet pions/kaons + beam-remnant protons; pbar mirrors pi
  (fragmentation pairs); forward e are secondaries (conversions/Dalitz),
  never the scattered beam electron. Forward acceptance stays 0.4-0.65
  (no transition hole under the forward rule).

## 8.6 Barrel/endcap boundary moved from |eta| = 1.0 to 1.5 (2026-10-06)

Trigger: the published ePIC coverage (barrel ~|eta| < 1.65, endcaps from
|eta| 1.5) disagreed with the |eta| < 1 split, which had been chosen only
because 1.0 sits on the 0.5-wide eta grid. Measured before changing it
(26.07.1 clean file, primaries pT > 0.3 GeV, share of particles with >= 1
truth hit in the collection, per eta bin):

| collection | 0.5-1.0 | 1.0-1.5 | 1.5-2.0 | 2.0-2.5 |
|---|---|---|---|---|
| VertexBarrel | 98 | 93 | 66 | 11 |
| OuterMPGDBarrel | 70-79 | 76-77 | 3-12 | 0-1 |
| TOFBarrel | 86-91 | 51-90 | 9-16 | 3-22 |
| TrackerEndcap | 16-24 | 96-97 | 98-99 | 99 |
| BackwardMPGD (backward side) | 1 | 1 | 60 | 100 |
| ForwardMPGD / TOFEndcap | 0 | 0 | 0 / 0-15 | 89 / 83 |

The barrel layers still fire at 76-93 % in the 1.0-1.5 slab, but the old
split assigned it to the endcap rules, where only TrackerEndcap can fire:
that slab scored 1.6 % (backward rule) / 3.8 % (forward rule) acceptance
versus 49 % under the central rule - the "eta = -1.25 hole" first noted in
8.2/8.5 was this artefact, not a detector gap. Effect of the new split on
the clean26071 region totals (bkg26071 identical within 0.003):
backward-endcap acceptance 0.850 -> 0.954, forward-endcap 0.591 -> 0.658,
barrel 0.655 -> 0.597 (n 364k -> 565k; the added slab is judged by the
barrel rule, 0.49, because transition tracks cross fewer barrel layers).
The PID legs (`pid.config.BACKWARD_ETA_MAX/FORWARD_ETA_MIN` = -/+1.5) already
used 1.5, so tracking and PID now agree.

Scope: only region AGGREGATION changed. Every per-eta-bin table, comparison
JSON and plain per-bin figure is untouched (each rule JSON already holds the
full eta grid); the 84 grouped region figures and the 15 eta-slice survey
figures were regenerated from the existing JSONs (no grid access), and the
PID per-region tables/figures follow the same `report.eta_region`.
Observation kept for the record: the central-rule acceptance in the
[-1.5,-1.0] bin is visibly below [+1.0,+1.5] (0.37-0.5 vs 0.55-0.72 for
pi), matching the MPGDBarrel asymmetry (47 % vs 94 % hit share at +-1.25) -
a genuine geometry feature, not a rule artefact.

## 9. Outstanding decision (step 15 outcome)

- [ ] 17. Open decision: whether to deepen Type 2 statistics for the flagged
    bins (efficiency 545/606, acceptance 390/606, resolution 376/546,
    pid-confusion 377/546, fake-rate 34/110 are currently flagged
    insufficient). Discovery lists for the escalation are already staged
    (`filelists/clean_full.txt`, `filelists/bkg_full_minQ2_1.txt`,
    `filelists/bkg_full.txt`) but no escalation run has been launched.
    SUPERSEDED in practice by the §8.4 same-campaign reproduction (26.07.1
    both sides, 300x1409 + 500x99 events): remaining thin bins there are
    mostly kinematic (no high-pT deep-backward/endcap population exists to
    collect - see §8.5), not a file-count problem, so blind escalation
    would buy little. Revisit only for specific quoted bins, with the
    acceptance cross-check first. The old mixed-campaign counts above are
    kept for reference only.
    The wise escalation order is: (a) more minQ2=1 files — only
    200 of 1,463 used; then (b) minQ2 tiers 10 -> 100 -> 1000 for Type 2 only,
    as section 3 prescribes. Cost note: minQ2=1 files read ~3.5-7 min each at
    ~1-3 pickles/min and the compute peak is ~18 GB for efficiency — every
    additional tier is hours-days of wall time on this 30 GB box. Before
    escalating, sanity-check the flag-heavy bins against the acceptance
    cross-check: a large clean-vs-bkg difference in `acceptance` (which should
    be background-independent) would indicate campaign/geometry drift rather
    than a background effect — see section 3 caveat.

---

## As-built addendum (2026-11, rule-alignment pass)

An external review + verification confirmed the intended baseline is
campaign 26.07.1 with ONE rule on both sides: a track (truth for acceptance,
reconstructed for the matched metrics) must carry >= 4 tracking hits of its
region's collection set, >= 3 of them silicon. Changes made code-wide:

- Matching threshold is now STRICT majority (weight > 0.5); the weights of a
  track's associations sum to <= 1, so at most one particle can own a track
  (no double-count in fake/efficiency/resolution); exact 50/50-shared tracks
  are fakes by construction.
- reco-side cut default ON (config.RECO_MIN_HITS/RECO_MIN_SILICON_HITS=4/3),
  applied to fake-rate, resolution AND efficiency numerators; the hit
  classification is region-scoped and mirrors the truth sets exactly
  (TOFEndcapHits count in the endcaps; barrel silicon credits endcap
  transition tracks too - later option-B amendment; central gained
  TOFBarrel on 2026-11-30) -
  see config.reco_hit_collections.
- p_bin_center is geometric sqrt(lo*hi) (log-spaced bins); ROOT-fit
  sigma_err/mu_err replaced by sigma/sqrt(2 n_core)/sigma/sqrt(n_core);
  grouped resolution pooled N-weighted (1/sigma_err^2 weights were
  self-referential through sigma/N and skewed curves).
- manual_check/manual_QA.py brought in line (strict >, region-scoped
  reco-track walk, per-p-bin MAD, per-bin eff denominator guard on
  n_in_acceptance, raw-integer QA-INTS stdout) and
  manual_check/check_qa_parity.py now compares integers only.
- Reproduction driver passes --min-reco-hits 4 --min-reco-si-hits 3
  explicitly; AGENTS.md conventions + the gautschi xrootd path/node
  instructions updated (4.2.1 OASIS path is gone and 5.0.3 is EL7-only;
  verified working server: /cvmfs/oasis.opensciencegrid.org/gluex/xrootd/4.9.1,
  serving node now auto-probed across login00-04).

KNOWN accepted residuals (documented, not fixed): raw GEANT hit counts allow
low-p curlers to stack 4 hits in 1-2 layers (cellID layer dedup out of
scope). 2026-11 update: TOFBarrelHits joined the central truth set with a
RECO_HIT_COLLECTION_MAP entry, so central now counts barrel TOF clusters in its
4-hit total on both sides (TOF counts in its own region; measured impact:
~0.04 % of barrel particles pivotal, ~1 % match rates among them);
PID chain tables still predate the strict-majority switch
(re-run deferred by user). Canonical output/* tables and figures were
regenerated by the Phase D sweep (2026-11-23); the barrel-TOF inclusion was
re-produced for the affected tables/figures by the Phase E targeted sweep
(commit 8b5eddfe), and the likelihood resolution fits by Phase F (1c389dd0).

2026-12-01 root-cause follow-up (post-likelihood resolution review):
(a) the bkg_over_clean_ratio sigma path pooled each side over its OWN
converged cells - composition bias (Simpson) faked 0.62-0.88 ratio dips;
now shared cells are gated by ZERO WEIGHTS inside pooled() (audit-tightened:
rows never dropped, every (species_group, p_bin) stays as an explicit row,
insufficient_stats=True when a side contributes nothing; commit c257a9ca).
(b) MC showed sigma/sqrt(2 n_core) is ~1.04-1.12x optimistic on pure
Gaussians but 1.2-1.45x on tail-bearing bins (t3x10%: scatter 1.45 AND
protocol bias +10% - the +/-3sigma(1) core definition itself absorbs tails;
documented, not corrected). sigma_err/mu_err now take
max(40-trial seeded full-protocol bootstrap scatter, bound); the pooled
ratio error propagates members' sigma_err (N-weighted) so the inflation
reaches the ratio figures. 2A (kurtosis sandwich) was tested and REJECTED:
the window trims tails before the moment can see them (g2w~0.1 for a
scatter-1.45 case).
(c) Phase H re-produces the resolution tables under the bootstrap errors:
sigma/mu bit-identical to Phase G, sigma_err median inflated x1.35-1.38,
ratio pull |z|<2 in all 24 plottable cells (was up to 3.9). Each side
pools with its OWN n_matched weights over the shared cells - documented
estimator choice, ~1-4 % vs common-N weighting on a few endcap points.
(d) Audit follow-up: aggregate_eta_species (grouped plots) now propagates
members' sigma_err the same way (median bar inflation x1.65); 16 grouped
resolution PNGs re-rendered offline; _fit_fast mirrors _fit's Ndf<=0
degenerate guard; regression tests added for the Simpson intersection,
member-err propagation and bootstrap determinism/inflation.
(e) 2026-12-02 audits (82c8418d, 6ddbc88c, 3b175ead) -> PHASE I production:
fraction errors are TEfficiency Clopper-Pearson (ROOT.Math.beta_quantile;
asymmetric *_err_low/*_err_up everywhere); bkg/clean ratio bands are the
DIRECTIONAL Newcombe/MOVER-R Fieller closed form (zero numerator kept as
ratio 0 with one-sided band; unbounded CI keeps the point estimate);
compare.py scalar ratio/diff *_err columns = max(low,up) after fixing the
diff dead store. Full REFRESH=1 sweep (16 tables, 8 comparisons, 110
figures, parity integer-exact, 0 skipped): point values bit-identical to
Phase H - only the uncertainty representation changed.
(f) 2026-12-03 low-p acceptance question resolved as OPT-A (docs only):
raw-hit acceptance is hit-availability, not reconstructability; the
curler inflation at p<~0.25 GeV (median 9 hits over mean ~1 collection)
is accepted by design because acceptance x efficiency =
efficiency_absolute - the quantity that matters - already tends to 0
there (measured 0.000-0.034, nonzero only |eta|<0.5). Per-collection
floor evaluated (kills ~99 % of good tracks; 3 silicon collections max
centrally) and declined; cellID layer dedup stays out of scope. No code
or numbers changed (canonical remains c9364573).
(g) 2026-12-21 prompt-primary variant (`--prompt-primary`, default
dr <= 1.0 mm, |dz| <= 1.0 mm from the event collision PV = genStatus==4
beam endpoint -> genStatus==21 endpoint -> genStatus==1 median; removes
~7.3 % displaced weak-decay daughters while keeping sub-mm charm decays):
added alongside the canonical outputs in `output/prompt_primary/` and
`output/plot_tracking_prompt_primary/` without modifying `output/`.
In `fake-rate`, genuine matches (w > 0.5) to non-prompt truth particles
(GEANT4 secondaries, displaced weak decays, overlaid beam-bkg particles)
are excluded from BOTH numerator and denominator (`n_non_prompt_tracks_excluded`),
keeping `is_fake` strictly defined as pattern-recognition ghosts (w <= 0.5);
`io.drop_skipped_files` aligns all tables across skipped files; figure titles
carry `[prompt primary]`; `manual_QA.py` and `check_qa_parity.py` mirror
`--prompt-primary` for integer-exact parity.
