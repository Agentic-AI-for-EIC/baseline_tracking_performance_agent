"""Central configuration for trkperf.

Every tunable number or path template used anywhere in this package lives
here. If you need to change a threshold, a bin edge, or where the data comes
from, change it in this file — the rest of the package reads from here, it
does not hardcode its own copies.

See AGENTS.md at the project root for the physics justification behind each
choice below.
"""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------------------
# Species in scope, keyed by name -> PDG code (PDG convention: particle and
# antiparticle have opposite-sign codes). Extend this dict to add a species;
# every metric module iterates over it, nothing else needs to change.
# ---------------------------------------------------------------------------
SPECIES: dict[str, int] = {
    "e-": 11,
    "e+": -11,
    "pi+": 211,
    "pi-": -211,
    "K+": 321,
    "K-": -321,
    "proton": 2212,
    "antiproton": -2212,
}

# Reverse lookup (PDG code -> species name), built once at import time.
PDG_TO_SPECIES: dict[int, str] = {pdg: name for name, pdg in SPECIES.items()}

# ---------------------------------------------------------------------------
# Binning. pT is log-spaced because tracking performance varies over orders
# of magnitude in momentum; eta is linear because detector acceptance is
# roughly uniform in bin width across the covered range.
# ---------------------------------------------------------------------------
# 9 edges -> 8 bins, spanning the momenta actually produced in these
# campaigns (roughly 0.1-20 GeV for DIS final-state particles at 10x100).
PT_BIN_EDGES: np.ndarray = np.logspace(np.log10(0.1), np.log10(20.0), 9)

# Total-momentum bins (2026-10: all performance tables/plots bin in p, not
# pT). 9 edges -> 8 log-spaced bins, 0.1-100 GeV: the top reaches the beam
# momentum of forward protons; thinly populated high bins are reported as
# insufficient statistics, never merged away.
P_BIN_EDGES: np.ndarray = np.logspace(np.log10(0.1), np.log10(100.0), 9)

# 0.5-wide eta bins spanning the central + far-forward/backward acceptance.
ETA_BIN_EDGES: np.ndarray = np.arange(-4.0, 4.01, 0.5)

# Barrel/endcap split used for every per-region table and figure (tracking
# AND PID): an eta bin belongs to the barrel when |bin centre| < this value,
# otherwise to the forward/backward endcap. 1.5 is the grid edge nearest the
# nominal ePIC barrel coverage (|eta| < ~1.65; endcaps cited from |eta| 1.5)
# and it is MEASURED, not assumed: in the 26.07.1 clean sample the barrel
# collections still fire at 76-93 % in the |eta| 1.0-1.5 bin
# (VertexBarrel 93, MPGDBarrel ~94, OuterMPGD 76, TOFBarrel 90 %) and die off
# between 1.5 and 2.0, while BackwardMPGD starts near -1.5 and ForwardMPGD /
# TOFEndcap near +2.0. The previous split at 1.0 sent that barrel-covered
# 1.0-1.5 slab to the endcap rule, where at most one collection (TrackerEndcap)
# can fire - an artefact ("the eta = -1.25 hole", PLAN.md 8.5), not physics.
# Must sit on an ETA_BIN_EDGES edge so no bin straddles the split.
BARREL_ETA_MAX: float = 1.5

# ---------------------------------------------------------------------------
# Truth-reco matching (CentralCKFTrackAssociations.weight).
# ---------------------------------------------------------------------------
# A track/particle pair is a genuine match only if the association weight (the
# fraction of the track's hits that came from that truth particle) is STRICTLY
# greater than this value - a strict majority. 0.5 = "more than half the
# track's hits are from this particle". Strict (>) rather than >= matters for
# the exact-tie case: because a track's association weights sum to <= 1, no
# two particles can both exceed 0.5, so a strict majority guarantees at most
# one owner per track (no double counting) and a perfectly 50/50-shared track
# (e.g. 3/6 + 3/6) is treated as a fake rather than attributed to either.
MATCH_WEIGHT_THRESHOLD: float = 0.5

# ---------------------------------------------------------------------------
# Acceptance (criterion change 2026-10-16): a truth particle is in acceptance
# when it leaves >= ACCEPTANCE_MIN_HITS INDIVIDUAL truth hits in its region's
# tracking collections AND >= ACCEPTANCE_MIN_SILICON_HITS of them in silicon
# (the SVT). The silicon floor mirrors the reconstruction: the CKF needs a
# >= 3-hit silicon seed to start tracking, so a particle whose hits live only
# in gaseous/timing detectors is not reconstructible regardless of count.
# (This replaces the old collection-proxy rule ">= N of M collections fired",
# which the previous comment itself flagged as too coarse.)
# ---------------------------------------------------------------------------
ACCEPTANCE_MIN_HITS: int = 4
ACCEPTANCE_MIN_SILICON_HITS: int = 3

#: The three silicon (MAPS/SVT) truth-hit collections.
SILICON_TRACKING_TRUTH_HIT_COLLECTIONS: tuple[str, ...] = (
    "SiBarrelHits",
    "VertexBarrelHits",
    "TrackerEndcapHits",
)

# ---------------------------------------------------------------------------
# Reconstructed-side hit composition - the SAME 4/3 rule as truth acceptance,
# applied to reconstructed tracks (reco.read_reco_track_hit_counts), and the
# default of --min-reco-hits / --min-reco-si-hits on fake-rate, resolution and
# efficiency runs (0 = explicitly off).
# A CentralCKFTracks track carries tracker measurement hits plus TOF timing
# objects; the reader walks
#   CentralCKFTracks.measurements -> <tracker measurement collection> -> *_RecHits
# and classifies each underlying hit by its source collection (resolved through
# the per-file podio_metadata collection registry). To agree with the truth
# rule, the classification is REGION-SCOPED: each region counts exactly its
# TRACKING_REGIONS collections' reco counterparts, and silicon is the region's
# silicon subset (endcap regions count TOFEndcap + the barrel silicon a
# transition track really crosses; central counts its 7 tracker collections
# plus TOFBarrel). The endcap membership is derived from TRACKING_REGIONS, so it
# changes automatically with the truth sets.
# The 26.07.1 reco collection names below were verified live via the podio
# registry (hit sources seen by CentralCKFTracks measurements).
# ---------------------------------------------------------------------------
#: Default reco-track quality floor (0 at the call site disables the cut).
RECO_MIN_HITS: int = 4
RECO_MIN_SILICON_HITS: int = 3

#: truth-hit collection -> the reconstructed hit collection(s) of the same
#: detector system. Exact names win; otherwise every token (case-insensitive)
#: must appear in the reco collection name, so a renamed production is still
#: matched (this is what generalises "TrackerEndcapHits" to
#: "SiEndcapTrackerRecHits").
RECO_HIT_COLLECTION_MAP: dict[str, dict] = {
    "SiBarrelHits":       {"exact": ("SiBarrelTrackerRecHits",), "tokens": ("barrel",)},
    "VertexBarrelHits":   {"exact": ("SiBarrelVertexRecHits",),  "tokens": ("barrel", "vertex")},
    "TrackerEndcapHits":  {"exact": ("SiEndcapTrackerRecHits",), "tokens": ("endcap", "tracker")},
    "MPGDBarrelHits":     {"exact": ("MPGDBarrelRecHits",),      "tokens": ("mpgd", "barrel"),
                           "not": ("outer",)},
    "OuterMPGDBarrelHits": {"exact": ("OuterMPGDBarrelRecHits",), "tokens": ("outer", "mpgd", "barrel")},
    "BackwardMPGDEndcapHits": {"exact": ("BackwardMPGDEndcapRecHits",),
                               "tokens": ("backward", "mpgd")},
    "ForwardMPGDEndcapHits": {"exact": ("ForwardMPGDEndcapRecHits",),
                              "tokens": ("forward", "mpgd")},
    "TOFEndcapHits":      {"exact": ("TOFEndcapClusterHits", "TOFEndcapRecHits"),
                           "tokens": ("tof", "endcap")},
    "TOFBarrelHits":      {"exact": ("TOFBarrelClusterHits",
                                     "TOFBarrelRecHits"),
                           "tokens": ("tof", "barrel")},
}

#: Reconstructed silicon hit collections (26.07.1, verified live). Kept for
#: documentation; the silicon test below derives from the truth silicon names.
SILICON_RECO_HIT_COLLECTIONS: tuple[str, ...] = (
    "SiBarrelTrackerRecHits",
    "SiBarrelVertexRecHits",
    "SiEndcapTrackerRecHits",
)


def _reco_maps_to(reco_name: str, truth_name: str) -> bool:
    """Does reconstructed hit collection ``reco_name`` belong to the detector
    system whose truth hits are ``truth_name``?"""
    spec = RECO_HIT_COLLECTION_MAP.get(truth_name)
    if spec is None:
        return False
    if reco_name in spec["exact"]:
        return True
    low = reco_name.lower()
    toks = spec["tokens"]
    return bool(toks) and all(t in low for t in toks) \
        and not any(n in low for n in spec.get("not", ()))


def reco_hit_collections(region: str) -> tuple[set[str], set[str]]:
    """(tracking, silicon) sets of reconstructed hit collection names for a
    truth tracking region - the reco-side mirror of ``TRACKING_REGIONS``.

    Unknown reco collections resolve to NEITHER set (they are then reported
    once per run by the reader rather than silently counted).
    """
    collections = TRACKING_REGIONS[region]["collections"]
    tracking: set[str] = set()
    silicon: set[str] = set()
    for truth_name in collections:
        spec = RECO_HIT_COLLECTION_MAP.get(truth_name, {"exact": ()})
        tracking.update(spec["exact"])
        if truth_name in SILICON_TRACKING_TRUTH_HIT_COLLECTIONS:
            silicon.update(spec["exact"])

    def resolve(name: str) -> None:
        for truth_name in collections:
            if _reco_maps_to(name, truth_name):
                tracking.add(name)
                if truth_name in SILICON_TRACKING_TRUTH_HIT_COLLECTIONS:
                    silicon.add(name)
                return

    for name in SILICON_RECO_HIT_COLLECTIONS:
        resolve(name)
    return tracking, silicon


def is_silicon_reco_hit(collection_name: str) -> bool:
    """True if a reconstructed hit collection is a silicon tracker system.

    Exact names are the documented silicon map entries. For renamed
    productions a token match counts only if the name also carries the
    campaign's silicon marker ("Si" prefix) - without it the barrel tokens
    cannot tell SiBarrel from OuterMPGDBarrel, and guessing is worse than
    reporting the name as unknown (which the reader does).
    """
    low = collection_name.lower()
    for truth_si in SILICON_TRACKING_TRUTH_HIT_COLLECTIONS:
        spec = RECO_HIT_COLLECTION_MAP.get(truth_si, {"exact": ()})
        if collection_name in spec["exact"]:
            return True
        toks = spec["tokens"]
        if toks and low.startswith("si") and all(t in low for t in toks) \
                and not any(n in low for n in spec.get("not", ())):
            return True
    return False


#: The central region's truth-hit set: the 7 tracker systems PLUS the barrel
#: TOF (2026-11 decision: TOF hits count toward the >=4 total in their own
#: region - TOFBarrelHits here, TOFEndcapHits in the endcap sets; never
#: toward the >=3-silicon floor). Measured impact is ~0.04 % of barrel
#: particles pivotal, all with ~1 % match rates.
CENTRAL_TRACKING_TRUTH_HIT_COLLECTIONS: tuple[str, ...] = (
    "SiBarrelHits",
    "VertexBarrelHits",
    "TrackerEndcapHits",
    "MPGDBarrelHits",
    "OuterMPGDBarrelHits",
    "BackwardMPGDEndcapHits",
    "ForwardMPGDEndcapHits",
    "TOFBarrelHits",
)

# ---------------------------------------------------------------------------
# Tracking regions (see PLAN.md 4.1). The central CKF reconstructs endcap
# tracks, so no new reconstruction chain is needed - but each region counts
# hits in the detector systems a track in that region can ACTUALLY traverse.
# The acceptance test is the global >= ACCEPTANCE_MIN_HITS total /
# >= ACCEPTANCE_MIN_SILICON_HITS silicon rule above, applied to the region's
# collection set.
# The endcap sets include the barrel silicon (SiBarrelHits, VertexBarrelHits):
# the vertex barrel reaches |eta|~2.9, so transition tracks at
# 1.5<|eta|<~2.9 genuinely seed on barrel + endcap silicon, and CKF really
# reconstructs them. Counting barrel hits there keeps truth acceptance and
# the reco-side floor consistent with the reconstruction (so
# efficiency_absolute <= acceptance and is not deflated ~6-7pp in the
# (1.5,2.0] bin); above |eta|~2.9 no barrel hits exist, so the added
# collections simply contribute 0.
# ---------------------------------------------------------------------------
TRACKING_REGIONS: dict[str, dict] = {
    "central": {
        "collections": CENTRAL_TRACKING_TRUTH_HIT_COLLECTIONS,
        "min_hits": ACCEPTANCE_MIN_HITS,            # 4
        "min_silicon_hits": ACCEPTANCE_MIN_SILICON_HITS,  # 3
    },
    "backward": {
        "collections": (
            "VertexBarrelHits",
            "SiBarrelHits",
            "BackwardMPGDEndcapHits",
            "TrackerEndcapHits",
            "TOFEndcapHits",
        ),
        "min_hits": ACCEPTANCE_MIN_HITS,
        "min_silicon_hits": ACCEPTANCE_MIN_SILICON_HITS,
    },
    "forward": {
        # Everything a forward track traverses: barrel silicon (vertex barrel
        # reaches |eta|~2.9) + endcap silicon disks + forward MPGD + FTOF.
        # The far-forward spectrometer stations (ForwardOffM, Roman Pots) are
        # deliberately NOT part of endcap acceptance - a separate detector.
        "collections": (
            "VertexBarrelHits",
            "SiBarrelHits",
            "ForwardMPGDEndcapHits",
            "TrackerEndcapHits",
            "TOFEndcapHits",
        ),
        "min_hits": ACCEPTANCE_MIN_HITS,
        "min_silicon_hits": ACCEPTANCE_MIN_SILICON_HITS,
    },
}

# ---------------------------------------------------------------------------
# Statistics floor: a (p, eta[, species]) bin with fewer raw entries than
# this is reported as "insufficient statistics" rather than a number, per
# AGENTS.md's Definition of done.
# ---------------------------------------------------------------------------
MIN_ENTRIES_PER_BIN: int = 50

# ---------------------------------------------------------------------------
# Momentum-resolution fit: the Gaussian core is fit over +/- this many
# "reasonable" multiples of a first-pass robust width estimate, to stay
# clear of non-Gaussian tails (bremsstrahlung, hard scattering, mis-fits)
# without needing a hand-tuned window per bin.
# ---------------------------------------------------------------------------
RESOLUTION_FIT_HIST_RANGE: tuple[float, float] = (-0.5, 0.5)  # in Delta(p)/p
RESOLUTION_FIT_HIST_BINS: int = 100
#: Per-bin error bars resample the WHOLE two-pass protocol this many times
#: (seeded from the data hash -> deterministic reruns) and take
#: sigma_err = max(bootstrap scatter, sigma/sqrt(2 n_core)). MC (2026-12-01)
#: showed the analytic bound is ~1.2-1.45x optimistic once non-Gaussian tails
#: exist: the extra scatter is pass-2 window jitter driven by the tail
#: fraction, which a within-window kurtosis correction cannot see.
#: 0 disables the bootstrap (pure analytic bound).
RESOLUTION_FIT_BOOTSTRAP: int = 40

#: Confidence level for the binomial fraction errors (acceptance,
#: efficiency, fake rate, confusion). Interval method: TEfficiency's
#: Clopper-Pearson ("C") central Beta interval - asymmetric near 0 and 1,
#: never zero-width at k=0 or k=n (exact at the far edge by construction).
BINOMIAL_CL: float = 0.95
RESOLUTION_FIT_CORE_SIGMA: float = 3.0  # refit window = +/- N * first-pass sigma
# Physical upper bound on the reported resolution: sigma on
# Delta(p)/p = (p_reco - p_truth) / p_truth. A width of 1.0 means a 100%
# resolution; anything >= that is unphysical (the reconstructed p is
# uncorrelated with truth / a diverged fit) and must be flagged rather than
# reported as a real measurement. The ROOT Gaussian fit constrains sigma to
# [0, RESOLUTION_MAX_SIGMA]; a fit hitting the upper bound is treated as
# non-converged.
RESOLUTION_MAX_SIGMA: float = 1.0

#: Prompt-primary truth vertex cut defaults (mm, matching MCParticles.vertex.*),
#: measured relative to each event's true primary collision vertex:
#:   1. generatorStatus == 4 beam-particle endpoint (set directly by the EIC
#:      Afterburner to the smeared collision PV; background beam particles use
#:      status >= 2000, never 4; verified 0.00 mm spread on 7,045 clean + 990
#:      bkg events),
#:   2. generatorStatus == 21 hard-parton endpoint (or vertex if endpoint is
#:      absent),
#:   3. event median of generatorStatus == 1 vertices (gun / synthetic fallback).
#: Only applied when --prompt-primary (or --max-vtx-dr / --max-vtx-dz) is
#: passed; default runs remain generatorStatus == 1 with no vertex cut.
PROMPT_PRIMARY_MAX_DR_MM: float = 1.0
PROMPT_PRIMARY_MAX_DZ_MM: float = 1.0

# ---------------------------------------------------------------------------
# Dataset registry. Two sample "types": clean (Type 1) and the beam-induced
# background overlay (Type 2). File paths are resolved at run time via the
# rucio MCP server (list_dids / list_files / list_file_replicas) - what's
# recorded here is the *registry* of where to look and in what order to
# escalate statistics, not a literal file list.
# ---------------------------------------------------------------------------
DATASETS: dict[str, dict] = {
    "clean": {
        # WARNING (2026-09-25): the JLab /volatile 26.02.0 copies below are
        # PURGED (tape-only at JLAB-TAPE-SE) - unavailable. The reproducible
        # clean side of the primary comparison is "clean26071". Kept only as the
        # historical full-statistics registry entry; not in DATASET_TAG_PAIRS.
        "label": "Type 1: clean (no beam background) [26.02.0 /volatile PURGED]",
        "campaign": "26.02.0",
        "did": "epic:/RECO/26.02.0/epic_craterlake/DIS/NC/10x100/minQ2=1",
        "xrootd_prefix": "root://dtn-eic.jlab.org:1094//volatile/eic/EPIC/RECO/26.02.0"
        "/epic_craterlake/DIS/NC/10x100/minQ2=1",
        # Only one minQ2 tier exists/was requested for this sample - it does
        # not escalate across minQ2, only across file count within minQ2=1.
        "min_q2_tiers": [1],
        "files_available": {1: 4609},
        "events_per_file": {1: 1083},
        "start_n_files": 150,
    },
    "bkg_mixed": {
        "label": "Type 2: +beam-induced background (Bkg_Exact1S_2us/GoldCt/10um)",
        "campaign": "26.07.1",
        "did_template": (
            "epic:/RECO/26.07.1/epic_craterlake/Bkg_Exact1S_2us/GoldCt/10um"
            "/DIS/NC/10x100/minQ2={min_q2}"
        ),
        "xrootd_prefix_template": (
            "root://hpceph-xrootd.twgrid.org:1094//cephfs/epic/RECO/26.07.1"
            "/epic_craterlake/Bkg_Exact1S_2us/GoldCt/10um/DIS/NC/10x100/minQ2={min_q2}"
        ),
        # Escalation order: exhaust minQ2=1 first (it is what Type 1 uses),
        # then widen to the harder bins only if still statistics-limited.
        "min_q2_tiers": [1, 10, 100, 1000],
        "files_available": {1: 1463, 10: 902, 100: 547, 1000: 551},
        # Only minQ2=1 events/file was actually verified with uproot; the
        # other tiers are assumed similar (background overlay dominates the
        # per-event data volume regardless of the hard-scatter minQ2).
        "events_per_file": {1: 99, 10: 99, 100: 99, 1000: 99},
        "start_n_files": {1: 200, 10: 0, 100: 0, 1000: 0},
    },
    # ------------------------------------------------------------------
    # Same-campaign reproduction pair (2026-09-25): BOTH sides from
    # campaign 26.07.1, served from a local copy on gautschi.rcac.purdue
    # (.edu) through an ssh-tunnelled xrootd daemon (root://localhost:1294//
    # <absolute scratch path>; daemon bound to 127.0.0.1 only, tunnel with
    # `ssh -N -L 1294:127.0.0.1:1294 gautschi.rcac.purdue.edu`). This removes
    # the 26.02.0-vs-26.07.1 production difference from the clean-vs-
    # background comparison entirely. Replaces the purged JLab /volatile
    # Type 1 sample (26.02.0 is now tape-only).
    # ------------------------------------------------------------------
    "clean26071": {
        "label": "Type 1 reproduction: clean, SAME campaign 26.07.1 (local ssh copy)",
        "campaign": "26.07.1",
        "did": "epic:/RECO/26.07.1/epic_craterlake/DIS/NC/10x100/minQ2=1",
        "xrootd_prefix": (
            "root://localhost:1294//scratch/gautschi/wxie/eIC_data_small_set/clean"),
        "min_q2_tiers": [1],
        "files_available": {1: 300},
        "events_per_file": {1: 1409},
        "start_n_files": 300,
    },
    "bkg26071": {
        "label": "Type 2 reproduction: +background, campaign 26.07.1 (local ssh copy)",
        "campaign": "26.07.1",
        "did": ("epic:/RECO/26.07.1/epic_craterlake/Bkg_Exact1S_2us/GoldCt/10um"
                "/DIS/NC/10x100/minQ2=1"),
        "xrootd_prefix": (
            "root://localhost:1294//scratch/gautschi/wxie/eIC_data_small_set/bkg/reco"),
        "min_q2_tiers": [1],
        "files_available": {1: 500},
        "events_per_file": {1: 99},
        "start_n_files": 500,
    },
}

# Local, network-free reference files (symlinked into data/dataset_small/)
# for fast development/debugging before touching the grid.
LOCAL_REFERENCE_FILES: dict[str, str] = {
    "clean": "data/dataset_small/signal/RECO/"
    "pythia8NCDIS_10x100_minQ2=1_beamEffects_xAngle=-0.025_hiDiv_1.0004.eicrecon.edm4eic.root",
    "bkg_mixed": "data/dataset_small/signal_BKG_mix/RECO/"
    "pythia8NCDIS_10x100_minQ2=1_beamEffects_xAngle=-0.025_hiDiv_1.2631.eicrecon.edm4eic.root",
}
