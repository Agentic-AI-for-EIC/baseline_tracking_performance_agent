"""manual_QA.py -- hand-check tracking performance on ONE file, in plain code.

Usage:
    python3 manual_QA.py <file.root> [outdir] [n_dump]

What it does (the same physics as trkperf, with all packaging stripped):
  0. prints the first n_dump events (default 2) as plain text - truth
     particles, their hit counts, reco tracks and associations - so a
     reader can eyeball the whole chain without reading any code,
  1. reads truth particles, truth-hit links, reco tracks and associations,
  2. splits truth particles into 3 detector regions by truth eta,
   3. applies the acceptance rule to each region's own collection set:
      >= 4 INDIVIDUAL truth hits, >= 3 of them in silicon (the CKF seed)
          barrel          (|eta| < 1.5) : 7 central collections + TOFBarrel
          backward endcap (eta < -1.5)  : {VertexBarrel, SiBarrel,
                                           BackwardMPGD, TrackerEndcap, TOF}
          forward endcap  (eta > +1.5)  : {VertexBarrel, SiBarrel,
                                           ForwardMPGD, TrackerEndcap, TOF}
      the silicon subset is the region's collections that are silicon - all
      three silicon systems in every region (option B: the endcap sets
      include the barrel silicon transition tracks really cross).
   4. matches truth <-> reco at STRICT-majority association weight > 0.5
      (best match wins), and requires the RECONSTRUCTED track to carry the
      same 4/3 hit floor as truth acceptance - >= 4 hits of the track's own
      region's tracking collections (TOF hits count in their own region:
      endcap TOF in the endcaps, barrel TOF in the barrel), >= 3 of them
      silicon in that region (walks
      CentralCKFTracks.measurements -> tracker measurements -> *_RecHits via
      the podio registry, mirroring trkperf.reco.read_reco_track_hit_counts),
   5. draws one plot per region: acceptance & efficiency vs p (the
      per-p-bin resolution core widths + tail fraction are in the figure
      title); prints per-region RAW INTEGER totals ("QA-INTS ..." lines, for
      exact machine comparison against trkperf via check_qa_parity.py) and
      a file-wide fake rate (no plot - a fake has no truth species/region).

Conventions deliberately identical to trkperf: primaries only
(generatorStatus == 1), 8 species, (lo, hi] bins over momentum p (0.1, 100]
and eta (-4, 4], region by eta-bin centre, STRICT majority weight > 0.5 with
the single best association winning, individual-hit acceptance counts, and
the reco-track 4/3 hit cut on fake rate / efficiency / resolution
(0 with --no-reco-cut to disable). Deliberately simpler: 7 wide p bins,
geometric bin centres, per-p-bin MAD core widths instead of the ROOT
Gaussian-core fit, per-bin acceptance points hidden below 5 entries and
per-bin efficiency below 5 IN-ACCEPTANCE entries (trkperf uses 50 for both),
with the bin's n= printed in grey.

Only dependency besides the standard scientific stack: uproot.
"""

import os
import sys
import time

import matplotlib

matplotlib.use("Agg")  # no display needed; write PNGs straight to disk
import matplotlib.pyplot as plt
import numpy as np
import awkward as ak
import uproot

# --------------------------------------------------------------------------
# Binning and cuts (kept tiny on purpose: this is a QA macro, not a paper)
# --------------------------------------------------------------------------
# Momentum bins cover the WHOLE analysis phase space (0.1-100 GeV, same as
# trkperf), so every plotted particle lands in the bin it belongs to -
# nothing is folded into an edge bin.
P_EDGES = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 20.0, 100.0])  # GeV
P_CENTERS = np.sqrt(P_EDGES[:-1] * P_EDGES[1:])                  # log centres
MATCH_WEIGHT = 0.5  # a match is genuine if >= half the track hits agree
# Phase space shared with trkperf: p in (0.1, 100], eta in (-4, 4]; rows
# outside are dropped, not clipped (trkperf/binning.py::assign_bins does
# the same via pd.cut -> NaN).
P_MIN, P_MAX = P_EDGES[0], P_EDGES[-1]

# Acceptance (trkperf/config.py, 2026-10): >= 4 INDIVIDUAL truth hits in a
# region's collection set, >= 3 of them in its silicon subset - the CKF
# 3-hit seed requirement. Counts are raw hit entries (multiplicity), not
# distinct collections.
ACCEPTANCE_MIN_HITS = 4
ACCEPTANCE_MIN_SILICON_HITS = 3
SILICON_COLLECTIONS = {"SiBarrelHits", "VertexBarrelHits", "TrackerEndcapHits"}

# Region of a particle = region of its 0.5-wide eta BIN CENTRE (|centre| <
# BARREL_ETA_MAX is barrel), identical to trkperf.report.eta_region.
# BARREL_ETA_MAX mirrors trkperf.config.BARREL_ETA_MAX (kept as a literal so
# this macro stays standalone - change both together). It sits on a bin
# edge, so no bin straddles the split.
BARREL_ETA_MAX = 1.5
# Bin edges are (lo, hi], so a particle exactly at eta = -1.5 is backward and
# exactly at +1.5 is barrel: every particle has exactly one region (no gap,
# no double count) and boundaries cannot drift from the production
# convention.
ETA_EDGES = np.arange(-4.0, 4.01, 0.5)


def eta_bin_centre(eta):
    """Centre of the (lo, hi] eta bin; NaN outside [-4, 4]."""
    # searchsorted(side='left')-1 reproduces pd.cut's (lo, hi] exactly,
    # including x == an edge value; digitize(right=True) misplaces those.
    i = np.searchsorted(ETA_EDGES, eta, side='left') - 1
    centre = 0.5 * (ETA_EDGES[:-1] + ETA_EDGES[1:])
    ok = (i >= 0) & (i < len(centre))
    return np.where(ok, centre[np.clip(i, 0, len(centre) - 1)], np.nan)


# region -> (eta selector, hit collections). The acceptance thresholds are the
# global ACCEPTANCE_MIN_HITS / ACCEPTANCE_MIN_SILICON_HITS above, applied to
# the region's collections resp. its silicon subset (collections & SILICON_...).
REGIONS = {
    "barrel": (
        lambda eta: np.abs(eta_bin_centre(eta)) < BARREL_ETA_MAX,
        ["SiBarrelHits", "VertexBarrelHits", "TrackerEndcapHits",
         "MPGDBarrelHits", "OuterMPGDBarrelHits",
         "BackwardMPGDEndcapHits", "ForwardMPGDEndcapHits",
         "TOFBarrelHits"],
    ),
    "backward endcap": (
        lambda eta: eta_bin_centre(eta) < -BARREL_ETA_MAX,
        ["VertexBarrelHits", "SiBarrelHits",
         "BackwardMPGDEndcapHits", "TrackerEndcapHits", "TOFEndcapHits"],
    ),
    "forward endcap": (
        lambda eta: eta_bin_centre(eta) > BARREL_ETA_MAX,
        ["VertexBarrelHits", "SiBarrelHits",
         "ForwardMPGDEndcapHits", "TrackerEndcapHits", "TOFEndcapHits"],
    ),
}

# truth species we care about (PDG -> name); everything else is ignored
WANT_PDG = {11: "e-", -11: "e+", 211: "pi+", -211: "pi-",
            321: "K+", -321: "K-", 2212: "proton", -2212: "antiproton"}

# ---------------------------------------------------------------------------
# RECONSTRUCTED-side hit collections per region - the QA mirror of
# trkperf.config.reco_hit_collections() (26.07.1 names, verified live via the
# podio registry). A track counts toward the 4/3 reco cut only via its OWN
# region's sets: the endcap regions include the TOF endcap hits AND the
# barrel silicon a transition track really crosses (vertex barrel reaches
# |eta|~2.9; option B, mirroring TRACKING_REGIONS); the barrel counts
# TOFBarrel cluster hits toward its total (2026-11: TOF counts in its own
# region on both sides).
# ---------------------------------------------------------------------------
RECO_TRACKING = {
    "barrel": {"SiBarrelTrackerRecHits", "SiBarrelVertexRecHits",
               "SiEndcapTrackerRecHits", "MPGDBarrelRecHits",
               "OuterMPGDBarrelRecHits", "BackwardMPGDEndcapRecHits",
               "ForwardMPGDEndcapRecHits",
               "TOFBarrelClusterHits", "TOFBarrelRecHits"},
    "backward endcap": {"SiBarrelTrackerRecHits", "SiBarrelVertexRecHits",
                        "BackwardMPGDEndcapRecHits", "SiEndcapTrackerRecHits",
                        "TOFEndcapClusterHits", "TOFEndcapRecHits"},
    "forward endcap": {"SiBarrelTrackerRecHits", "SiBarrelVertexRecHits",
                       "ForwardMPGDEndcapRecHits", "SiEndcapTrackerRecHits",
                       "TOFEndcapClusterHits", "TOFEndcapRecHits"},
}
RECO_SILICON = {
    "barrel": {"SiBarrelTrackerRecHits", "SiBarrelVertexRecHits",
               "SiEndcapTrackerRecHits"},
    "backward endcap": {"SiBarrelTrackerRecHits", "SiBarrelVertexRecHits",
                        "SiEndcapTrackerRecHits"},
    "forward endcap": {"SiBarrelTrackerRecHits", "SiBarrelVertexRecHits",
                       "SiEndcapTrackerRecHits"},
}


def reco_track_hit_names(tree, path):
    """{(event, track_idx): [source hit collection names, ...]} or None.

    Walks CentralCKFTracks.measurements -> its measurement collection -> the
    underlying *_RecHits source collections (collectionIDs resolved through
    the file's podio_metadata registry). Measurement objects that ARE hits
    (e.g. TOF endcap cluster hits attached directly) contribute their own
    collection name. Identical structure to trkperf.reco._hit_counts_one_file.
    """
    try:
        # the registry is a sibling of the tree in the FILE, not a branch:
        # reopen the directory (uproot 5.7 TTree has no subscriptable .file).
        with uproot.open(path) as fin:
            reg = fin["podio_metadata/events___CollectionTypeInfo"].array(
                library="ak")
        id2name = {int(cid): nm for cid, nm in zip(
            reg[0]["events___CollectionTypeInfo.collectionID"],
            reg[0]["events___CollectionTypeInfo.name"])}
    except Exception as exc:
        print(f"  NOTE: podio registry unreadable ({type(exc).__name__}: {exc})")
        return None
    try:
        mb_a = tree["CentralCKFTracks/CentralCKFTracks.measurements_begin"].array(library="ak")
        me_a = tree["CentralCKFTracks/CentralCKFTracks.measurements_end"].array(library="ak")
        ri_a = tree["_CentralCKFTracks_measurements/_CentralCKFTracks_measurements.index"].array(library="ak")
        rc_a = tree["_CentralCKFTracks_measurements/_CentralCKFTracks_measurements.collectionID"].array(library="ak")
    except Exception as exc:
        print(f"  NOTE: track->measurement relation unreadable "
              f"({type(exc).__name__}); reco-track hit cut unavailable")
        return None
    # which referenced object collections wrap hits? (have .hits_begin)
    wrapped = {}
    obj_names = {id2name.get(int(c), "") for c in ak.flatten(rc_a).to_list()}
    obj_names.discard("")
    for name in obj_names:
        try:
            wrapped[name] = (
                tree[f"{name}/{name}.hits_begin"].array(library="ak"),
                tree[f"{name}/{name}.hits_end"].array(library="ak"),
                tree[f"_{name}_hits/_{name}_hits.collectionID"].array(library="ak"))
        except Exception:
            continue          # direct-hit collection
    out = {}
    for ev in range(len(mb_a)):
        mb = np.asarray(mb_a[ev], dtype=np.int64)
        me = np.asarray(me_a[ev], dtype=np.int64)
        ri = np.asarray(ri_a[ev], dtype=np.int64)
        rc = np.asarray(rc_a[ev], dtype=np.int64)
        wdata = {nm: (np.asarray(b[ev], dtype=np.int64),
                      np.asarray(e[ev], dtype=np.int64),
                      np.asarray(h[ev], dtype=np.int64))
                 for nm, (b, e, h) in wrapped.items()}
        ids_by_name = {v: k for k, v in id2name.items()}
        wrapped_ids = {ids_by_name[nm] for nm in wdata}
        for t in range(len(mb)):
            names = []
            for j in range(int(mb[t]), int(me[t])):
                ocid = int(rc[j])
                if ocid in wrapped_ids:
                    b_ev, e_ev, h_ev = wdata[id2name.get(ocid, "")]
                    m = int(ri[j])
                    if m >= len(b_ev):
                        continue
                    names.extend(id2name.get(int(h), "") for h in h_ev[b_ev[m]:e_ev[m]])
                else:
                    names.append(id2name.get(ocid, ""))
            out[(ev, t)] = names
    return out


def main(path, outdir, n_dump=2, reco_cut=True, prompt_primary=False,
         max_vtx_dr_mm=1.0, max_vtx_dz_mm=1.0):
    # flaky endpoints (Operation expired): retry the open a few times before
    # giving up - the rest of the script is pure local computation.
    for attempt in range(3):
        try:
            tree = uproot.open(path)["events"]  # "events" is the EDM4eic TTree name
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(5)

    # --- 1. truth particles ------------------------------------------------
    # generatorStatus == 1  <=>  primary particle from the generator
    # library="np": each branch comes back as one object array with one entry
    # per EVENT (each entry itself an array over that event's particles), so
    # [...][ev] below means "this event's particles".
    mc_branches = ["MCParticles/MCParticles.PDG",
                   "MCParticles/MCParticles.generatorStatus",
                   "MCParticles/MCParticles.momentum.x",
                   "MCParticles/MCParticles.momentum.y",
                   "MCParticles/MCParticles.momentum.z"]
    if prompt_primary:
        mc_branches += ["MCParticles/MCParticles.vertex.x",
                        "MCParticles/MCParticles.vertex.y",
                        "MCParticles/MCParticles.vertex.z",
                        "MCParticles/MCParticles.endpoint.x",
                        "MCParticles/MCParticles.endpoint.y",
                        "MCParticles/MCParticles.endpoint.z"]
    mc = tree.arrays(mc_branches, library="np")
    n_ev = len(mc["MCParticles/MCParticles.PDG"])
    prompt_sim_set = set()  # (ev, sim_idx) of ALL prompt genStatus==1 particles
    # flatten to one row per particle, remembering (event, index) for joins
    rows = []  # (event, idx, pdg, pt, eta)
    for ev in range(n_ev):
        pdg = mc["MCParticles/MCParticles.PDG"][ev]
        gen = mc["MCParticles/MCParticles.generatorStatus"][ev]
        px = mc["MCParticles/MCParticles.momentum.x"][ev]
        py = mc["MCParticles/MCParticles.momentum.y"][ev]
        pz = mc["MCParticles/MCParticles.momentum.z"][ev]
        if prompt_primary:
            vx = np.asarray(mc["MCParticles/MCParticles.vertex.x"][ev], dtype=float)
            vy = np.asarray(mc["MCParticles/MCParticles.vertex.y"][ev], dtype=float)
            vz = np.asarray(mc["MCParticles/MCParticles.vertex.z"][ev], dtype=float)
            ex = np.asarray(mc["MCParticles/MCParticles.endpoint.x"][ev], dtype=float)
            ey = np.asarray(mc["MCParticles/MCParticles.endpoint.y"][ev], dtype=float)
            ez = np.asarray(mc["MCParticles/MCParticles.endpoint.z"][ev], dtype=float)
            g_arr = np.asarray(gen)
            m4 = np.where(g_arr == 4)[0]
            m21 = np.where(g_arr == 21)[0]
            m1 = np.where(g_arr == 1)[0]
            if len(m4):
                pvx, pvy, pvz = ex[m4[0]], ey[m4[0]], ez[m4[0]]
            elif len(m21):
                pvx, pvy, pvz = ex[m21[0]], ey[m21[0]], ez[m21[0]]
            elif len(m1):
                pvx, pvy, pvz = float(np.median(vx[m1])), float(np.median(vy[m1])), float(np.median(vz[m1]))
            else:
                pvx = pvy = pvz = np.nan
            for idx1 in m1:
                dr = float(np.hypot(vx[idx1] - pvx, vy[idx1] - pvy))
                dz = abs(float(vz[idx1] - pvz))
                if dr <= max_vtx_dr_mm and dz <= max_vtx_dz_mm:
                    prompt_sim_set.add((ev, int(idx1)))
        for i, (p, g) in enumerate(zip(pdg, gen)):
            if g != 1 or p not in WANT_PDG:
                continue
            if prompt_primary and (ev, int(i)) not in prompt_sim_set:
                continue
            pt = float(np.hypot(px[i], py[i]))
            ptot = float(np.sqrt(px[i] ** 2 + py[i] ** 2 + pz[i] ** 2))
            if ptot <= 0:
                continue
            # clip guards float roundoff pushing pz/ptot a hair outside
            # [-1, 1], where arccos would return NaN for a valid track
            theta = np.arccos(np.clip(pz[i] / ptot, -1.0, 1.0))
            eta = -np.log(np.tan(theta / 2.0))
            rows.append((ev, i, p, pt, ptot, float(eta)))
    # structured array: each row keeps (event, index) so later joins need no
    # extra bookkeeping - position i within the event IS the MCParticles index
    # that the hit/match relations point at
    truth = np.array(rows, dtype=[("event", int), ("idx", int), ("pdg", int),
                                 ("pt", float), ("p", float), ("eta", float)])
    print(f"primaries of interest: {len(truth)} in {n_ev} events")

    # --- 2. truth-hit counts (individual hits) -----------------------------
    # _<Collection>_particle.index lists, per hit, which MCParticles entry
    # made it.  One entry == one individual hit, so counting entries per
    # (particle, collection) is exactly trkperf.truth.read_truth_hit_counts.
    hit_by_particle = {}  # (event, idx) -> {collection: n_hits}
    missing = set()  # collections absent/unreadable in this file
    for coll in {c for _, cols in REGIONS.values() for c in cols}:
        branch = f"_{coll}_particle/_{coll}_particle.index"
        try:
            # library="ak" (not "np") because these are jagged int lists
            # (one per event, variable length) - awkward handles that natively
            data = tree.arrays(branch, library="ak")
            # uproot hands back one record per event keyed by branch name:
            # take the field to get the plain jagged int array
            arr = data[branch] if branch in data.fields else data
        except Exception as exc:  # campaign without this collection: 0 hits
            print(f"  NOTE {coll} unreadable ({type(exc).__name__}); counts 0")
            missing.add(coll)
            continue
        # jagged per-event index lists (plain ints, or {index, ...}
        # records on some productions - take ["index"] then).
        # `items or []`: events with no hits give an empty (or missing) list.
        for ev, items in enumerate(ak.to_list(arr)):
            for it in items or []:
                j = it["index"] if isinstance(it, dict) else it
                # int(): normalize uproot's int32 to plain Python ints so all
                # dict keys below have one identical type
                key = (ev, int(j))
                per = hit_by_particle.setdefault(key, {})
                per[coll] = per.get(coll, 0) + 1

    # --- 3. reco tracks ----------------------------------------------------
    # NOTE: CentralCKFTracks.momentum is all zeros in these files; the real
    # momentum lives in CentralCKFTrackParameters (qOverP, theta, phi).
    par = tree.arrays(["CentralCKFTrackParameters/CentralCKFTrackParameters.qOverP",
                       "CentralCKFTrackParameters/CentralCKFTrackParameters.theta",
                       "CentralCKFTrackParameters/CentralCKFTrackParameters.phi"],
                      library="np")
    reco_p = {}  # (event, track idx) -> (p, eta); finite values only
    track_eta = {}  # (event, track idx) -> eta from theta (even if p unmeasurable)
    for ev in range(n_ev):
        # np.asarray(..., dtype=float): the per-event entries are object
        # arrays; this makes them real float vectors for the math below
        q = np.asarray(par["CentralCKFTrackParameters/CentralCKFTrackParameters.qOverP"][ev],
                       dtype=float)
        th = np.asarray(par["CentralCKFTrackParameters/CentralCKFTrackParameters.theta"][ev],
                        dtype=float)
        # qOverP = charge/momentum, so p = 1/|qOverP|; qOverP == 0 would mean
        # infinite momentum (perfectly straight track) -> NaN, filtered next
        p = np.where(np.abs(q) > 0, 1.0 / np.abs(q), np.nan)
        # theta = 0 gives tan(0/2) = 0 and -log(0) = +inf: a forward-going
        # track with formally infinite eta; errstate keeps it quiet and the
        # isfinite filter below drops it (trkperf counts these separately)
        with np.errstate(divide="ignore", invalid="ignore"):
            eta = -np.log(np.tan(th / 2.0))
        for i, (v, e) in enumerate(zip(p, eta)):
            if np.isfinite(e):
                track_eta[(ev, i)] = float(e)
            if np.isfinite(v) and np.isfinite(e):
                reco_p[(ev, i)] = (float(v), float(e))

    # --- 4. associations ---------------------------------------------------
    # best match per truth particle AND per reco track (highest weight wins;
    # both directions are needed: efficiency matches truth->reco, the fake
    # rate matches reco->truth - exactly like trkperf/matching.py)
    best = {}  # (event, sim_idx) -> (weight, rec_idx), highest weight wins
    best_track = {}  # (event, rec_idx) -> weight, highest weight wins
    best_track_sim = {}  # (event, rec_idx) -> sim_idx of that best match
    try:
        a = tree.arrays(["CentralCKFTrackAssociations/CentralCKFTrackAssociations.weight",
                         "_CentralCKFTrackAssociations_rec/_CentralCKFTrackAssociations_rec.index",
                         "_CentralCKFTrackAssociations_sim/_CentralCKFTrackAssociations_sim.index"],
                        library="np")
        for ev in range(n_ev):
            w = a["CentralCKFTrackAssociations/CentralCKFTrackAssociations.weight"][ev]
            r = a["_CentralCKFTrackAssociations_rec/_CentralCKFTrackAssociations_rec.index"][ev]
            s = a["_CentralCKFTrackAssociations_sim/_CentralCKFTrackAssociations_sim.index"][ev]
            for ww, rr, ss in zip(w, r, s):
                key = (ev, int(ss))
                # strict > : on an exact weight tie the FIRST association in
                # file order wins - identical to trkperf's stable sort +
                # drop_duplicates(keep="first") (verified on real files)
                if key not in best or ww > best[key][0]:
                    best[key] = (float(ww), int(rr))
                tkey = (ev, int(rr))
                if tkey not in best_track or ww > best_track[tkey]:
                    best_track[tkey] = float(ww)
                    best_track_sim[tkey] = int(ss)
    except Exception as exc:
        # Not recoverable: without associations every truth particle looks
        # unmatched (efficiency 0) and every track fake (fake rate 100%).
        raise SystemExit(
            "manual_QA: cannot read CentralCKFTrackAssociations "
            f"({type(exc).__name__}: {exc}). Efficiency/fake rate would be "
            "meaningless - check the file/campaign.") from exc

    # --- 4c. reco-track hit composition (the SAME 4/3 floor as truth) ------
    # A silently-unavailable cut would report a cut-less universe as if it
    # were gated - exactly how a parity gap went unnoticed. Fail loudly
    # instead; --no-reco-cut is the explicit opt-out.
    track_hit_names = reco_track_hit_names(tree, path) if reco_cut else None
    if reco_cut and track_hit_names is None:
        raise SystemExit("manual_QA: reco-track hit cut requested but its "
                         "inputs are unreadable - refusing to emit a cut-less "
                         "universe as if it were gated (use --no-reco-cut to "
                         "disable the cut explicitly).")

    def track_ok(region, e, i):
        """Does reco track (e, i) carry >= 4 hits of `region`'s tracking
        collections with >= 3 silicon, like trkperf's default cut?"""
        if track_hit_names is None:
            return True               # registry unreadable: cannot gate
        names = track_hit_names.get((int(e), int(i)), [])
        nh = sum(1 for n in names if n in RECO_TRACKING[region])
        ns = sum(1 for n in names if n in RECO_SILICON[region])
        return nh >= ACCEPTANCE_MIN_HITS and ns >= ACCEPTANCE_MIN_SILICON_HITS

    def track_region(eta):
        """Region used to gate a RECONSTRUCTED track: the (lo,hi] eta-bin
        centre, falling back to the raw sign outside the eta grid - mirrors
        trkperf's region="auto" exactly."""
        c = eta_bin_centre(np.array([eta]))[0]
        if not np.isfinite(c):
            c = eta
        return ("barrel" if abs(c) < BARREL_ETA_MAX
                else ("forward endcap" if c > 0 else "backward endcap"))

    # --- 4b. eyeball dump: first n_dump events as plain text ----------------
    # Everything below is computed from these tables; printing a few events
    # lets a reader check each step without reading any code.
    def region_of(eta):
        c = eta_bin_centre(eta)
        if not np.isfinite(c):
            return "out-of-range"
        if abs(c) < BARREL_ETA_MAX:
            return "barrel"
        return "forward endcap" if c > 0 else "backward endcap"

    def short(coll):
        return {"SiBarrelHits": "SiBrl", "VertexBarrelHits": "VtxBrl",
                "TrackerEndcapHits": "TrkEnd", "MPGDBarrelHits": "MPGDBrl",
                "OuterMPGDBarrelHits": "OutMPGD",
                "BackwardMPGDEndcapHits": "BkMPGD",
                "ForwardMPGDEndcapHits": "FwMPGD",
                "TOFEndcapHits": "TOFEnd",
                "TOFBarrelHits": "TOFBrl"}.get(coll, coll)

    for ev in range(min(n_dump, n_ev)):
        print(f"----- event {ev} -----")
        rows_ev = truth[truth["event"] == ev]
        print(f"  MC primaries of interest: {len(rows_ev)}")
        for r in rows_ev:
            # counts shown for the particle's OWN region set - the same lists
            # the rule below applies (a global sum here once misled reviews;
            # the endcap sets include barrel silicon only where a transition
            # track really crosses it, via the region's own collection list).
            reg_dump = region_of(r['eta'])
            cols_dump = REGIONS[reg_dump][1] if reg_dump in REGIONS else None
            hc = hit_by_particle.get((int(r['event']), int(r['idx'])), {})
            if cols_dump is not None:
                n_tot = sum(hc.get(c, 0) for c in cols_dump)
                n_si = sum(hc.get(c, 0) for c in cols_dump
                           if c in SILICON_COLLECTIONS)
            else:                                  # out-of-range eta: global
                n_tot = sum(hc.values())
                n_si = sum(v for c, v in hc.items() if c in SILICON_COLLECTIONS)
            hits_desc = ",".join(f"{short(c)}x{v}" for c, v in sorted(hc.items())) or "-"
            w_r = best.get((int(r['event']), int(r['idx'])))
            match = (f"-> reco {w_r[1]} w={w_r[0]:.2f} "
                     f"{'MATCH' if w_r[0] > MATCH_WEIGHT else 'no-majority'}"
                     if w_r is not None else "-> no association")
            print(f"    truth {int(r['idx']):3d} {WANT_PDG[int(r['pdg'])] if int(r['pdg']) in WANT_PDG else r['pdg']:>8s} "
                  f"p={r['p']:7.3f} eta={r['eta']:+6.2f} [{region_of(r['eta'])}] "
                  f"hits(total={n_tot},Si={n_si}):{hits_desc} {match}")
        print(f"  reco tracks with finite kinematics: "
              f"{sum(1 for (e, _) in reco_p if e == ev)}")
        for (e, i), (pval, eta) in sorted(reco_p.items()):
            if e != ev:
                continue
            w = best_track.get((e, i))
            cut = " 4/3-ok" if track_ok(track_region(eta), e, i) else " 4/3-FAIL"
            verdict = (("fake" if w is None or w <= MATCH_WEIGHT
                        else f"matched w={w:.2f}") + cut)
            print(f"    reco {i:3d} p={pval:7.3f} eta={eta:+6.2f} -> {verdict}")
        print()

    # --- 5. per-region numbers ----------------------------------------------
    os.makedirs(outdir, exist_ok=True)
    for region, (in_region, collections) in REGIONS.items():
        sel = in_region(truth["eta"])
        t = truth[sel]
        # phase-space cut shared with trkperf: drop out-of-range rows
        # (lo, hi] like pd.cut: p == P_MIN is OUTSIDE (trkperf drops it)
        t = t[(t["p"] > P_MIN) & (t["p"] <= P_MAX)
              & (t["eta"] > ETA_EDGES[0]) & (t["eta"] <= ETA_EDGES[-1])]
        # acceptance: >= 4 individual hits total AND >= 3 silicon, over this
        # region's own collection list (silicon = the region collections that
        # are silicon - trkperf.truth.read_truth_hit_counts + config rule).
        si_cols = [c for c in collections if c in SILICON_COLLECTIONS]
        n_tot = np.array([sum(hit_by_particle.get((e, i), {}).get(c, 0)
                              for c in collections)
                          for e, i in zip(t["event"], t["idx"])])
        n_si = np.array([sum(hit_by_particle.get((e, i), {}).get(c, 0)
                             for c in si_cols)
                         for e, i in zip(t["event"], t["idx"])])
        in_acc = (n_tot >= ACCEPTANCE_MIN_HITS) & (n_si >= ACCEPTANCE_MIN_SILICON_HITS)
        # matching: STRICT majority weight > threshold AND the reconstructed
        # track passes the same 4/3 hit floor (region-scoped) as truth
        # acceptance; reco kinematics are only needed for the residual.
        matched = np.zeros(len(t), dtype=bool)
        delta = np.full(len(t), np.nan)  # (reco - truth)/truth p
        for k, (e, i, _pdg, pval, _eta) in enumerate(zip(
                t["event"], t["idx"], t["pdg"], t["p"], t["eta"])):
            w_r = best.get((int(e), int(i)))
            if w_r is not None and w_r[0] > MATCH_WEIGHT:
                info = reco_p.get((int(e), w_r[1]))
                # the track is judged by its OWN region; eta comes from theta
                # (like trkperf's region="auto") so a qOverP==0 track still
                # gets its own region instead of the truth particle's
                te = track_eta.get((int(e), w_r[1]))
                track_region_ = track_region(te) if te is not None else region
                if track_ok(track_region_, int(e), w_r[1]):
                    matched[k] = True
                    if info is not None and pval > 0:
                        delta[k] = (info[0] - pval) / pval
        # bin in p
        # (lo, hi] bins exactly like pd.cut (see eta_bin_centre). Rows are
        # already inside (P_MIN, P_MAX] by the cut above, so every row has
        # a valid bin; the assert guards that invariant loudly instead
        # of letting an out-of-range row wrap to bin -1 (searchsorted gives
        # index 0, minus 1) and silently join the last bin.
        b = np.searchsorted(P_EDGES, t["p"], side='left') - 1
        assert b.min(initial=0) >= 0 and b.max(initial=0) < len(P_CENTERS), \
            "p binning invariant broken: rows outside (P_MIN, P_MAX] reached the binner"
        acc, eff = np.full_like(P_CENTERS, np.nan), np.full_like(P_CENTERS, np.nan)
        n_bin = np.array([(b == j).sum() for j in range(len(P_CENTERS))])
        bin_res = []            # per-p-bin MAD core widths (never pooled: a
        bin_tail = []           # single region-wide MAD mixes p scales badly)
        for j in range(len(P_CENTERS)):
            m = b == j
            if m.sum() >= 5:  # tiny-statistics guard for a 1-file QA
                acc[j] = in_acc[m].mean()
            in_bin = in_acc[m]
            # efficiency denominator guard: n_in_acceptance, not n_generated
            if in_bin.sum() >= 5:
                eff[j] = (matched[m] & in_bin).sum() / in_bin.sum()
            rj = delta[m & matched]
            rj = rj[np.isfinite(rj)]
            if len(rj) >= 5:
                mj = np.median(rj)
                wj = float(1.4826 * np.median(np.abs(rj - mj)))
                bin_res.append(wj)
                bin_tail.append(float(np.mean(np.abs(rj - mj) > 3 * wj))
                                if wj > 0 else float("nan"))
            else:
                bin_res.append(float("nan"))
                bin_tail.append(float("nan"))
        # Resolution = robust CORE width (1.4826 x median-absolute-deviation
        # = sigma for a Gaussian) of Delta(p)/p, not the plain RMS: residuals
        # have heavy tails (mis-reconstruction, brems), and a plain RMS of the
        # forward region is ~10x the core width. tail_frac = share beyond 3 sigma.
        # (Named `resid`, not `d`: the loop above already uses that name for
        # the per-bin in-acceptance mask.)
        resid = delta[matched & np.isfinite(delta)]
        if len(resid) >= 5:
            med = np.median(resid)
            res_core = float(1.4826 * np.median(np.abs(resid - med)))
            tail_frac = float(np.mean(np.abs(resid - med) > 3 * res_core)) if res_core > 0 else float("nan")
        else:
            res_core = tail_frac = float("nan")
        # Console summary uses GLOBAL fractions (sums over all bins), not the
        # mean of per-bin points: bins hold wildly different statistics, so a
        # mean-of-bins would mis-weight them. The figure keeps the per-bin view.
        acc_all = float(in_acc.mean()) if len(t) else float("nan")
        eff_all = (float((matched & in_acc).sum() / in_acc.sum())
                   if in_acc.sum() else float("nan"))

        # --- plot: one figure per region ------------------------------------
        fig, ax = plt.subplots(figsize=(6, 4.2))
        ax.plot(P_CENTERS, acc, "o-", label="acceptance")
        ax.plot(P_CENTERS, eff, "s-", label="efficiency (in acceptance)")
        ax.set_xscale("log")
        # full analysis range, so hidden (low-statistics) bins stay on-axis
        ax.set_xlim(P_MIN, P_MAX)
        ax.set_xlabel("truth p [GeV]")
        ax.set_ylabel("fraction")
        ax.set_ylim(-0.05, 1.05)
        ax.grid(alpha=0.3)
        # Say WHY a p bin has no point: fewer than 5 particles (hidden on
        # purpose), shown as a grey tick with its count along the bottom.
        for j, nj in enumerate(n_bin):
            if nj < 5:
                ax.annotate(f"n={nj}", (P_CENTERS[j], -0.03), ha="center",
                            fontsize=7, color="0.45")
        ax.legend(fontsize=8, loc="center right")
        ax.set_title(f"{region}: acceptance & efficiency vs p\n"
                     f"n={len(t)} primaries, MAD core width per p bin:\n"
                     + "/".join("  -  " if np.isnan(x) else f"{x:.3f}"
                                for x in bin_res),
                     fontsize=8)
        fig.savefig(os.path.join(outdir, f"qa_{region.replace(' ', '_')}.png"),
                    dpi=130, bbox_inches="tight")
        plt.close(fig)
        lost = sorted(set(collections) & missing)
        if lost:
            print(f"  WARNING {region}: acceptance rule degraded, missing {lost} "
                  "(counted as 0 hits)")
        print(f"{region:15s} n={len(t):5d} acc={acc_all:.3f} "
              f"eff={eff_all:.3f} pooled_res_diag={res_core:.3f} tail={tail_frac:.3f} "
              f"matched={int(matched.sum())}")
        # raw integers for exact machine comparison (check_qa_parity.py)
        print(f"QA-INTS region={region.replace(' ', '_')} n_gen={len(t)} "
              f"n_in_acc={int(in_acc.sum())} n_match={int(matched.sum())} "
              f"n_match_in_acc={int((matched & in_acc).sum())}")

    # --- file-wide fake rate (no truth species by construction) --------------
    # a track is fake if its OWN best association lacks a strict majority
    # (missing or <= threshold). Same phase-space rule as trkperf: only
    # binnable tracks count (finite p in range); unbinnable ones are reported
    # separately, not dropped silently into the denominator. The universe is
    # then the tracks passing the reco-side 4/3 hit cut of their OWN region
    # (matching trkperf's default --min-reco-hits 4 --min-reco-si-hits 3).
    binnable = {k: v for k, v in reco_p.items()
                if P_MIN < v[0] <= P_MAX
                and ETA_EDGES[0] < v[1] <= ETA_EDGES[-1]}
    n_binnable = len(binnable)
    # track's region by its eta-BIN CENTRE - the same (lo,hi] rule trkperf's
    # region="auto" reproduces (raw |eta|<1.5 would put eta=+1.5 in forward,
    # the binning puts it in (1.0,1.5] -> barrel)
    kept_cut = {k: v for k, v in binnable.items()
                if track_ok(track_region(v[1]), k[0], k[1])}
    n_cut_removed = n_binnable - len(kept_cut)
    if prompt_primary:
        # Exclude genuine matches (w > MATCH_WEIGHT) to non-prompt truth
        # particles from both numerator and denominator, matching trkperf.
        kept = {
            k: v for k, v in kept_cut.items()
            if best_track.get(k, 0.0) <= MATCH_WEIGHT
            or (k[0], best_track_sim[k]) in prompt_sim_set
        }
    else:
        kept = kept_cut
    n_tracks = len(kept)
    # best_track.get(key, 0.0): a track with no association at all counts as
    # weight 0, i.e. fake - same as trkperf's fillna(0) before the threshold
    # comparison.
    n_fake = sum(1 for key in kept
                 if best_track.get(key, 0.0) <= MATCH_WEIGHT)
    n_unbinnable = len(reco_p) - n_binnable
    print(f"fake rate: {n_fake}/{n_tracks} = "
          f"{(n_fake / n_tracks if n_tracks else float('nan')):.4f} "
          f"({n_unbinnable} unbinnable + {n_cut_removed} reco-cut-failed "
          f"tracks excluded)")
    print(f"QA-INTS fake n_tracks={n_tracks} n_fake={n_fake} "
          f"n_cut_removed={n_cut_removed}")


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a for a in sys.argv[1:] if a.startswith("--")}
    unknown = flags - {"--no-reco-cut", "--prompt-primary"}
    if not args or unknown:
        sys.exit("usage: python3 manual_QA.py <file.root> [outdir] [n_dump] "
                 "[--no-reco-cut] [--prompt-primary]")
    n_dump = int(args[2]) if len(args) > 2 else 2
    main(args[0], args[1] if len(args) > 1 else "qa_out",
         n_dump=n_dump, reco_cut="--no-reco-cut" not in flags,
         prompt_primary="--prompt-primary" in flags)
