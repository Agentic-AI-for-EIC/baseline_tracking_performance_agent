"""Reconstructed-track kinematics (CentralCKFTracks / CentralCKFTrackParameters).

IMPORTANT data-model note (verified live on real files):
`CentralCKFTracks.momentum.x/y/z` (the stored 3-momentum copy) is *all
zeros* in every campaign file this project processes. The actual perigee
track parameters live in the `CentralCKFTrackParameters` collection
(`qOverP`, `theta`, `phi`), which is populated and aligns 1:1 with
`CentralCKFTracks` by event + position (identical per-event counts; the
`_CentralCKFTracks_tracks` relation that would link them is empty in these
files). `reco.py` therefore reads the momentum from `CentralCKFTrackParameters`
and reconstructs Cartesian components, rather than trusting
`CentralCKFTracks.momentum`. The charge/chi2/ndf/pdg still come from
`CentralCKFTracks` (those are populated there).

p is recovered as p = 1/|qOverP|, then
px = p*sin(theta)*cos(phi), py = p*sin(theta)*sin(phi), pz = p*cos(theta),
and fed through the same `add_kinematics` used on the truth side so truth and
reco are never computed with different formulas.

The public output contract (columns px, py, pz, p, pt, eta, phi, charge,
pdg, chi2, ndf, plus the file_id/event/idx bookkeeping) is unchanged from
what the rest of trkperf expects - so matching.py, resolution.py,
efficiency.py, fake_rate.py, and pid/confusion.py need no changes.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time

import awkward as ak
import numpy as np
import pandas as pd

from . import config, io
from .truth import add_kinematics  # reuse, do not reimplement

#: populates new/changed code below
_TRACK_PARAM_COLUMNS = {
    "qOverP": "CentralCKFTrackParameters/CentralCKFTrackParameters.qOverP",
    "theta": "CentralCKFTrackParameters/CentralCKFTrackParameters.theta",
    "phi": "CentralCKFTrackParameters/CentralCKFTrackParameters.phi",
}

_CENTRALCKFTRACKS_COLUMNS = {
    "charge": "CentralCKFTracks/CentralCKFTracks.charge",
    "pdg": "CentralCKFTracks/CentralCKFTracks.pdg",
    "chi2": "CentralCKFTracks/CentralCKFTracks.chi2",
    "ndf": "CentralCKFTracks/CentralCKFTracks.ndf",
}

_JOIN_KEYS = ["file_id", "event", "idx"]


def read_reco_tracks(file_paths: list[str], *, max_failures: int = 0,
                     shared_failures: dict | None = None) -> pd.DataFrame:
    """Read reconstructed tracks and their perigee momentum from every file.

    Reads `CentralCKFTrackParameters` (qOverP/theta/phi - the only place the
    momentum is actually stored) plus the populated scalar members from
    `CentralCKFTracks` (charge/pdg/chi2/ndf), reconstructs px/py/pz from the
    parameters, and computes p/pt/eta/phi via the shared `add_kinematics`.

    Returns
    -------
    DataFrame with columns: file_id, event, idx, px, py, pz, charge, pdg,
    chi2, ndf, p, pt, eta, phi.

    Note: `idx` is the position within the collection for that (file_id,
    event) - the value referenced by `_CentralCKFTrackAssociations_rec.index`
    (see matching.py). We rely on CentralCKFTrackParameters aligning 1:1 with
    CentralCKFTracks by (event, idx); verified on real files (see module
    docstring).
    """
    # Read the perigee parameters and the populate scalar track members.
    params = io.read_flat_multi(file_paths, _TRACK_PARAM_COLUMNS, max_failures=max_failures,
                                shared_failures=shared_failures)
    tracks = io.read_flat_multi(file_paths, _CENTRALCKFTRACKS_COLUMNS, max_failures=max_failures,
                                shared_failures=shared_failures)

    if params.empty:
        return pd.DataFrame(
            columns=[*_JOIN_KEYS, "px", "py", "pz", "charge", "pdg", "chi2", "ndf",
                     "p", "pt", "eta", "phi"]
        )

    merged = params.merge(tracks, on=_JOIN_KEYS, how="left", validate="one_to_one")

    with np.errstate(divide="ignore", invalid="ignore"):
        # qOverP = q/p, so |p| = 1/|qOverP|; sign of charge from the track
        # member. Guard against qOverP == 0 (p undefined -> NaN, not a crash).
        qov = np.asarray(merged["qOverP"], dtype=float)
        abs_p = np.where(np.abs(qov) > 0, 1.0 / np.abs(qov), np.nan)
        theta = np.asarray(merged["theta"], dtype=float)
        phi = np.asarray(merged["phi"], dtype=float)

        merged["px"] = abs_p * np.sin(theta) * np.cos(phi)
        merged["py"] = abs_p * np.sin(theta) * np.sin(phi)
        merged["pz"] = abs_p * np.cos(theta)

    merged = add_kinematics(merged)
    # Keep the same column contract as before; qOverP/theta/phi are internal.
    out = merged[[*_JOIN_KEYS, "px", "py", "pz", "charge", "pdg", "chi2", "ndf",
                  "p", "pt", "eta", "phi"]]
    return out


# ---------------------------------------------------------------------------
# Reconstructed-track hit composition (for an optional reco-side quality cut).
# ---------------------------------------------------------------------------

#: Branches describing the CKF track -> measurement relation.
_MEAS_REL = "_CentralCKFTracks_measurements/_CentralCKFTracks_measurements.{field}"


def _registry_from_file(f) -> dict[int, str]:
    """collectionID -> name, from an already-open ROOT file's registry."""
    arr = f["podio_metadata/events___CollectionTypeInfo"].array(library="ak")
    return {int(c): n for c, n in zip(
        arr[0]["events___CollectionTypeInfo.collectionID"],
        arr[0]["events___CollectionTypeInfo.name"])}


def _registry_for(path: str) -> dict[int, str]:
    """collectionID -> name, read from this file's podio_metadata registry."""
    with io.uproot.open(path) as f:
        return _registry_from_file(f)


def _hits_of_measurement_collection(tree, coll: str):
    """Return (begin, end, hit_collID) awkward arrays for a measurement
    collection ``coll`` whose entries each wrap >=1 hit, or ``None`` if the
    collection is not a measurement container (no ``.hits_begin`` member)."""
    try:
        begin = tree[f"{coll}/{coll}.hits_begin"].array(library="ak")
        end = tree[f"{coll}/{coll}.hits_end"].array(library="ak")
        hit_cid = tree[f"_{coll}_hits/_{coll}_hits.collectionID"].array(library="ak")
    except Exception:  # noqa: BLE001 - not a measurement collection
        return None
    return begin, end, hit_cid


def _hit_counts_one_file(path: str, region: str = "central") -> pd.DataFrame:
    """Per (file_id=0, event, idx) reconstructed-track tracker/silicon hit counts.

    Walks CentralCKFTracks.measurements -> its measurement collection -> the
    underlying *RecHits collection (resolved via the file's podio registry),
    and also handles measurement objects that are already hits (e.g. TOF).
    Counting is REGION-SCOPED via config.reco_hit_collections(): a hit counts
    only if its source collection belongs to the region's tracking set (the
    endcap regions count TOF endcap hits AND the barrel silicon a transition
    track really crosses - option B, mirroring TRACKING_REGIONS; central has
    its own TOF too, 2026-11-30). region="auto" judges EACH track by its own
    eta's region rule -
    the fake-rate/efficiency/resolution analogue of the truth rule, which also
    applies the rule of the particle's own region. Hit collections matching no
    known truth system are reported once per run and not counted.

    podio stores the track->measurement relation as ONE flat ObjectID list per
    event; a track's measurements are the slice [measurements_begin[t] :
    measurements_end[t]] of that list. Each ObjectID has an .index (position in
    its target collection) and a .collectionID (which collection). If the
    target wraps hits (has ``.hits_begin``) we deref to the underlying hit's
    collection; otherwise the target *is* the hit.
    """
    if region == "auto":
        tracking = silicon = set()          # per-track, chosen below
        regions = {r: config.reco_hit_collections(r)
                   for r in ("central", "backward", "forward")}
    else:
        tracking, silicon = config.reco_hit_collections(region)

    # ONE open per file (tree + registry from the same handle), fully
    # materialised inside the `with` so the socket is released per file
    # instead of accumulating handles across a 500-file run.
    with io.uproot.open(path) as f:
        tree = f["events"]
        id2name = _registry_from_file(f)
        name2id = {v: k for k, v in id2name.items()}

        theta_ev = None
        if region == "auto":
            # per-track region needs the track eta (theta lives in
            # CentralCKFTrackParameters, 1:1 with CentralCKFTracks by
            # (event, idx))
            theta_ev = tree[
                "CentralCKFTrackParameters/CentralCKFTrackParameters.theta"
            ].array(library="ak")

        meas_begin = tree["CentralCKFTracks/CentralCKFTracks.measurements_begin"].array(library="ak")
        meas_end = tree["CentralCKFTracks/CentralCKFTracks.measurements_end"].array(library="ak")
        rel_index = tree[_MEAS_REL.format(field="index")].array(library="ak")
        rel_cid = tree[_MEAS_REL.format(field="collectionID")].array(library="ak")
        n_events = len(meas_begin)

        # Which object collections are hit-wrapping measurement containers?
        obj_names = {id2name.get(int(c), "") for c in ak.flatten(rel_cid).to_list()}
        obj_names.discard("")
        wrapped: dict[str, tuple] = {}          # name -> (begin, end, hit_cid)
        meas_coll_ids: set[int] = set()
        for name in obj_names:
            w = _hits_of_measurement_collection(tree, name)
            if w is not None:
                wrapped[name] = w
                meas_coll_ids.add(name2id[name])

    rows = []
    for ev in range(n_events):
        mb = np.asarray(meas_begin[ev], dtype=np.int64)
        me = np.asarray(meas_end[ev], dtype=np.int64)
        ri = np.asarray(rel_index[ev], dtype=np.int64)
        rc = np.asarray(rel_cid[ev], dtype=np.int64)
        th = np.asarray(theta_ev[ev], dtype=float) if theta_ev is not None else None
        # per-event, per-measurement-collection underlying-hit offsets / cids
        wdata = {}
        for name, (b, e, hcid) in wrapped.items():
            wdata[name] = (np.asarray(b[ev], dtype=np.int64),
                           np.asarray(e[ev], dtype=np.int64),
                           np.asarray(hcid[ev], dtype=np.int64))
        for t in range(len(mb)):
            names = []
            for j in range(int(mb[t]), int(me[t])):
                ocid = int(rc[j])
                if ocid in meas_coll_ids:
                    oname = id2name.get(ocid, "")
                    if oname not in wdata:
                        continue
                    b_ev, e_ev, hcid_ev = wdata[oname]
                    m_local = int(ri[j])
                    if m_local >= len(b_ev):
                        continue
                    lo, hi = int(b_ev[m_local]), int(e_ev[m_local])
                    names.extend(id2name.get(int(h), "") for h in hcid_ev[lo:hi])
                else:
                    names.append(id2name.get(ocid, ""))   # direct hit object
            if region == "auto":
                with np.errstate(divide="ignore", invalid="ignore"):
                    t_eta = (-np.log(np.tan(float(th[t]) / 2.0))
                             if (th is not None and t < len(th)) else np.nan)
                # Region of the track's eta-BIN CENTRE, reproducing pd.cut's
                # (lo, hi] rule exactly: +1.5 lands in (1.0,1.5] -> central,
                # -1.5 in (-2.0,-1.5] -> backward (a raw |eta|<1.5 test would
                # send +1.5 to forward, disagreeing with the eta binning).
                _E = config.ETA_BIN_EDGES
                _i = int(np.searchsorted(_E, t_eta, side="left")) - 1
                _c = (0.5 * (_E[_i] + _E[_i + 1])
                      if 0 <= _i < len(_E) - 1 else t_eta)
                reg = ("central" if np.isfinite(_c) and abs(_c) < config.BARREL_ETA_MAX
                       else ("forward" if _c > 0 else "backward"))
                trk_set, si_set = regions[reg]
                tok_region = reg
            else:
                trk_set, si_set = tracking, silicon
                tok_region = region
            cnt_h, cnt_s = _track_hit_counts(names, trk_set, si_set, tok_region)
            rows.append((0, ev, t, cnt_h, cnt_s))
    return pd.DataFrame(rows, columns=["file_id", "event", "idx",
                                        "n_reco_hits", "n_reco_si_hits"])


def _track_hit_counts(names, trk_set: set, si_set: set,
                      tok_region: str) -> tuple[int, int]:
    """Count (tracking, silicon) hits for one track from source collection names.

    Exact-set membership decides every hit; names outside all documented
    systems (renamed production) fall back to the token rule EACH TIME - the
    _UNKNOWN_SEEN set only suppresses the repeat NOTE, never the count.
    """
    cnt_h = cnt_s = 0
    for hn in names:
        if not hn:
            continue
        if hn in trk_set:
            cnt_h += 1
            if hn in si_set:
                cnt_s += 1
        elif hn in ALL_RECO_KNOWN:
            continue           # documented system of ANOTHER region: 0 here
        else:
            counted = _maps_to_region_token(hn, tok_region)
            if counted:
                cnt_h += 1
                # ePIC barrel is all-silicon: an "si"-prefixed token match is
                # the only safe silicon call for an unknown name.
                if hn.lower().startswith("si"):
                    cnt_s += 1
            if hn not in _UNKNOWN_SEEN:
                _UNKNOWN_SEEN.add(hn)
                if counted:
                    print(f"[reco] NOTE: reco hit collection {hn!r} matched "
                          f"region {tok_region!r} by token rule (not by the "
                          "documented exact-name map)", file=sys.stderr)
                else:
                    print(f"[reco] NOTE: reco hit collection {hn!r} maps to no "
                          f"truth tracking system; NOT counted in region "
                          f"{tok_region!r} hit totals", file=sys.stderr)
    return cnt_h, cnt_s


#: Reco hit collection names that are documented members of SOME region's
#: truth system map (so absence from the current region is expected, not
#: worth a warning). Rebuilt whenever the region sets are queried.
ALL_RECO_KNOWN: set[str] = set()
for _r in config.TRACKING_REGIONS:
    ALL_RECO_KNOWN |= config.reco_hit_collections(_r)[0]
_UNKNOWN_SEEN: set[str] = set()


def _maps_to_region_token(name: str, region: str) -> bool:
    """Token-rule (not exact-name) membership of ``name`` in ``region``."""
    for truth_name in config.TRACKING_REGIONS[region]["collections"]:
        spec = config.RECO_HIT_COLLECTION_MAP.get(truth_name)
        if spec and spec["tokens"] and all(t in name.lower() for t in spec["tokens"]) \
                and not any(n in name.lower() for n in spec.get("not", ())):
            return True
    return False


def _region_set_fingerprint(region: str) -> str:
    """Hash of the collection sets a cache entry depends on. Including it
    means a config change to ANY of a key's sets (e.g. central gaining
    TOFBarrel) invalidates precisely the affected entries, while untouched
    regions keep replaying from cache. The sets are sorted into lists before
    hashing: repr(set) iterates in hash order, which PYTHONHASHSEED varies
    per process - unordered hashing made every new run miss every entry."""
    regs = ("central", "backward", "forward") if region == "auto" else (region,)
    parts = [(sorted(trk), sorted(si))
             for trk, si in (config.reco_hit_collections(r) for r in regs)]
    return hashlib.sha256(repr(parts).encode()).hexdigest()[:16]


def _reco_hit_cache_path(cache_dir: str, path: str, region: str) -> str:
    # raw path as key material, like io._cache_key: os.path.abspath() would
    # prepend the CWD and collapse the // of root:// URLs, silently binding
    # every cache hit to the caller's working directory.
    # ".v3": keys hash the region-set contents (previously a renamed or
    # redefined set could silently replay stale counts, cf. the .v2 option-B
    # bump which relied on manual invalidation).
    key = hashlib.sha256(
        f"reco_track_hits.v3\x00{region}\x00{_region_set_fingerprint(region)}"
        f"\x00{path}".encode()).hexdigest()
    return os.path.join(cache_dir, key + ".pkl")


def read_reco_track_hit_counts(file_paths: list[str], *, max_failures: int = 0,
                               shared_failures: dict | None = None,
                               cache_dir: str | None = None,
                               region: str = "central") -> pd.DataFrame:
    """Reconstructed-tracker hit composition per track, region-scoped.

    Returns a DataFrame with columns file_id, event, idx (position within
    ``CentralCKFTracks``, the value ``_CentralCKFTrackAssociations_rec.index``
    references), ``n_reco_hits`` (tracking hits of the region's collection set
    on the track - silicon + gaseous, TOF counted in its OWN region:
    TOFEndcap* in the endcaps, TOFBarrel* in central; matching the truth
    rule) and ``n_reco_si_hits`` (its silicon
    subset). Used by the reco-side ``--min-reco-hits`` / ``--min-reco-si-hits``
    quality cut (default on, see config.RECO_MIN_*); like
    :func:`read_reco_tracks` the file read is retried once and persistent
    failures respect the shared budget. The per-file cache key includes the
    region - counts differ between regions by design.
    """
    cache_dir = cache_dir if cache_dir is not None else io._CACHE_DIR
    frames = []
    skipped: list[str] = []
    if shared_failures is not None:
        skipped = shared_failures.setdefault("skipped", [])
    for file_id, path in enumerate(file_paths):
        if path in skipped:
            continue
        cpath = _reco_hit_cache_path(cache_dir, path, region) if cache_dir else None
        if cpath and os.path.exists(cpath):
            try:
                df = pd.read_pickle(cpath)
                df["file_id"] = file_id
                frames.append(df.reset_index(drop=True))
                continue
            except Exception as exc:  # noqa: BLE001 - best-effort cache
                print(f"[reco] WARNING: ignoring bad hit cache {cpath}: {exc}",
                      file=sys.stderr)
        last_exc = None
        for attempt in range(2):
            try:
                df = _hit_counts_one_file(path, region=region)
                df["file_id"] = file_id
                if cpath:
                    try:
                        io._stash_pickle(df, cpath)   # atomic tmp+replace
                    except Exception as exc:  # noqa: BLE001
                        print(f"[reco] WARNING: could not stash hit cache {cpath}: {exc}",
                              file=sys.stderr)
                frames.append(df.reset_index(drop=True))
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    time.sleep(1)   # brief pause before retry (flaky endpoints)
        if last_exc is not None:
            skipped.append(path)
            print(f"[reco] WARNING: skipping hit-count read ({len(skipped)} failed, "
                  f"max={max_failures}): {path}\n  {last_exc}", file=sys.stderr)
            if len(skipped) > max_failures:
                raise RuntimeError(
                    f"trkperf.reco.read_reco_track_hit_counts: {len(skipped)} files "
                    f"failed (max allowed = {max_failures})") from last_exc
    if not frames:
        return pd.DataFrame(columns=["file_id", "event", "idx",
                                     "n_reco_hits", "n_reco_si_hits"])
    return pd.concat(frames, ignore_index=True)
