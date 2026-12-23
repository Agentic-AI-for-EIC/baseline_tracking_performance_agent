"""Truth-level (MCParticles) kinematics and acceptance bookkeeping.

Everything in this project is measured *relative to* the truth GEANT
particle: this module is where that reference is built.
"""

from __future__ import annotations

import hashlib
import os
import sys
import time

import numpy as np
import pandas as pd

from . import config, io

#: Branch paths for the MCParticles collection members this project needs.
#: Keep this in one place so a future addition (e.g. vertex position) only
#: needs to touch this dict, not every call site.
_MCPARTICLES_COLUMNS = {
    "pdg": "MCParticles/MCParticles.PDG",
    "generator_status": "MCParticles/MCParticles.generatorStatus",
    "px": "MCParticles/MCParticles.momentum.x",
    "py": "MCParticles/MCParticles.momentum.y",
    "pz": "MCParticles/MCParticles.momentum.z",
    "mass": "MCParticles/MCParticles.mass",
}


def add_kinematics(df: pd.DataFrame, px="px", py="py", pz="pz", prefix="") -> pd.DataFrame:
    """Add p, pt, eta, phi columns computed from Cartesian momentum components.

    Public on purpose: reco.py imports this exact function rather than
    reimplementing the same formulas, so the exact same formulas (and the
    same edge-case handling) are used on both the truth and reco side of
    every comparison - a resolution measured between two *different* eta
    definitions would be meaningless.
    """
    p = np.sqrt(df[px] ** 2 + df[py] ** 2 + df[pz] ** 2)
    pt = np.sqrt(df[px] ** 2 + df[py] ** 2)
    # theta undefined at p == 0 (should not occur for a real particle, but
    # guard against division by zero rather than let it raise or emit NaN
    # silently further downstream).
    with np.errstate(invalid="ignore", divide="ignore"):
        theta = np.arccos(np.clip(df[pz] / p, -1.0, 1.0))
        eta = -np.log(np.tan(theta / 2.0))
    phi = np.arctan2(df[py], df[px])

    df[f"{prefix}p"] = p
    df[f"{prefix}pt"] = pt
    df[f"{prefix}eta"] = eta
    df[f"{prefix}phi"] = phi
    return df


def read_truth_particles(
    file_paths: list[str], *, max_failures: int = 0, primary_only: bool = False,
    shared_failures: dict | None = None,
) -> pd.DataFrame:
    """Read MCParticles from every file and compute pT/eta/phi/p.

    Parameters
    ----------
    primary_only:
        Drop non-primary particles (``generator_status != 1``) per-file,
        *before* accumulation, instead of keeping every beam-background
        particle in memory. The +background sample carries millions of
        background MCParticles per file, so the unfiltered table for even a
        few dozen files far exceeds this machine's RAM; every metric in this
        package down-selects to primaries immediately afterwards
        (``select_primary``), so ``primary_only=True`` gives identical bins
        at a fraction of the peak memory. The read cache always holds the
        RAW table regardless of this flag (see
        ``io.read_flat_multi.per_file_filter``), so no cached data is ever
        lost for a consumer that needs the full ancestor list.

    Returns
    -------
    DataFrame with columns: file_id, event, idx, pdg, generator_status,
    px, py, pz, mass, p, pt, eta, phi, species (name from
    config.PDG_TO_SPECIES, or None if the PDG code is not one we track).
    """
    filter_ = None
    if primary_only:
        filter_ = lambda df: df[df["generator_status"] == 1].copy()
    df = io.read_flat_multi(
        file_paths, _MCPARTICLES_COLUMNS, max_failures=max_failures, per_file_filter=filter_,
        shared_failures=shared_failures,
    )
    df = add_kinematics(df)
    df["species"] = df["pdg"].map(config.PDG_TO_SPECIES)
    return df


def select_primary(truth_df: pd.DataFrame, species: list[str] | None = None) -> pd.DataFrame:
    """Keep only generator-level primary particles (generatorStatus == 1).

    Parameters
    ----------
    species:
        Optional list of species names (keys of config.SPECIES) to keep.
        None means "every species trkperf knows about" (i.e. drop rows whose
        PDG code did not map to a known species at all).
    """
    out = truth_df[truth_df["generator_status"] == 1]
    if species is None:
        out = out[out["species"].notna()]
    else:
        out = out[out["species"].isin(species)]
    return out


def _collection_present(file_paths: list[str], branch: str, n_probe_files: int = 5) -> bool:
    """Does this campaign actually carry this branch (metadata-cheap probe)?

    A campaign entry is not proof (cf. pid.features._available): probe with a
    one-entry read so a never-written collection is skipped without spending
    the shared failure budget file by file.

    Robustness matters here because a wrong answer silently zeroes a whole
    collection for the run: files that fail to OPEN (transient xrootd drops)
    are skipped in favour of the next file — only a successfully opened file
    whose key list lacks the branch counts as genuine absence. If no file
    opens at all, return True so the normal read path fails loudly through
    the shared failure budget instead of this probe quietly zeroing data.
    """
    for path in (file_paths or [])[:n_probe_files]:
        try:
            tree = io.open_tree(path)
        except Exception:  # noqa: BLE001 - transient open failure; try next file
            continue
        try:
            tree.arrays([branch], library="ak", entry_start=0, entry_stop=1)
            return True
        except Exception:  # noqa: BLE001 - file opened but branch absent
            return False
        finally:
            try:
                tree.file.close()   # metadata probe must not leak handles
            except Exception:  # noqa: BLE001 - best-effort close
                pass
    return True


def _keep_particle_filter(keep_particles: pd.DataFrame):
    """Build a ``read_flat_multi`` per-file filter keeping only hit rows of
    particles listed in `keep_particles` (columns file_id, event, idx).

    The (event, idx) pair is packed into one int64 key per file so the
    membership test is a single ``np.isin`` over the raw table. Safe because
    event and MCParticles-position are far below 2**31 per event.
    """
    keys = ((keep_particles["event"].astype("int64").to_numpy() << 32)
            | keep_particles["idx"].astype("int64").to_numpy())
    staged: dict = {}
    for fid, key in zip(keep_particles["file_id"].to_numpy(), keys):
        staged.setdefault(int(fid), []).append(key)
    by_file = {fid: np.unique(np.asarray(v, dtype="int64"))
               for fid, v in staged.items()}

    def filt(df: pd.DataFrame) -> pd.DataFrame:
        if df.empty:
            return df
        allowed = by_file.get(int(df["file_id"].iloc[0]))
        if allowed is None:
            return df.iloc[0:0]
        row_keys = ((df["event"].astype("int64").to_numpy() << 32)
                    | df["particle_idx"].astype("int64").to_numpy())
        return df[np.isin(row_keys, allowed)]

    return filt


def read_truth_hit_counts(file_paths: list[str], *, max_failures: int = 0,
                           shared_failures: dict | None = None,
                           collections: tuple[str, ...] | None = None,
                           silicon: tuple[str, ...] | None = None,
                           found_collections: list | None = None,
                           keep_particles: pd.DataFrame | None = None,
                           ) -> pd.DataFrame:
    """Count INDIVIDUAL truth hits per truth particle, in total and in silicon.

    The acceptance criterion (config.py, 2026-10): >= 4 total hits AND >= 3
    of them in the silicon tracker (the CKF needs a 3-hit silicon seed).
    This counts raw GEANT hits, replacing the old "distinct collections hit"
    proxy, which the config comment itself had flagged as too coarse.

    `collections` selects the region's detector systems (see
    ``config.TRACKING_REGIONS``); None means the central seven. `silicon`
    is the subset counted toward the silicon floor (default:
    ``SILICON_TRACKING_TRUTH_HIT_COLLECTIONS`` intersected with
    `collections`). A collection whose branch is absent in a campaign
    degrades to 0 hits with a printed NOTE rather than aborting the run;
    every collection actually read is appended to `found_collections`.

    Returns
    -------
    DataFrame with columns file_id, event, idx (the MCParticles position the
    counts refer to), n_hits_total, n_hits_si.

    Particles with zero hits appear in no per-collection table, so callers
    must left-merge and fill 0 - see add_acceptance_flag.

    `keep_particles` (optional DataFrame with file_id, event, idx — e.g. the
    truth-primary table the caller is about to merge onto) restricts the
    accumulation to those particles, per file, BEFORE concatenation. On the
    +background sample a raw truth-hit collection holds millions of
    beam-background particles per file; hoarding every one of their rows for
    a run's full file list is what OOM-killed the first 26.07.1 bkg
    acceptance. Every consumer of this function left-merges onto exactly
    this particle set, so the filtered accumulation is bit-identical to the
    full one. The read cache still holds the RAW per-file tables
    (io.read_flat_multi stashes before filtering), so a consumer that needs
    the full ancestor list loses nothing.
    """
    import sys

    if collections is None:
        collections = config.CENTRAL_TRACKING_TRUTH_HIT_COLLECTIONS
    if silicon is None:
        silicon = tuple(c for c in collections
                        if c in config.SILICON_TRACKING_TRUTH_HIT_COLLECTIONS)
    else:
        silicon = tuple(c for c in silicon if c in collections)
    filt = _keep_particle_filter(keep_particles) if keep_particles is not None else None
    per_collection: dict[str, pd.DataFrame] = {}
    for collection in collections:
        # Campaign-wide absence (a collection a production never wrote) must
        # NOT consume the shared failure budget: probing the first file keeps
        # a missing branch from failing every file one by one and shrinking
        # the whole run's sample. Per-file I/O failures below still do.
        branch = f"_{collection}_particle/_{collection}_particle.index"
        if not _collection_present(file_paths, branch):
            print(f"[truth] NOTE: {collection} has no {branch} branch in this "
                  "campaign; counting 0 hits from it in this run", file=sys.stderr)
            continue
        # Each truth hit has exactly one `particle` relation (OneToOne) back
        # to the MCParticles entry that produced it. Name the requested
        # value column "particle_idx" (NOT "idx") - read_flat already uses
        # "idx" for the hit's own bookkeeping position; the rename to "idx"
        # happens only after the per-collection size() (whose key is the
        # particle), so the two never collide.
        columns = {"particle_idx": branch}
        try:
            hits = io.read_flat_multi(file_paths, columns, max_failures=max_failures,
                                      shared_failures=shared_failures,
                                      per_file_filter=filt)
        except Exception as exc:  # noqa: BLE001 - unreadable collection
            print(f"[truth] NOTE: {collection} unreadable ({exc.__class__.__name__}); "
                  "counting 0 hits from it in this run", file=sys.stderr)
            continue
        # Aggregate to one row per hit particle IMMEDIATELY: raw hit rows are
        # the memory hogs; the counts are not.
        counts = (hits.groupby(["file_id", "event", "particle_idx"], sort=False)
                  .size()
                  .rename(f"n_{collection}")
                  .reset_index()
                  .rename(columns={"particle_idx": "idx"}))
        per_collection[collection] = counts
        if found_collections is not None:
            found_collections.append(collection)

    keys = ["file_id", "event", "idx"]
    if not per_collection:
        # No collection readable: return the contract columns with their
        # real dtypes (object-dtype empties poison downstream merges with
        # "Invalid value '[]'" setitem errors instead of clean NaN counts).
        return pd.DataFrame({c: pd.Series(dtype="int64") for c in
                             (*keys, "n_hits_total", "n_hits_si")})

    acc: pd.DataFrame | None = None
    for name in collections:
        tab = per_collection.get(name)
        if tab is None:
            continue
        acc = tab if acc is None else acc.merge(tab, on=keys, how="outer")
    total_cols = [f"n_{c}" for c in collections if c in per_collection]
    si_cols = [f"n_{c}" for c in silicon if c in per_collection]
    assert acc is not None  # per_collection non-empty guarantees at least one
    acc["n_hits_total"] = acc[total_cols].fillna(0).sum(axis=1).astype("int64")
    acc["n_hits_si"] = (acc[si_cols].fillna(0).sum(axis=1).astype("int64")
                        if si_cols else 0)
    return acc[keys + ["n_hits_total", "n_hits_si"]]


def add_acceptance_flag(
    truth_df: pd.DataFrame,
    hit_counts: pd.DataFrame,
    min_hits: int = config.ACCEPTANCE_MIN_HITS,
    min_silicon_hits: int = config.ACCEPTANCE_MIN_SILICON_HITS,
) -> pd.DataFrame:
    """Left-merge truth-hit counts onto a truth-particle table and add an
    `in_acceptance` boolean column: >= `min_hits` total hits AND >=
    `min_silicon_hits` of them silicon (CKF seed requirement; config.py).

    Particles absent from `hit_counts` (no hits at all) are treated as 0,
    not dropped.
    """
    merged = truth_df.merge(
        hit_counts, on=["file_id", "event", "idx"], how="left"
    )
    for col in ("n_hits_total", "n_hits_si"):
        merged[col] = merged[col].fillna(0).astype(int)
    merged["in_acceptance"] = ((merged["n_hits_total"] >= min_hits)
                               & (merged["n_hits_si"] >= min_silicon_hits))
    return merged


_MCPARTICLES_VERTEX_COLUMNS = {
    "generator_status": "MCParticles/MCParticles.generatorStatus",
    "vx": "MCParticles/MCParticles.vertex.x",
    "vy": "MCParticles/MCParticles.vertex.y",
    "vz": "MCParticles/MCParticles.vertex.z",
    "ex": "MCParticles/MCParticles.endpoint.x",
    "ey": "MCParticles/MCParticles.endpoint.y",
    "ez": "MCParticles/MCParticles.endpoint.z",
}

#: Recipe tag hashed into _vtx_cache_path alongside the column specification so
#: any change to the PV priority chain automatically invalidates old caches.
_PV_RECIPE = "pv_gen4_end>gen21_end>gen21_vtx>gen1_med"


def _vertex_offsets_from_df(df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-primary (generatorStatus == 1) vertex offsets (mm) relative
    to the event's true primary collision vertex:
      1. generatorStatus == 4 beam-particle endpoint (the EIC Afterburner sets
         beam.endpoint = V_PV; verified 100% present with 0.00 mm spread across
         both clean and +background 26.07.1 files; background beam entries have
         status >= 2000),
      2. generatorStatus == 21 hard-parton endpoint (or vertex when endpoint
         columns are absent; note gen21.vertex can sit at an upstream QED ISR
         vertex in ~0.01-0.1% of DIS events, whereas gen21.endpoint is at V_PV),
      3. event median of generatorStatus == 1 vertices (single-particle gun or
         synthetic test frames without beam/hard-scatter records).
    """
    cols = ["file_id", "event", "idx", "vtx_dr_mm", "vtx_dz_mm"]
    sub = df[df["generator_status"].isin((1, 4, 21))]
    p1 = sub[sub["generator_status"] == 1].copy()
    if p1.empty:
        return pd.DataFrame({
            "file_id": pd.Series(dtype="int64"),
            "event": pd.Series(dtype="int64"),
            "idx": pd.Series(dtype="int64"),
            "vtx_dr_mm": pd.Series(dtype="float64"),
            "vtx_dz_mm": pd.Series(dtype="float64"),
        })
    has_end = all(c in sub.columns for c in ("ex", "ey", "ez"))
    pv: pd.DataFrame | None = None
    if has_end:
        s4 = sub[sub["generator_status"] == 4]
        if not s4.empty:
            pv = (
                s4.drop_duplicates(subset=["file_id", "event"], keep="first")
                .set_index(["file_id", "event"])[["ex", "ey", "ez"]]
                .rename(columns={"ex": "vx", "ey": "vy", "ez": "vz"})
            )
    s21 = sub[sub["generator_status"] == 21]
    if not s21.empty:
        if has_end:
            pv21 = (
                s21.drop_duplicates(subset=["file_id", "event"], keep="first")
                .set_index(["file_id", "event"])[["ex", "ey", "ez"]]
                .rename(columns={"ex": "vx", "ey": "vy", "ez": "vz"})
            )
        else:
            pv21 = (
                s21.drop_duplicates(subset=["file_id", "event"], keep="first")
                .set_index(["file_id", "event"])[["vx", "vy", "vz"]]
            )
        pv = pv21 if pv is None else pv.combine_first(pv21)
    ev_keys = p1[["file_id", "event"]].drop_duplicates().set_index(["file_id", "event"]).index
    if pv is None or (~ev_keys.isin(pv.index)).any():
        pv_fb = p1.groupby(["file_id", "event"], sort=False)[["vx", "vy", "vz"]].median()
        pv = pv_fb if pv is None else pv.combine_first(pv_fb)
    pv = pv.rename(columns={"vx": "_pvx", "vy": "_pvy", "vz": "_pvz"}).reset_index()
    p1 = p1.merge(pv, on=["file_id", "event"], how="left")
    p1["vtx_dr_mm"] = np.hypot(p1["vx"] - p1["_pvx"], p1["vy"] - p1["_pvy"]).astype("float64")
    p1["vtx_dz_mm"] = np.abs(p1["vz"] - p1["_pvz"]).astype("float64")
    return p1[cols].reset_index(drop=True)


def _vtx_cache_path(cache_dir: str, path: str) -> str:
    spec = repr(sorted(_MCPARTICLES_VERTEX_COLUMNS.items()))
    key = hashlib.sha256(
        f"truth_vtx_offsets.v2\x00{_PV_RECIPE}\x00{spec}\x00{path}".encode()
    ).hexdigest()
    return os.path.join(cache_dir, key + ".pkl")


def read_truth_vertex_offsets(
    file_paths: list[str],
    *,
    max_failures: int = 0,
    shared_failures: dict | None = None,
) -> pd.DataFrame:
    """Read per-file truth vertex offsets (vtx_dr_mm, vtx_dz_mm) relative to
    the event primary vertex for generatorStatus == 1 particles.

    Uses its own compact per-file cache (only generatorStatus == 1 rows are
    stashed, ~15 rows/event instead of millions of background MCParticles per
    file) so the full 800-file 26.07.1 pair takes ~200 MB rather than ~80 GB
    of cache disk. Shares the caller's ``shared_failures`` skip set and budget
    with all other reads in a metric run.
    """
    cache_dir = io._CACHE_DIR
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
    if shared_failures is not None:
        skipped: list[str] = shared_failures.setdefault("skipped", [])
    else:
        skipped = []
    frames: list[pd.DataFrame] = []
    for file_id, path in enumerate(file_paths):
        if path in skipped:
            continue
        cpath = _vtx_cache_path(cache_dir, path) if cache_dir else None
        if cpath and os.path.exists(cpath):
            try:
                df = pd.read_pickle(cpath)
                df["file_id"] = file_id
                frames.append(df)
                continue
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[truth] WARNING: ignoring unusable vertex cache {cpath}: {exc}",
                    file=sys.stderr,
                )
        last_exc: Exception | None = None
        for attempt in range(2):
            try:
                tree = io.open_tree(path)
                try:
                    raw = io.read_flat(tree, _MCPARTICLES_VERTEX_COLUMNS, file_id=0)
                finally:
                    try:
                        tree.file.close()
                    except Exception:  # noqa: BLE001
                        pass
                df = _vertex_offsets_from_df(raw)
                if cpath:
                    try:
                        io._stash_pickle(df, cpath)
                    except Exception as exc:  # noqa: BLE001
                        print(
                            f"[truth] WARNING: could not stash vertex cache {cpath}: {exc}",
                            file=sys.stderr,
                        )
                df["file_id"] = file_id
                frames.append(df)
                last_exc = None
                break
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt == 0:
                    time.sleep(1)
        if last_exc is not None:
            skipped.append(path)
            print(
                f"[truth] WARNING: skipping file vertex read ({len(skipped)} failed, "
                f"max allowed = {max_failures}): {path}\n  {last_exc}",
                file=sys.stderr,
            )
            if len(skipped) > max_failures:
                raise RuntimeError(
                    f"trkperf.truth.read_truth_vertex_offsets: {len(skipped)} files failed "
                    f"(max allowed={max_failures}). First failure:"
                ) from last_exc
    if not frames:
        return pd.DataFrame({
            "file_id": pd.Series(dtype="int64"),
            "event": pd.Series(dtype="int64"),
            "idx": pd.Series(dtype="int64"),
            "vtx_dr_mm": pd.Series(dtype="float64"),
            "vtx_dz_mm": pd.Series(dtype="float64"),
        })
    return pd.concat(frames, ignore_index=True)


def filter_prompt_primary(
    truth_df: pd.DataFrame,
    vtx_df: pd.DataFrame,
    *,
    max_dr_mm: float | None = config.PROMPT_PRIMARY_MAX_DR_MM,
    max_dz_mm: float | None = config.PROMPT_PRIMARY_MAX_DZ_MM,
) -> pd.DataFrame:
    """Restrict a truth-particle table to prompt primaries within
    ``(max_dr_mm, max_dz_mm)`` of the event's primary vertex.

    A None threshold disables that axis (at least one must be finite to cut).
    Particles absent from ``vtx_df`` (e.g. generatorStatus != 1) are dropped.
    """
    merged = truth_df.merge(
        vtx_df[["file_id", "event", "idx", "vtx_dr_mm", "vtx_dz_mm"]],
        on=["file_id", "event", "idx"],
        how="left",
    )
    ok = merged["vtx_dr_mm"].notna() & merged["vtx_dz_mm"].notna()
    if max_dr_mm is not None:
        ok = ok & (merged["vtx_dr_mm"] <= float(max_dr_mm))
    if max_dz_mm is not None:
        ok = ok & (merged["vtx_dz_mm"] <= float(max_dz_mm))
    return merged.loc[ok].drop(columns=["vtx_dr_mm", "vtx_dz_mm"]).reset_index(drop=True)
