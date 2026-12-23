"""Track-finding efficiency: what fraction of truth particles were actually
reconstructed (matched to a CentralCKFTracks entry), reported both within
geometric acceptance and absolute (over all generated truth particles).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .. import binning, config, io, matching, reco, truth


def _chunk_counts(
    file_paths: list[str],
    species: list[str] | None,
    weight_threshold: float,
    min_hits: int,
    min_silicon_hits: int,
    max_failures: int,
    region: str,
    shared: dict,
    found: list,
    min_reco_hits: int = config.RECO_MIN_HITS,
    min_reco_si_hits: int = config.RECO_MIN_SILICON_HITS,
    max_vtx_dr_mm: float | None = None,
    max_vtx_dz_mm: float | None = None,
) -> pd.DataFrame:
    """Per-chunk stage of the efficiency computation: read truth, hit-layer
    counts, reco and associations for one file-list chunk, build the matched
    pairs, and aggregate to raw per-bin counts.

    Only the small count table is returned; the wide truth/reco/assoc frames
    are dropped with the call frame, so peak memory stays proportional to one
    chunk rather than the whole sample. ``shared`` (skip-set + failure
    budget) and ``found`` (collections actually read) are caller-owned and
    accumulate across chunks.

    The same region-scoped reco-track 4/3 cut that fake-rate and resolution
    apply gates the NUMERATORS here: a truth particle counts as matched only
    when its best-associated reconstructed track also carries
    >= min_reco_hits tracking hits (>= min_reco_si_hits silicon) in the
    TRACK's own region, per ``reco.read_reco_track_hit_counts(region="auto")``.
    The denominators (n_truth, truth-side n_in_acceptance) are unaffected.
    0/0 disables the gate.
    """
    spec = config.TRACKING_REGIONS[region]
    truth_df = truth.read_truth_particles(
        file_paths, max_failures=max_failures, primary_only=True, shared_failures=shared
    )
    truth_df = truth.select_primary(truth_df, species=species)
    if max_vtx_dr_mm is not None or max_vtx_dz_mm is not None:
        vtx_df = truth.read_truth_vertex_offsets(
            file_paths, max_failures=max_failures, shared_failures=shared
        )
        truth_df = io.drop_skipped_files(truth_df, file_paths, shared)
        n_before = len(truth_df)
        truth_df = truth.filter_prompt_primary(
            truth_df, vtx_df, max_dr_mm=max_vtx_dr_mm, max_dz_mm=max_vtx_dz_mm
        )
        shared["n_non_prompt_removed"] = (
            shared.get("n_non_prompt_removed", 0) + (n_before - len(truth_df))
        )

    hit_counts = truth.read_truth_hit_counts(
        file_paths, max_failures=max_failures, shared_failures=shared,
        collections=spec["collections"], found_collections=found,
        keep_particles=truth_df[["file_id", "event", "idx"]],
    )
    reco_df = reco.read_reco_tracks(file_paths, max_failures=max_failures, shared_failures=shared)
    assoc_df = matching.read_associations(
        file_paths, max_failures=max_failures, shared_failures=shared
    )
    counts = None
    if min_reco_hits > 0 or min_reco_si_hits > 0:
        counts = reco.read_reco_track_hit_counts(
            file_paths, max_failures=max_failures, shared_failures=shared,
            region="auto")   # each track judged by its own eta's region rule

    truth_df = io.drop_skipped_files(truth_df, file_paths, shared)
    reco_df = io.drop_skipped_files(reco_df, file_paths, shared)
    assoc_df = io.drop_skipped_files(assoc_df, file_paths, shared)

    truth_df = truth.add_acceptance_flag(truth_df, hit_counts, min_hits=min_hits,
                                         min_silicon_hits=min_silicon_hits)
    pairs = matching.build_matched_pairs(truth_df, reco_df, assoc_df, weight_threshold)

    if counts is not None and len(pairs):
        pairs = pairs.merge(counts.rename(columns={"idx": "rec_idx"})[
            ["file_id", "event", "rec_idx", "n_reco_hits", "n_reco_si_hits"]],
            on=["file_id", "event", "rec_idx"], how="left")
        # Unmatched rows have rec_idx NA -> the cut flags stay False there, but
        # they cannot contribute to a numerator anyway (is_matched is False).
        reco_ok = ((pairs["n_reco_hits"].fillna(-1) >= min_reco_hits)
                   & (pairs["n_reco_si_hits"].fillna(-1) >= min_reco_si_hits))
        shared["n_reco_cut_removed"] = (shared.get("n_reco_cut_removed", 0)
                                        + int((pairs["is_matched"] & ~reco_ok).sum()))
        pairs["is_matched"] = pairs["is_matched"] & reco_ok

    pairs = binning.assign_bins(pairs)
    pairs = pairs.dropna(subset=["p_bin", "eta_bin"])

    # Precompute as a plain column (rather than a groupby-agg lambda that
    # reaches back into the outer frame) - simpler to read and avoids any
    # doubt about index alignment inside the aggregation.
    pairs["matched_in_acceptance"] = pairs["is_matched"] & pairs["in_acceptance"]

    group_cols = ["species", "p_bin", "eta_bin", "p_bin_center", "eta_bin_center"]
    grouped = pairs.groupby(group_cols, observed=True)

    return grouped.agg(
        n_truth=("is_matched", "size"),
        n_in_acceptance=("in_acceptance", "sum"),
        n_matched=("is_matched", "sum"),
        n_matched_in_acceptance=("matched_in_acceptance", "sum"),
    ).reset_index()


def compute_efficiency(
    file_paths: list[str],
    species: list[str] | None = None,
    weight_threshold: float = config.MATCH_WEIGHT_THRESHOLD,
    min_hits: int | None = None,
    min_silicon_hits: int | None = None,
    max_failures: int = 0,
    region: str = "central",
    chunk_files: int = 0,
    min_reco_hits: int = config.RECO_MIN_HITS,
    min_reco_si_hits: int = config.RECO_MIN_SILICON_HITS,
    max_vtx_dr_mm: float | None = None,
    max_vtx_dz_mm: float | None = None,
) -> pd.DataFrame:
    """Compute the track-finding-efficiency table for the given files.

    Returns
    -------
    One row per (species, p_bin, eta_bin):
        species, p_bin, eta_bin, p_bin_center, eta_bin_center,
        n_truth (all generated), n_in_acceptance, n_matched,
        efficiency_within_acceptance, efficiency_within_acceptance_err,
        efficiency_absolute, efficiency_absolute_err, insufficient_stats.

    Both efficiencies are measured directly from data (matched / relevant
    denominator), not derived by multiplying a separately-computed
    acceptance table by a conditional efficiency - so
    efficiency_absolute / (n_in_acceptance / n_truth) need not exactly equal
    efficiency_within_acceptance for a given run; compare.py / report.py can
    cross-check this against metrics.acceptance's own output as a
    consistency check (see AGENTS.md).

    `region` selects the detector region for the within-acceptance
    denominator (see config.TRACKING_REGIONS); the absolute efficiency is
    region-independent. Explicit `min_hits`/`min_silicon_hits` override
    the region defaults.

    `min_reco_hits`/`min_reco_si_hits` apply the SAME reco-track quality
    floor as fake-rate and resolution (default config.RECO_MIN_HITS=4 /
    config.RECO_MIN_SILICON_HITS=3, region-scoped hit classification): a
    matched truth particle counts in the numerators only if its reconstructed
    track carries at least that many tracking hits / silicon hits. Pass 0/0
    to disable (pre-cut behaviour).

    `chunk_files` bounds peak memory by processing the file list in
    consecutive groups of at most that many files (0/None = one pass, the
    historical behaviour). Counts are additive, so per-chunk count tables are
    summed and ratios/TEfficiency C-P errors/the statistics floor are computed exactly
    once on the merged counts - the result is bit-identical to a single pass.
    `file_id` is positional within each chunk's list, which is safe because
    every truth<->reco join happens inside a chunk, never across chunks. The
    shared skip-set and failure budget cover the whole run, not each chunk.
    """
    if region not in config.TRACKING_REGIONS:
        raise ValueError(f"unknown tracking region {region!r}; "
                         f"choices {sorted(config.TRACKING_REGIONS)}")
    spec = config.TRACKING_REGIONS[region]
    if min_hits is None:
        min_hits = spec["min_hits"]
    if min_silicon_hits is None:
        min_silicon_hits = spec["min_silicon_hits"]
    shared: dict = {}
    found: list = []
    n_files = len(file_paths)
    if chunk_files and chunk_files > 0 and chunk_files < n_files:
        chunks = [file_paths[i:i + chunk_files] for i in range(0, n_files, chunk_files)]
    else:
        chunks = [list(file_paths)]
    counts = pd.concat(
        [
            _chunk_counts(c, species, weight_threshold, min_hits, min_silicon_hits,
                          max_failures, region, shared, found,
                          min_reco_hits, min_reco_si_hits,
                          max_vtx_dr_mm, max_vtx_dz_mm)
            for c in chunks
        ],
        ignore_index=True,
    )
    if len(chunks) > 1:
        group_cols = ["species", "p_bin", "eta_bin", "p_bin_center", "eta_bin_center"]
        counts = (
            counts.groupby(group_cols, observed=True)[
                ["n_truth", "n_in_acceptance", "n_matched", "n_matched_in_acceptance"]
            ]
            .sum()
            .reset_index()
        )
    result = counts

    # Bins with zero entries are absent from the groupby; right-join the full
    # grid so they are explicitly reported as insufficient statistics.
    grid = binning.full_bin_grid(species if species is not None else list(config.SPECIES))
    result = result.merge(
        grid, on=["species", "p_bin", "eta_bin"], how="right", suffixes=("", "_grid")
    )
    result["p_bin_center"] = result["p_bin_center"].fillna(result.pop("p_bin_center_grid"))
    result["eta_bin_center"] = result["eta_bin_center"].fillna(result.pop("eta_bin_center_grid"))
    for col in ("n_truth", "n_in_acceptance", "n_matched", "n_matched_in_acceptance"):
        result[col] = result[col].fillna(0).astype(int)

    with np.errstate(divide="ignore", invalid="ignore"):
        result["efficiency_absolute"] = result["n_matched"] / result["n_truth"]
        result["efficiency_within_acceptance"] = (
            result["n_matched_in_acceptance"] / result["n_in_acceptance"]
        )
    result["efficiency_absolute_err"] = binning.binomial_error(
        result["n_matched"], result["n_truth"]
    )

    result["efficiency_within_acceptance_err"] = binning.binomial_error(
        result["n_matched_in_acceptance"], result["n_in_acceptance"]
    )

    # Asymmetric TEfficiency (Clopper-Pearson) half-widths: identical in the
    # bulk, single-sided at the edges (err_low = 0 at eff = 0, err_up = 0 at
    # eff = 1) instead of the symmetric max() width alone.
    for _v, _num, _den in (
            ("efficiency_absolute", result["n_matched"], result["n_truth"]),
            ("efficiency_within_acceptance",
             result["n_matched_in_acceptance"], result["n_in_acceptance"])):
        _lo, _hi = binning.binomial_interval(_num, _den)
        result[f"{_v}_err_low"] = result[_v] - _lo
        result[f"{_v}_err_up"] = _hi - result[_v]

    # Per-COLUMN statistics floors: each efficiency is gated by its OWN
    # denominator. The row-level insufficient_stats keeps the within-
    # acceptance floor (the headline figure of merit, and always the tighter
    # side since n_in_acceptance <= n_truth) for compare/plot back-compat,
    # while plots/comparisons can use the per-column flags to stop hiding
    # well-measured efficiency_absolute bins (e.g. low-p curler rows where
    # n_truth >> 50 but the particle was out of acceptance).
    result["insufficient_stats_within_acceptance"] = (
        result["n_in_acceptance"] < config.MIN_ENTRIES_PER_BIN)
    result["insufficient_stats_absolute"] = (
        result["n_truth"] < config.MIN_ENTRIES_PER_BIN)
    result["insufficient_stats"] = result["insufficient_stats_within_acceptance"]
    result.attrs["skipped_files"] = sorted(shared.get("skipped", []))
    result.attrs["run_params"] = {
        "weight_threshold": weight_threshold, "min_hits": min_hits,
        "min_silicon_hits": min_silicon_hits, "species": species,
        "region": region, "collections": list(spec["collections"]),
        "collections_found": list(dict.fromkeys(found)),
        "chunk_files": chunk_files or 0, "n_chunks": len(chunks),
        "min_reco_hits": min_reco_hits, "min_reco_si_hits": min_reco_si_hits,
        "n_reco_cut_removed": shared.get("n_reco_cut_removed", 0),
        "prompt_primary": (max_vtx_dr_mm is not None or max_vtx_dz_mm is not None),
        "max_vtx_dr_mm": max_vtx_dr_mm, "max_vtx_dz_mm": max_vtx_dz_mm,
        "n_non_prompt_removed": shared.get("n_non_prompt_removed", 0),
    }
    # n_matched_in_acceptance is kept (not just used for the ratio): grouped
    # plots re-aggregate the within-acceptance efficiency from summed counts,
    # which needs this numerator back.
    return result
