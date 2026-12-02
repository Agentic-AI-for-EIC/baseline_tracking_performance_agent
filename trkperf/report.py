"""Output writers: JSON (machine-readable, what compare.py reads back),
markdown tables (human-readable), and simple diagnostic plots.

Kept separate from the metric modules so a metric function's return value
(a plain DataFrame) is easy to unit-test without touching the filesystem.
"""

from __future__ import annotations

import json
import os
import re
import sys
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")  # headless - this project never assumes a display
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config

#: Columns holding pandas Interval objects, which are not JSON-serialisable.
#: They are stringified for JSON/markdown output; the *_center columns carry
#: the numeric information forward for plotting and for compare.py's
#: bin-alignment join.
_INTERVAL_COLUMNS = ("p_bin", "eta_bin")


def _import_root():
    """Lazy-import PyROOT (a heavy dependency) only when ROOT output is needed."""
    import ROOT

    ROOT.gROOT.SetBatch(True)  # headless
    return ROOT


def _json_safe(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in _INTERVAL_COLUMNS:
        if col in out.columns:
            out[col] = out[col].astype(str)
    return out


def to_json(df: pd.DataFrame, path: str, meta: dict | None = None) -> None:
    """Write a metric result DataFrame to JSON as {"meta": ..., "data": [...]}.

    `meta` should record everything needed to reproduce the run: dataset
    tag, campaign, minQ2 tier(s), file count, matching threshold, etc. - see
    AGENTS.md's Definition of done.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    meta = dict(meta or {})
    meta.setdefault("written_at_utc", datetime.now(timezone.utc).isoformat())

    # Round-trip through pandas' own JSON encoder first: it already knows
    # how to turn numpy int64/float64/bool_ and NaN into plain
    # JSON-safe/null values, which the stdlib json module does not.
    data = json.loads(_json_safe(df).to_json(orient="records"))
    payload = {"meta": meta, "data": data}
    with open(path, "w") as f:
        json.dump(payload, f, indent=2)

def read_json(path: str) -> tuple[pd.DataFrame, dict]:
    """Inverse of to_json: returns (DataFrame, meta dict)."""
    with open(path) as f:
        payload = json.load(f)
    return pd.DataFrame(payload["data"]), payload.get("meta", {})


def to_markdown_table(df: pd.DataFrame, path: str) -> None:
    """Write a metric result DataFrame as a markdown table."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        f.write(_json_safe(df).to_markdown(index=False))
        f.write("\n")


#: Columns whose values are human-readable code names (species, etc.) that
#: must be encoded as an integer code in the ROOT output - TNtuple branches
#: can only hold floats. The mapping is derived at write time and recorded in
#: the file's metadata so a human can decode the codes when analysing by hand.
_ROOT_STRING_COLUMNS = ("species", "truth_species", "reco_species")


def to_root(df: pd.DataFrame, path: str, tree_name: str = "data", meta: dict | None = None):
    """Write a metric result DataFrame to a ROOT file as a TNtuple.

    Intended for *manual* follow-up analysis and plotting in a ROOT session:
    the same per-bin numbers that go into the JSON/markdown output are exposed
    as a flat tuple a human can query with ROOT cut expressions (e.g.
    ``Tree->Draw("sigma:p_bin_center", "fit_converged && !insufficient_stats",
    "colz")`` for the resolution rows worth trusting).

    Just as with :func:`fit_gaussian_core`, the ROOT output is produced with
    the same ROOT libraries used elsewhere in the project, so the tuples a
    human draws match what trkperf computed.

    Species/code columns (species, truth_species, reco_species) are encoded as
    integer codes (0,1,2,...) matching the order in config.SPECIES, and the
    ``species_code`` -> name legend is stored as TNamed objects (``species_code_<n>``)
    alongside the ``meta_<key>`` provenance entries - not a RunInfo TTree
    (PyROOT does not transparently reflect Python-str reassignment into a
    char[] branch buffer, which silently drops the strings). All numeric/boolean columns become TNtuple
    branches (booleans as 0/1, NaN stays NaN). The ``p_bin``/``eta_bin``
    string intervals are dropped - their centres (p_bin_center /
    eta_bin_center) carry the same information and are kept.

    Parameters
    ----------
    df:
        A metric result DataFrame (one row per bin).
    path:
        Output ``.root`` file path.
    tree_name:
        Name of the TNtuple holding the per-bin data (default "data").
    meta:
        Provenance dict recorded in the ``RunInfo`` tree alongside the
        species legend, for reproducibility.
    """
    from . import config

    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)

    species_names = list(config.SPECIES)
    name_to_code = {name: i for i, name in enumerate(species_names)}

    def code_for(name) -> float:
        if name is None or (isinstance(name, float) and np.isnan(name)):
            return -1.0  # sentinel: no/unknown species
        return float(name_to_code.get(str(name), -1.0))

    # Build the list of float branches: one per numeric column, plus an
    # integer code column for each species/string column.
    branches: list[tuple[str, list[float]]] = []
    branch_names: list[str] = []
    for col in df.columns:
        if col in _ROOT_STRING_COLUMNS:
            branch = f"{col}_code"
            branch_names.append(branch)
            branches.append((branch, df[col].map(code_for).astype(float).tolist()))
        elif col in ("p_bin", "eta_bin"):
            continue  # centres carry the bin information
        else:
            try:
                values = df[col].astype(float).tolist()
            except (ValueError, TypeError) as exc:
                raise TypeError(
                    f"trkperf.report.to_root: column {col!r} is neither numeric "
                    f"nor a registered string column {_ROOT_STRING_COLUMNS} - "
                    "add it there (with a code legend) or drop it before writing."
                ) from exc
            branch_names.append(col)
            branches.append((col, values))

    _root = _import_root()
    f = _root.TFile.Open(path, "RECREATE")
    nt = _root.TNtuple(tree_name, tree_name, ":".join(branch_names))
    n_rows = len(df)
    const = np.full((n_rows, len(branch_names)), np.nan, dtype=np.float32)
    arrays = {name: np.asarray(vals, dtype=np.float64) for name, (_, vals) in zip(branch_names, branches)}
    for j, name in enumerate(branch_names):
        const[:, j] = arrays[name]
    for i in range(n_rows):
        nt.Fill(const[i])
    nt.Write()

    # Companion metadata: provenance + the species-code legend, stored as
    # TNamed objects in the file directory so a human can decode the integer
    # species_code branches when analysing the tuple by hand. (A TTree of C
    # char-array branches is avoided here - PyROOT does not transparently
    # reflect Python-str reassignment into a char[] branch buffer, which
    # silently drops the strings.)
    for key, value in (meta or {}).items():
        f.WriteObject(_root.TNamed(f"meta_{key}", str(value)), f"meta_{key}")
    for name in species_names:
        code = name_to_code[name]
        f.WriteObject(_root.TNamed(f"species_code_{code}", name), f"species_code_{code}")
    f.WriteObject(_root.TNamed("species_code_-1", "unknown/no species"), "species_code_-1")
    f.Close()


#: Distinct matplotlib marker styles assigned to the distinct values of the
#: marker column (e.g. the ~16 eta bins) so the third dimension (here: which
#: eta region a point comes from) is readable from the symbol alone without
#: relying on color, which is reserved for the group column (species).
_MARKER_STYLES = [
    "o", "s", "^", "v", "D", "P", "X", "*", "H",
    "+", "x", "d", "1", "2", "3", "4",
]


#: eta-bin-center -> detector region. Bin centres fall at +-0.25, +-0.75,
#: +-1.25, +-1.75, ... so config.BARREL_ETA_MAX = 1.5 (a bin EDGE) splits
#: cleanly between bins: |centre| < 1.5 is barrel, beyond is endcap.
def eta_region(center: float) -> str:
    """Detector region (barrel / forward endcap / backward endcap) for an eta-bin centre."""
    if not np.isfinite(center):
        return "unknown"
    if abs(center) < config.BARREL_ETA_MAX:
        return "barrel"
    return "forward endcap" if center > 0 else "backward endcap"


#: Species groups for the per-region grouped plots: charge-conjugate pairs
#: merge into one curve (e+/e- etc.); proton and antiproton stay separate
#: curves. Labels are plot-only; JSON tables keep the full species axis.
SPECIES_GROUPS: dict[str, str] = {
    "e-": "e+/e-", "e+": "e+/e-",
    "pi+": "pi+/pi-", "pi-": "pi+/pi-",
    "K+": "K+/K-", "K-": "K+/K-",
    "proton": "proton", "antiproton": "antiproton",
}


def aggregate_eta_species(
    df: pd.DataFrame, value_col: str, err_col: str | None,
    count_cols: tuple[str, str] | None = None,
    eta_region_filter: str | None = None,
    eta_window: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Aggregate a metric table over eta regions x species groups, recomputing
    the value from summed counts (exact for count-based metrics).

    Parameters
    ----------
    count_cols:
        ``(numerator, denominator)`` count columns to sum within each
        (species group, eta region, p bin), e.g. ``("n_in_acceptance",
        "n_generated")``. The value becomes numerator/denominator with a
        TEfficiency (Clopper-Pearson) error. If None (resolution sigmas), the value is the
        n_matched-weighted mean over the group; the error propagates
        the members' sigma_err as sqrt(sum (N_i e_i)^2)/sum N_i
        (carries the bootstrap tail inflation), falling back to
        value/sqrt(2 sum(n_matched)) when member errors are absent
        (inverse-variance weights were self-referential through sigma/N).

    Returns a DataFrame with ``species_group``, ``eta_region``,
    ``p_bin_center``, the value/err columns, summed ``n`` and a recomputed
    ``insufficient_stats`` flag (summed n < 50) - shaped so
    :func:`plot_metric_vs_p` draws it with ``group_col="species_group"``
    and ``marker_col="eta_region"``.
    """
    from . import binning

    work = df.copy()
    work["species_group"] = work["species"].map(
        lambda s: SPECIES_GROUPS.get(s, s)) if "species" in work.columns else "all"
    work["eta_region"] = work["eta_bin_center"].map(eta_region)
    if eta_region_filter is not None:
        # One plot per detector region (barrel/forward/backward endcap):
        # keep only that region's bins. Pair with the region-correct rule
        # (central JSONs for barrel, <region>-rule JSONs for endcaps).
        work = work[work["eta_region"] == eta_region_filter]
        if work.empty:
            return pd.DataFrame(
                columns=["species_group", "eta_region", "p_bin_center",
                         value_col, err_col or "err",
                         (err_col or "err") + "_low",
                         (err_col or "err") + "_up",
                         "n", "insufficient_stats"])
    if eta_window is not None:
        # Narrower-than-region slice (e.g. |eta| < 1.0 inside the barrel):
        # keep bins whose centre falls in [lo, hi]. Composes with the region
        # filter above (intersection).
        lo, hi = eta_window
        work = work[(work["eta_bin_center"] >= lo) & (work["eta_bin_center"] <= hi)]
        if work.empty:
            return pd.DataFrame(
                columns=["species_group", "eta_region", "p_bin_center",
                         value_col, err_col or "err",
                         (err_col or "err") + "_low",
                         (err_col or "err") + "_up",
                         "n", "insufficient_stats"])
    group_keys = ["species_group", "eta_region", "p_bin_center"]
    rows = []
    for keys, sub in work.groupby(group_keys, observed=True):
        row = dict(zip(group_keys, keys))
        n = 0
        if count_cols is not None:
            num_col, den_col = count_cols
            n_total = float(sub[den_col].sum())
            n = n_total
            if num_col in sub.columns:
                k = float(sub[num_col].sum())
            else:
                # Older result files predate the kept numerator column: the
                # value IS numerator/denominator (NaN only where the
                # denominator is 0), so sum(value * denom) recovers it exactly.
                if not getattr(aggregate_eta_species, "_warned_recovery", False):
                    print("[report] NOTE: numerator column "
                          f"{num_col!r} absent - recovering it as "
                          "sum(value * denominator); exact wherever the value "
                          "is numerator/denominator", file=sys.stderr)
                    aggregate_eta_species._warned_recovery = True
                k = float((sub[value_col].fillna(0).astype(float)
                           * sub[den_col].fillna(0).astype(float)).sum())
            with np.errstate(divide="ignore", invalid="ignore"):
                row[value_col] = k / n_total if n_total > 0 else np.nan
            if err_col:
                row[err_col] = float(binning.binomial_error(k, n_total))
                _lo, _hi = binning.binomial_interval(k, n_total)
                if n_total > 0 and np.isfinite(row[value_col]):
                    row[err_col + "_low"] = float(row[value_col] - _lo)
                    row[err_col + "_up"] = float(_hi - row[value_col])
                else:
                    row[err_col + "_low"] = np.nan
                    row[err_col + "_up"] = np.nan
        else:
            vals = sub[value_col].to_numpy(dtype=float)
            errs = (sub[err_col].to_numpy(dtype=float) if err_col and err_col in sub.columns
                    else np.full_like(vals, np.nan))
            ok = np.isfinite(vals)
            if "fit_converged" in sub.columns:
                # A non-converged fit carries no meaningful width even when a
                # number is present: exclude it rather than averaging it in.
                ok = ok & (sub["fit_converged"].to_numpy() == True)  # noqa: E712
            nvs = (sub["n_matched"].to_numpy(dtype=float)
                   if "n_matched" in sub.columns else np.ones_like(vals))
            ok = ok & (nvs > 0)
            if ok.sum() > 0:
                # N-weighted mean of the widths. NOT inverse-variance: the
                # per-bin sigma_err is itself derived from sigma/sqrt(2N),
                # so 1/err^2 weighting re-introduces an N-bias and (with
                # inflated errors in thin bins) skewed whole grouped curves
                # 14-23% low on 26.07.1. Width-of-width error for the pooled
                # value: sigma_pooled / sqrt(2 * sum(N)) (Gaussian core).
                w = nvs[ok]
                row[value_col] = float(np.sum(vals[ok] * w) / w.sum())
                n = float(w.sum())          # entries actually in the pooled mean
                if err_col:
                    e_ok = np.nan_to_num(errs[ok], nan=0.0, posinf=0.0)
                    if n > 0 and np.isfinite(errs[ok]).any():
                        # propagate the MEMBERS' sigma_err (which carry the
                        # bootstrap tail inflation) through the N-weighted
                        # mean: sqrt(sum (w_i e_i)^2) / sum w_i - same
                        # convention as bkg_over_clean_ratio.
                        row[err_col] = float(np.sqrt(np.sum((w * e_ok) ** 2)) / n)
                    else:
                        row[err_col] = (float(row[value_col] / np.sqrt(2.0 * n))
                                        if n > 0 else np.nan)
            else:
                row[value_col] = np.nan
                n = 0.0
                if err_col:
                    row[err_col] = np.nan
        row["n"] = n
        row["insufficient_stats"] = bool(n < config.MIN_ENTRIES_PER_BIN)
        rows.append(row)
    return pd.DataFrame(rows)


#: Acceptance-rule name (as stored in result metadata) -> the eta_region
#: label whose bins that rule judges. A rule file covers the full eta grid,
#: but a region's figures must only show its own bins: a backward-rule curve
#: at positive eta (or vice versa) is a dead zero by construction, not a
#: measurement.
RULE_TO_ETA_REGION: dict[str, str] = {
    "central": "barrel",
    "backward": "backward endcap",
    "forward": "forward endcap",
}


def eta_centers_for_rule(centers, rule: str | None) -> list:
    """Filter eta-bin centers down to the region a rule judges.

    Unknown/absent rule (e.g. older JSONs without the metadata field) keeps
    every bin, preserving the old behaviour.
    """
    want = RULE_TO_ETA_REGION.get(rule or "")
    if want is None:
        return sorted(centers)
    return sorted(c for c in centers if eta_region(c) == want)


def aggregate_species_eta_bin(
    df: pd.DataFrame, value_col: str, err_col: str | None,
    count_cols: tuple[str, str] | None = None,
    eta_center: float | None = None,
) -> pd.DataFrame:
    """Aggregate one eta bin over species groups, recomputing the value from
    summed counts (exact for count-based metrics).

    Same grouping convention as :func:`aggregate_eta_species` (charge
    pairs merged, proton/antiproton separate) but WITHOUT any eta
    aggregation: one figure per (region-rule file, eta bin) keeps the full
    0.5-wide eta granularity, so eta-dependent structures (e.g. the
    barrel/endcap transition) are never averaged away. Implemented by
    filtering to the bin and delegating to :func:`aggregate_eta_species`,
    so the counts, errors and statistics floor are identical.
    """
    sub = df[df["eta_bin_center"] == eta_center].copy()
    if sub.empty:
        return pd.DataFrame(
            columns=["species_group", "p_bin_center",
                     value_col, err_col or "err",
                         (err_col or "err") + "_low",
                         (err_col or "err") + "_up",
                         "n", "insufficient_stats"])
    out = aggregate_eta_species(sub, value_col, err_col, count_cols=count_cols,
                                eta_region_filter=None)
    return out.drop(columns=["eta_region"])


def bkg_over_clean_ratio(
    clean_df: pd.DataFrame, bkg_df: pd.DataFrame,
    value_col: str, err_col: str | None,
    count_cols: tuple[str, str],
    eta_region_filter: str | None = None,
    eta_window: tuple[float, float] | None = None,
) -> pd.DataFrame:
    """Background-over-clean ratio of a metric, per species group and p.

    Each side is pooled over the selected eta bins into one value per
    (species group, p bin): count-based metrics sum ``count_cols``
    numerator/denominator (TEfficiency C-P per-side half-span); a width/σ metric with
    ``count_cols=None`` pools n_matched-weighted (error propagated from
    members' sigma_err), the
    same estimator as :func:`aggregate_eta_species`. Then
    ``ratio = v_bkg / v_clean``. clean and bkg are INDEPENDENT samples, so the
    ratio's band combines the two SIDES' own intervals - count metrics
    propagate their per-side Clopper-Pearson endpoints through
    Newcombe/MOVER-R directional (Fieller closed form) combination of the
    per-side Clopper-Pearson endpoints; zero numerator ->
    ``[0, hi_b/sqrt(lo_c(2v_c-lo_c))]``); sigma metrics use the Gaussian
    delta method (finite even when the numerator is exactly 0). The ratio
    is never treated as a binomial fraction itself. A cell is
    flagged insufficient when
    either side lacks statistics, so a ratio never mixes a real number
    against a thin one. ratio 1 = background changed nothing; <1
    (efficiency) or >1 (fake rate, sigma) shows the impact. Pooling first
    (not averaging per-bin ratios) keeps the statistic exact and avoids
    eta-region fan-out when no region is selected.
    """
    from . import binning

    def prepared(df):
        w = df.copy()
        w["species_group"] = (w["species"].map(lambda s: SPECIES_GROUPS.get(s, s))
                              if "species" in w.columns else "all")
        if "eta_bin_center" in w.columns:
            if eta_region_filter is not None:
                w = w[w["eta_bin_center"].map(eta_region) == eta_region_filter]
            if eta_window is not None:
                lo, hi = eta_window
                w = w[(w["eta_bin_center"] >= lo) & (w["eta_bin_center"] <= hi)]
        return w

    def sigma_valid(w):
        ok = np.isfinite(w[value_col])
        if "fit_converged" in w.columns:
            ok = ok & (w["fit_converged"] == True)  # noqa: E712
        if "n_matched" in w.columns:
            ok = ok & (w["n_matched"].to_numpy(dtype=float) > 0)
        return ok

    wc, wb = prepared(clean_df), prepared(bkg_df)
    jkeys: list = []
    vk: set = set()
    if count_cols is None:
        # POOL ONLY OVER CELLS VALID ON BOTH SIDES. Each side's converged
        # sigma set differs (thin bkg cells drop out); pooling each side
        # over its OWN cell set makes clean average far-|eta| wide-sigma
        # cells that bkg cannot contribute - a Simpson composition bias
        # that faked 0.6-0.9 "improvement" dips in the ratio figures.
        # Gating happens via ZERO WEIGHTS inside pooled() (not by dropping
        # rows), so every (species_group, p_bin) cell keeps an explicit
        # output row - n=0, v=NaN, insufficient_stats=True - never a
        # silent gap (AGENTS.md definition of done). Each side still pools
        # with its OWN n_matched weights over the shared cells (standard
        # per-sample N-weighting); weighting both sides by the clean N
        # instead shifts a few endcap points by ~1-4 % - a documented
        # estimator choice, not a bug.
        jkeys = [k for k in ("species", "p_bin_center", "eta_bin_center")
                 if k in wc.columns and k in wb.columns]
        if jkeys:
            vk = (set(map(tuple, wc.loc[sigma_valid(wc), jkeys].to_numpy()))
                  & set(map(tuple, wb.loc[sigma_valid(wb), jkeys].to_numpy())))

    def pooled(w):
        if w.empty:
            return pd.DataFrame(columns=["species_group", "p_bin_center", "v", "e", "n"])
        keys = ["species_group", "p_bin_center"]
        if count_cols is not None:
            # count-based metric (acceptance/efficiency/fake-rate): sum the
            # numerator/denominator over the region's eta bins.
            num_col, den_col = count_cols
            g = (w.groupby(keys, observed=True)
                 .agg(num=(num_col, "sum"), den=(den_col, "sum")).reset_index())
            with np.errstate(divide="ignore", invalid="ignore"):
                g["v"] = g["num"] / g["den"]
            g["e"] = binning.binomial_error(g["num"], g["den"])
            g["n"] = g["den"]
            # per-side binomial C-P interval ENDPOINTS - the ratio of two
            # independent samples is itself NOT a binomial fraction: combine
            # the two intervals below, never re-fit a binomial to the ratio.
            g["v_lo"], g["v_hi"] = binning.binomial_interval(g["num"], g["den"])
        else:
            # width/σ metric (resolution): N-weighted mean over the region's
            # eta bins (NOT inverse-variance - sigma_err is itself
            # sigma/sqrt(2N), see aggregate_eta_species). Cells invalid on
            # either side get weight 0 HERE (row stays, group stays);
            # count metrics keep their full identical grids.
            ok = sigma_valid(w)
            if jkeys:
                ok = ok & np.array([tuple(x) in vk
                                    for x in w[jkeys].to_numpy()], dtype=bool)
            ncol = "n_matched" if "n_matched" in w.columns else None
            if ncol:
                ok = ok & (w[ncol].to_numpy(dtype=float) > 0)
                w = w.assign(_w=np.where(ok, w[ncol].to_numpy(dtype=float), 0.0))
            else:
                w = w.assign(_w=np.where(ok, 1.0, 0.0))
            w["_wv"] = w["_w"] * w[value_col].to_numpy(dtype=float)
            g = w.groupby(keys, observed=True).agg(
                _w=("_w", "sum"), _wv=("_wv", "sum")).reset_index()
            # n = entries ACTUALLY in the pooled mean (converged rows only),
            # matching aggregate_eta_species - a cell whose ≥50 matches were
            # all non-converged must stay insufficient_stats, not pass a floor
            # counted from the rows excluded above.
            g["n"] = g["_w"]
            if err_col and err_col in w.columns:
                # Propagate the MEMBERS' per-bin sigma_err (which carry the
                # bootstrap tail inflation) through the N-weighted mean:
                #   e_pool = sqrt(sum (N_i e_i)^2) / sum N_i
                # v/sqrt(2N) would silently discard that inflation.
                e_i = np.nan_to_num(w[err_col].to_numpy(dtype=float),
                                    nan=0.0, posinf=0.0)
                w = w.assign(_we2=np.where(
                    ok, (w["_w"].to_numpy(dtype=float) * e_i) ** 2, 0.0))
                ge = w.groupby(keys, observed=True)["_we2"].sum().reset_index()
                g = g.merge(ge, on=keys, how="left")
            with np.errstate(divide="ignore", invalid="ignore"):
                g["v"] = g["_wv"] / g["_w"]
                if "_we2" in g.columns:
                    g["e"] = np.sqrt(g["_we2"]) / g["_w"]
                else:
                    g["e"] = g["v"] / np.sqrt(2.0 * g["_w"])
            g.loc[g["_w"] <= 0, ["v", "e"]] = np.nan
        keep = keys + ["v", "e", "n"]
        if count_cols is not None:
            keep += ["v_lo", "v_hi"]
        return g[keep]

    ca, ba = pooled(wc), pooled(wb)
    out_cols = ["species_group", "p_bin_center",
                "ratio", "ratio_err", "ratio_err_low", "ratio_err_up",
                "insufficient_stats"]
    if ca.empty and ba.empty:
        return pd.DataFrame(columns=out_cols)
    # Both sides emit a row per (species_group, p_bin) that appears in the
    # (region-filtered) input frames, so the join keeps the full grid;
    # one-side-only keys surface through the suffixed NaN columns below.
    m = ca.merge(ba, on=["species_group", "p_bin_center"], how="outer",
                 suffixes=("_clean", "_bkg"))
    for col in ("v_clean", "e_clean", "n_clean", "v_bkg", "e_bkg", "n_bkg"):
        m[col] = m[col].fillna(0.0 if col.startswith("n") else np.nan)
    if count_cols is not None:
        # one-side-empty outer joins lack the endpoint columns entirely
        for col in ("v_lo_clean", "v_hi_clean", "v_lo_bkg", "v_hi_bkg"):
            if col not in m.columns:
                m[col] = np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        m["ratio"] = m["v_bkg"] / m["v_clean"]
        # Two INDEPENDENT samples: clean and bkg fractions are separate
        # binomial samples (their numerator/denominator counts never share
        # an event), so the ratio's uncertainty combines the two SIDES'
        # intervals - it is not itself a binomial fraction and no
        # binomial_interval is ever taken on the ratio.
        #  count metrics: Newcombe/MOVER-R from the per-side C-P endpoints
        #    (independent samples; zero numerator handled one-sidedly)
        #  width (sigma) metrics: Gaussian delta method on the independent
        #    per-side errors, r +/- sqrt((eb/c)^2 + (b*ec/c^2)^2).
        den = m["v_clean"]
        if count_cols is not None:
            # Newcombe/MOVER-R band for the ratio of two INDEPENDENT
            # binomial fractions, from each side's own C-P endpoints
            # (binning.ratio_interval_mover): directional quadratic roots
            # pairing (-b,+c) for the lower and (+b,-c) for the upper limit.
            _r, _rl, _ru = binning.ratio_interval_mover(
                m["v_bkg"], m.get("v_lo_bkg"), m.get("v_hi_bkg"),
                m["v_clean"], m.get("v_lo_clean"), m.get("v_hi_clean"))
            m["ratio"] = _r
            m["ratio_err_low"] = (m["ratio"] - _rl).clip(lower=0.0)
            m["ratio_err_up"] = (_ru - m["ratio"]).clip(lower=0.0)
            m["ratio_err"] = m[["ratio_err_low", "ratio_err_up"]].max(axis=1)
            m = m.drop(columns=[c for c in ("v_lo_bkg", "v_hi_bkg",
                                            "v_lo_clean", "v_hi_clean")
                               if c in m.columns])
        else:
            m["ratio_err"] = np.sqrt(
                (m["e_bkg"] / den) ** 2
                + (m["v_bkg"] * m["e_clean"] / den ** 2) ** 2)
            m["ratio_err_low"] = m["ratio_err_up"] = m["ratio_err"]
    # Undefined denominator (v_clean == 0, e.g. a fake-rate bin with zero
    # clean fakes but >0 background fakes): IEEE would report +/-inf, but an
    # infinite ratio is not a measurement - NaN it, like compare.py's
    # _safe_divide. (NaN rows are dropped by the plot's insufficiency mask.)
    bad = ~(np.isfinite(den) & (den != 0))
    m.loc[bad, ["ratio", "ratio_err", "ratio_err_low", "ratio_err_up"]] = np.nan
    m["insufficient_stats"] = ((m["n_clean"] < config.MIN_ENTRIES_PER_BIN)
                               | (m["n_bkg"] < config.MIN_ENTRIES_PER_BIN))
    return m[["species_group", "p_bin_center", "ratio", "ratio_err",
              "ratio_err_low", "ratio_err_up", "insufficient_stats"]]


def plot_bkg_over_clean_ratio(
    clean_df, bkg_df, value_col, err_col, path, *,
    count_cols=None, eta_region_filter=None, eta_window=None,
    title=None, y_label="bkg / clean", group_col="species_group",
    ymin=None, ymax=None, cl_hint=None,
) -> pd.DataFrame:
    """Plot :func:`bkg_over_clean_ratio` (background / clean) vs momentum p."""
    m = bkg_over_clean_ratio(clean_df, bkg_df, value_col, err_col,
                             count_cols=count_cols, eta_region_filter=eta_region_filter,
                             eta_window=eta_window)
    plot_metric_vs_p(m, "ratio", "ratio_err", path, group_col=group_col,
                     title=title or "background / clean", y_label=y_label,
                     ymin=ymin, ymax=ymax, cl_hint=cl_hint)
    return m



#: ten bright, mutually distinct hues; the 16-bin eta grid cycles them, with
#: the second cycle dashed (see _eta_linestyles) so no figure repeats a hue
#: as a mere shade change.
_BRIGHT10 = ["blue", "darkorange", "green", "red", "purple",
             "brown", "magenta", "cyan", "lime", "goldenrod"]


def _is_eta_label(g) -> bool:
    return isinstance(g, str) and bool(
        re.match(r"^\[(-?\d+\.\d+),(-?\d+\.\d+)\]$", g))


def _eta_bin_index(label: str):
    """Position of an eta-bin label in the GLOBAL 0.5-wide grid (ascending
    eta), so a bin's style never depends on which bins a figure contains."""
    if not _is_eta_label(label):
        return None
    lo = float(label[1:label.index(",")])
    for i, (a, b) in enumerate(zip(config.ETA_BIN_EDGES[:-1],
                                   config.ETA_BIN_EDGES[1:])):
        if abs(a - lo) < 5e-3:   # labels carry 2 decimals; tolerate
            # non-dyadic edge grids instead of falling back to grey
            return i
    return None


def _eta_linestyles(groups: list) -> dict:
    """Solid for grid slots 0-9, dashed for 10-15; empty dict for non-eta
    group labels (everywhere else linestyles keep meaning nothing)."""
    if groups and all(_is_eta_label(g) for g in groups):
        return {g: ("-" if _eta_bin_index(g) is not None
                    and _eta_bin_index(g) < 10 else "--") for g in groups}
    return {}


def _color_map_for(groups: list) -> dict:
    """Species/group -> colour, from a CANONICAL order, not per-figure
    appearance order. A dataset missing one species (e.g. e+ absent from the
    bkg sample) used to shift every later species onto its neighbour's
    colour, so the same particle was drawn in different colours in the clean
    and bkg figures. Index by the fixed master list instead; names outside
    all masters (renamed productions) append deterministically.

    Eta-bin labels (the acceptance eta-slice survey) get the bright _BRIGHT10
    palette keyed by the bin's position in the global eta grid - same bin,
    same colour in EVERY figure, whatever species-group figure it appears in.
    """
    if groups and all(_is_eta_label(g) for g in groups):
        return {g: _BRIGHT10[_eta_bin_index(g) % len(_BRIGHT10)]
                if _eta_bin_index(g) is not None else "0.4"
                for g in groups}
    species_master = sorted(config.SPECIES)
    group_master = sorted(set(SPECIES_GROUPS.values()))
    master = (species_master if set(groups) <= set(species_master)
              else group_master if set(groups) <= set(group_master)
              else species_master)
    extended = master + [g for g in sorted(groups) if g not in master]
    cmap = plt.get_cmap("tab10" if len(extended) <= 10 else "tab20")
    return {g: cmap(extended.index(g) % cmap.N) for g in groups}


def _markers_for(values: list) -> dict:
    """Map each sorted `values` entry to a distinct marker style, cycling the
    built-in list if there are more values than styles."""
    return {v: _MARKER_STYLES[i % len(_MARKER_STYLES)] for i, v in enumerate(values)}


def plot_metric_vs_p(
    df: pd.DataFrame,
    value_col: str,
    err_col: str | None,
    path: str,
    group_col: str = "species",
    x_col: str = "p_bin_center",
    title: str | None = None,
    y_label: str | None = None,
    log_x: bool = True,
    log_y: bool = False,
    marker_col: str | None = None,
    group_color: str | None = None,
    ymin: float | None = None,
    ymax: float | None = None,
    marker_legend_loc: str = "upper right",
    legend_title: str | None = None,
    cl_hint: str | None = None,
    insufficient_col: str | None = None,
) -> None:
    """`value_col` vs `x_col`, one curve per distinct `group_col` value.

    Colours encode the group (species); if `marker_col` is given (e.g.
    ``eta_bin_center``), its distinct values are additionally encoded with
    **different marker symbols**, so each (species, eta-region) series is
    distinguishable within a single curve without merging eta bins together.
    All markers are drawn **open** (unfilled) so overlapping series remain
    readable on any background.

    If `group_color` is set (e.g. ``"black"`` for the fake-rate metric, whose
    rows carry no species), every series is drawn in that single colour and
    the colour legend is omitted, leaving the marker shapes alone to separate
    the series.

    Skips rows flagged insufficient_stats if that column is present, so thin
    bins do not visually masquerade as real measurements. With ``log_y=True``
    the y-axis is log-scaled (useful when values span orders of magnitude,
    e.g. very small fake rates), and rows with ``value_col <= 0`` are dropped
    from the plot — zero has no representation on a log axis; such bins are
    simply absent rather than drawn at an invented floor value. ``ymin`` sets
    the y-axis lower limit explicitly (e.g. 1e-5 so very small fake rates stay
    readable while the axis still spans the physical range); it only makes
    sense to use it with ``log_y=True``. Both legends sit OUTSIDE the axes
    (species top-right, markers bottom-right) so legend boxes never cover
    data points; ``marker_legend_loc`` is kept for signature compatibility
    only.
    """
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    plot_df = df
    # Per-column insufficiency: a table may carry several value columns with
    # DIFFERENT denominators (efficiency_absolute is gated by n_truth, not by
    # the tighter within-acceptance n_in_acceptance) - plot_metric_vs_p must
    # drop rows insufficient FOR THIS COLUMN, else well-measured values get
    # hidden by an unrelated column's floor.
    icol = (insufficient_col if insufficient_col and insufficient_col in df.columns
            else ("insufficient_stats" if "insufficient_stats" in df.columns else None))
    if icol:
        plot_df = df[~df[icol].astype(bool)]
    if log_y:
        plot_df = plot_df[plot_df[value_col] > 0]

    groups = [None] if group_col not in plot_df.columns else sorted(
        g for g in plot_df[group_col].dropna().unique()
    )
    markers = [None]
    marker_map = {}
    if marker_col and marker_col in plot_df.columns:
        markers = sorted(m for m in plot_df[marker_col].dropna().unique())
        marker_map = _markers_for(markers)
    # One colour per named group (with its own legend), whether or not a
    # marker column is also in play - without this, a marker-less plot
    # (e.g. the eta-slice survey) draws anonymous coloured curves.
    if group_color is None and group_col in plot_df.columns:
        color_map = _color_map_for(list(groups))
        ls_map = _eta_linestyles(list(groups))
    else:
        color_map = None
        ls_map = {}

    if group_color is not None:
        color_map = None  # single-colour mode: no species colour legend

    fig, ax = plt.subplots(figsize=(7, 5))
    for group in groups:
        for m in markers:
            sub = plot_df if group is None else plot_df[plot_df[group_col] == group]
            if m is not None:
                sub = sub[sub[marker_col] == m]
            sub = sub.sort_values(x_col)
            if sub.empty:
                continue
            if err_col and (f"{err_col}_low" in plot_df.columns
                            and f"{err_col}_up" in plot_df.columns):
                # TEfficiency (Clopper-Pearson) intervals are asymmetric
                # near 0/100 %: plot the true two-sided bars.
                yerr = np.vstack([
                    sub[f"{err_col}_low"].to_numpy(dtype=float),
                    sub[f"{err_col}_up"].to_numpy(dtype=float)])
            else:
                yerr = sub[err_col] if err_col else None
            color = group_color if group_color is not None else (
                color_map[group] if color_map is not None else None
            )
            ax.errorbar(
                sub[x_col], sub[value_col], yerr=yerr,
                marker=marker_map.get(m, "o"),
                color=color,
                fillstyle="none", mfc="none", mec=color,
                linestyle=ls_map.get(group, "-"), lw=0.8, alpha=0.8,
                capsize=2, markersize=4,
            )
    if log_x:
        ax.set_xscale("log")
    if log_y:
        ax.set_yscale("log")
    if ymin is not None and ymax is not None:
        ax.set_ylim(ymin, ymax)
    elif ymin is not None:
        ax.set_ylim(bottom=ymin)
    elif ymax is not None:
        ax.set_ylim(top=ymax)
    ax.set_xlabel("p [GeV]")
    _lbl = y_label or value_col
    if cl_hint:
        if len(_lbl) + len(cl_hint) > 52:
            _lbl = f"{_lbl}\n[{cl_hint}]"   # wrap: long hints clipped the axis title
        else:
            _lbl = f"{_lbl}  [{cl_hint}]"
    ax.set_ylabel(_lbl)
    if title:
        ax.set_title(title)

    if color_map is not None and group_color is None:
        handles = [
            plt.Line2D([0], [0], color=color_map[g], marker="o",
                       linestyle=ls_map.get(g, "-"),
                       lw=1.2, ms=4, fillstyle="none", mfc="none")
            for g in groups
        ]
        labels = [str(g) if g is not None else "all" for g in groups]
        # Outside the axes (top right) so the box never covers data points.
        ax.legend(handles, labels, loc="upper left", bbox_to_anchor=(1.02, 1.0),
                  fontsize=7, title=legend_title or group_col, borderaxespad=0.0)
    if marker_map:
        mhandles = [
            plt.Line2D([0], [0], color="#333333" if group_color is None else group_color,
                       marker=marker_map[m], linestyle="none", ms=5,
                       fillstyle="none", mfc="none")
            for m in markers
        ]
        mlabels = [
            f"{m}" if str(marker_col) == "eta_region"
            else (f"eta={m:+.2f}" if str(marker_col).startswith("eta") else f"{marker_col}={m}")
            for m in markers
        ]
        # Drawn at figure level, outside the axes (bottom right), so it
        # coexists with the species-colour legend and never covers data.
        # marker_legend_loc is kept for signature compatibility but the box
        # always sits outside the axes now.
        fig.legend(
            mhandles, mlabels, loc="lower left", bbox_to_anchor=(1.02, 0.0),
            bbox_transform=ax.transAxes, fontsize=7, title=marker_col,
            ncol=2 if len(markers) > 8 else 1, borderaxespad=0.0,
        )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
