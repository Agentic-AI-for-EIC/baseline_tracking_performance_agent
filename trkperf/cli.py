"""Command-line entry point: `python -m trkperf <metric|compare> ...`.

Discovery (which files exist on the grid) is NOT this CLI's job - per
AGENTS.md, use the rucio/xrootd MCP tools to build a file list, then pass it
here (via --file-list, a text file with one path/URL per line, and/or
repeated --file arguments) for the actual numeric processing.

Examples
--------
    python -m trkperf acceptance --file-list clean_files.txt \\
        --dataset-tag clean --min-q2-tier 1

    python -m trkperf fake-rate --file-list bkg_files.txt \\
        --dataset-tag bkg_mixed --min-q2-tier 1,10

    python -m trkperf compare --metric acceptance \\
        --clean output/acceptance_clean.json --bkg output/acceptance_bkg_mixed.json
"""

from __future__ import annotations

import argparse
import os
import sys

import pandas as pd

from . import compare as compare_module
from . import config, io as io_module, report
from .metrics import acceptance, efficiency, resolution
from .metrics import fake_rate as fake_rate_module
from .pid import confusion as pid_confusion_module

#: Metrics that take a --species argument and share the same
#: compute_fn(file_paths, species=...) shape.
_SPECIES_METRIC_FUNCTIONS = {
    "acceptance": acceptance.compute_acceptance,
    "resolution": resolution.compute_resolution,
    "efficiency": efficiency.compute_efficiency,
    "pid-confusion": pid_confusion_module.compute_pid_confusion,
}
#: Subset whose acceptance definition is region-dependent (see
#: config.TRACKING_REGIONS); they take --region and write
#: <metric>_<region>_<tag> outputs (central keeps the legacy
#: <metric>_<tag> names).
REGION_METRICS = ("acceptance", "efficiency")
FAKE_RATE_NAME = "fake-rate"

#: Which (value_col, err_col, output_suffix, [log_y], [ymin],
#: [marker_legend_loc]) to plot per metric. The optional 4th element makes
#: that plot use a log-scaled y-axis; the 5th pins the y-axis lower limit
#: (e.g. 1e-5 for fake rates so small values stay readable on the log axis);
#: the 6th places the marker-shape (eta-bin) legend box at a corner other
#: than the default upper right. Adding a metric here is optional -
#: _write_outputs falls back to no plot if a metric name is not listed.
_PLOT_SPEC: dict[str, list[tuple]] = {
    "acceptance": [("acceptance", "acceptance_err", "vs_p")],
    "resolution": [
        ("sigma", "sigma_err", "sigma_vs_p"),
        ("sigma", "sigma_err", "sigma_vs_p_logy", True),
    ],
    "efficiency": [
        ("efficiency_absolute", "efficiency_absolute_err", "absolute_vs_p"),
        (
            "efficiency_within_acceptance",
            "efficiency_within_acceptance_err",
            "within_acceptance_vs_p",
        ),
    ],
    # The fake-rate linear plot plus a log-y companion, so very small fake
    # rates (well below the top of the linear axis) are readable. On the
    # linear axis the eta-bin legend sits upper-right; on the log axis the
    # range is pinned to ymin=1e-5 and the legend sits lower-right so it does
    # not cover the high-pT falloff in the top-right.
    FAKE_RATE_NAME: [
        ("fake_rate", "fake_rate_err", "vs_p", False, None, "upper right"),
        ("fake_rate", "fake_rate_err", "vs_p_logy", True, 1e-5, "lower right"),
    ],
    # pid-confusion: no single group axis works for a two-species-axis
    # matrix — JSON/markdown output is the primary deliverable here.
}

def _cl_hint(value_col: str) -> str:
    """Which uncertainty convention the plotted error bars use (AGENTS.md):
    fraction metrics carry TEfficiency (Clopper-Pearson) 95% CL errors, resolution
    widths
    carry 1-sigma Gaussian-core errors."""
    return "1σ" if value_col == "sigma" else "95% CL (TEfficiency C-P)"


#: (metric, value column) -> the column whose statistics floor governs THAT
#: curve when plotting. Efficiency carries per-column flags so a well-
#: measured efficiency_absolute (n_truth >= 50) is not hidden by the tighter
#: within-acceptance denominator (n_in_acceptance < 50); everything else uses
#: the single row-level insufficient_stats.
_INSUFFICIENT_COL = {
    ("efficiency", "efficiency_absolute"): "insufficient_stats_absolute",
}


def _plot_specs(
    metric_name: str,
) -> list[tuple[str, str, str, bool, float | None, str]]:
    """Normalised (value_col, err_col, suffix, log_y, ymin,
    marker_legend_loc) list for a metric.

    Handles both 3/4-element and 5/6-element _PLOT_SPEC tuples (log_y
    defaults to False, ymin to None, marker_legend_loc to "upper right" for
    the shorter forms).
    """
    specs = []
    for entry in _PLOT_SPEC.get(metric_name, []):
        value_col, err_col, suffix, *rest = entry
        log_y = bool(rest[0]) if len(rest) > 0 else False
        ymin = rest[1] if len(rest) > 1 else None
        marker_loc = rest[2] if len(rest) > 2 else "upper right"
        specs.append((value_col, err_col, suffix, log_y, ymin, marker_loc))
    return specs


def _read_file_list(args: argparse.Namespace) -> list[str]:
    files = list(args.file or [])
    if args.file_list:
        with open(args.file_list) as f:
            files.extend(
                line.strip() for line in f if line.strip() and not line.startswith("#")
            )
    if not files:
        raise SystemExit("No input files given: use --file (repeatable) and/or --file-list.")
    return files


def _add_common_args(sub: argparse.ArgumentParser) -> None:
    sub.add_argument("--file", action="append", help="A file path or root:// URL (repeatable).")
    sub.add_argument("--file-list", help="Text file with one path/URL per line.")
    sub.add_argument(
        "--dataset-tag",
        required=True,
        choices=sorted(config.DATASETS),
        help="Which project dataset type this run is - used for output naming "
        "and recorded in the output's metadata for provenance.",
    )
    sub.add_argument(
        "--min-q2-tier",
        default=None,
        help="Which minQ2 tier(s) were used (e.g. '1' or '1,10') - recorded in "
        "metadata only, not enforced by this CLI.",
    )
    sub.add_argument("--out-dir", default="output")
    sub.add_argument(
        "--plots-dir",
        default="output/plot_tracking",
        help="Directory for rendered PNGs (default: output/plot_tracking, "
        "shared by all metrics so tracking figures stay out of the way of "
        "the JSON/markdown/ROOT tables).",
    )
    sub.add_argument(
        "--max-file-failures",
        type=int,
        default=0,
        help="Tolerate up to this many individual file I/O failures (skipping "
        "them with warnings) instead of aborting the run. Use >0 for flaky "
        "xrootd endpoints (e.g. the overseas +background server).",
    )
    sub.add_argument(
        "--cache-dir",
        default=None,
        help="Directory to cache successfully read per-file tables (pickled, "
        "keyed on URL + branches). A relaunched run re-starts for free over "
        "already-processed files, so a multi-hour run interrupted by a "
        "container/process exit accumulates progress across restarts instead "
        "of re-downloading from the start. Cached tables are re-stamped with "
        "file_id on load, so the file-list order need not be stable.",
    )
    sub.add_argument(
        "--chunk-files",
        type=int,
        default=0,
        help="Process the file list in consecutive groups of at most N files "
        "to bound peak memory on small machines (0 = one pass). Only the "
        "efficiency and resolution metrics honour it - chunked counts are "
        "merged before ratios/fits, so results are identical to one pass.",
    )


def _add_reco_cut_args(sub: argparse.ArgumentParser) -> None:
    """Reco-side 4/3 quality-floor flags for the metrics that consume
    reconstructed tracks (efficiency, resolution, fake-rate). Deliberately
    NOT on acceptance (a truth-only metric) so it can never be set and
    silently ignored."""
    sub.add_argument(
        "--min-reco-hits",
        type=int,
        default=config.RECO_MIN_HITS,
        help="Reco-side quality cut for fake-rate, resolution and efficiency: "
        "keep only reconstructed tracks with at least this many tracking hits "
        "of their OWN region's collection set (silicon + gaseous; TOF counts "
        "in its own region - the same rule truth acceptance applies, "
        "hence the 4 default). 0 = off. CentralCKF needs a >=3-silicon seed, "
        "so 4 removes ~1-2%% of tracks; larger values cut harder.",
    )
    sub.add_argument(
        "--min-reco-si-hits",
        type=int,
        default=config.RECO_MIN_SILICON_HITS,
        help="Reco-side silicon-hit floor (with --min-reco-hits) for "
        "fake-rate, resolution and efficiency. 0 = off.",
    )


def _add_prompt_primary_args(sub: argparse.ArgumentParser) -> None:
    """Optional prompt-primary truth vertex cut flags (relative to the event PV)."""
    sub.add_argument(
        "--prompt-primary",
        action="store_true",
        help="Restrict to prompt primary particles (generatorStatus == 1 AND "
        f"truth vertex within dr <= {config.PROMPT_PRIMARY_MAX_DR_MM} mm, "
        f"|dz| <= {config.PROMPT_PRIMARY_MAX_DZ_MM} mm of the event PV). "
        "For fake-rate, tracks with a strict-majority match to non-prompt "
        "truth particles are excluded from both numerator and denominator.",
    )
    sub.add_argument(
        "--max-vtx-dr",
        type=float,
        default=None,
        help="Explicit transverse truth-vertex cut (mm) relative to event PV "
        "(overrides --prompt-primary's default).",
    )
    sub.add_argument(
        "--max-vtx-dz",
        type=float,
        default=None,
        help="Explicit longitudinal truth-vertex cut (mm) relative to event PV "
        "(overrides --prompt-primary's default).",
    )


def _resolve_vtx_cuts(args: argparse.Namespace) -> tuple[float | None, float | None]:
    dr = getattr(args, "max_vtx_dr", None)
    dz = getattr(args, "max_vtx_dz", None)
    if getattr(args, "prompt_primary", False):
        if dr is None:
            dr = config.PROMPT_PRIMARY_MAX_DR_MM
        if dz is None:
            dz = config.PROMPT_PRIMARY_MAX_DZ_MM
    return dr, dz


def _prompt_plot_title(meta: dict, metric_name: str, extra: str = "") -> str | None:
    """Return a figure title carrying '[prompt primary]' when prompt_primary is
    active, or None on canonical runs (preserving byte-identical legacy PNGs)."""
    if not meta.get("prompt_primary"):
        return None
    tag = meta.get("dataset_tag", "")
    head = f"{metric_name} ({tag})" if tag else metric_name
    if extra:
        head = f"{head} [{extra}]"
    return f"{head}  [prompt primary]"


def _write_outputs(
    df, metric_name: str, args: argparse.Namespace, n_files: int
) -> str:
    """Write JSON + markdown + ROOT TNtuple + (if configured) plots; return
    the output path stem so callers can build further filenames from it."""
    meta = {
        "metric": metric_name,
        "dataset_tag": args.dataset_tag,
        "campaign": config.DATASETS.get(args.dataset_tag, {}).get("campaign"),
        "min_q2_tier": args.min_q2_tier,
        "n_files": n_files,
        "max_file_failures": args.max_file_failures,
        # Provenance the Definition of done requires: the exact thresholds the
        # numbers were computed with, which files were skipped, and the full
        # command line - carried on df.attrs by the metric modules.
        "command": " ".join(sys.argv),
    }
    run_params = dict(getattr(df, "attrs", {}).get("run_params", {}))
    meta.update(run_params)
    meta["skipped_files"] = list(getattr(df, "attrs", {}).get("skipped_files", []))
    region = run_params.get("region", "central")
    stem = metric_name if region == "central" else f"{metric_name}_{region}"
    base = os.path.join(args.out_dir, f"{stem}_{args.dataset_tag}")
    report.to_json(df, base + ".json", meta=meta)
    report.to_markdown_table(df, base + ".md")
    report.to_root(
        df, base + ".root", tree_name=metric_name.replace("-", "_"), meta=meta
    )

    n_flagged = int(df["insufficient_stats"].sum()) if "insufficient_stats" in df else None
    print(
        f"[{metric_name}/{args.dataset_tag}] wrote {base}.json, {base}.md and "
        f"{base}.root ({len(df)} bins, {n_flagged} flagged insufficient "
        f"statistics, from {n_files} files)"
    )

    for value_col, err_col, suffix, log_y, ymin, marker_loc in _plot_specs(metric_name):
        plot_name = os.path.basename(f"{base}_{suffix}.png")
        plot_path = os.path.join(
            getattr(args, "plots_dir", None) or "output/plot_tracking", plot_name)
        group_col = "species" if metric_name != FAKE_RATE_NAME else "__no_species_axis__"
        group_color = "black" if metric_name == FAKE_RATE_NAME else None
        report.plot_metric_vs_p(
            df, value_col, err_col, plot_path, group_col=group_col,
            marker_col="eta_bin_center", group_color=group_color, log_y=log_y,
            ymin=ymin, marker_legend_loc=marker_loc,
            title=_prompt_plot_title(meta, metric_name),
            cl_hint=_cl_hint(value_col),
            insufficient_col=_INSUFFICIENT_COL.get((metric_name, value_col)),
        )
        print(f"[{metric_name}/{args.dataset_tag}] wrote {plot_path}")

    return base


def _run_species_metric(metric_name: str, compute_fn):
    def run(args: argparse.Namespace):
        io_module.set_cache_dir(args.cache_dir)
        files = _read_file_list(args)
        kwargs = {}
        if metric_name in REGION_METRICS:
            kwargs["region"] = args.region
        if metric_name in ("efficiency", "resolution"):
            kwargs["chunk_files"] = args.chunk_files
        if metric_name in ("resolution", "fake-rate", "efficiency"):
            kwargs["min_reco_hits"] = args.min_reco_hits
            kwargs["min_reco_si_hits"] = args.min_reco_si_hits
        if metric_name in ("acceptance", "efficiency", "resolution"):
            vtx_dr, vtx_dz = _resolve_vtx_cuts(args)
            if vtx_dr is not None or vtx_dz is not None:
                kwargs["max_vtx_dr_mm"] = vtx_dr
                kwargs["max_vtx_dz_mm"] = vtx_dz
        df = compute_fn(files, species=args.species, max_failures=args.max_file_failures,
                        **kwargs)
        _write_outputs(df, metric_name, args, n_files=len(files))
        return df

    return run


def _run_fake_rate(args: argparse.Namespace):
    io_module.set_cache_dir(args.cache_dir)
    files = _read_file_list(args)
    vtx_dr, vtx_dz = _resolve_vtx_cuts(args)
    df = fake_rate_module.compute_fake_rate(
        files, max_failures=args.max_file_failures,
        min_reco_hits=args.min_reco_hits, min_reco_si_hits=args.min_reco_si_hits,
        max_vtx_dr_mm=vtx_dr, max_vtx_dz_mm=vtx_dz,
    )
    _write_outputs(df, FAKE_RATE_NAME, args, n_files=len(files))
    return df


#: (metric, value column) -> (numerator, denominator) count columns for
#: exact grouped re-aggregation (see report.aggregate_eta_species). A None
#: entry means N-weighted pooling of resolution sigmas.
_GROUP_COUNTS: dict[tuple[str, str], tuple[str, str] | None] = {
    ("acceptance", "acceptance"): ("n_in_acceptance", "n_generated"),
    ("efficiency", "efficiency_absolute"): ("n_matched", "n_truth"),
    ("efficiency", "efficiency_within_acceptance"): (
        "n_matched_in_acceptance", "n_in_acceptance"),
    ("fake-rate", "fake_rate"): ("n_fake", "n_tracks"),
    ("resolution", "sigma"): None,
}


def _run_plot(args: argparse.Namespace):
    """Re-render the metric-vs-p PNG(s) for an existing JSON result, without
    touching the grid — used to restyle a finished run's plots (e.g. after a
    plotting change). Reads the value/err column spec from _PLOT_SPEC so the
    output matches what the metric run itself would produce."""
    df, meta = report.read_json(args.json)
    metric_name = args.metric or meta.get("metric")
    if not metric_name:
        raise SystemExit("Cannot infer metric: pass --metric or use a JSON generated by a metric run.")
    base = args.json[:-5] if args.json.endswith(".json") else args.json
    pbase = os.path.join(
        getattr(args, "plots_dir", None) or "output/plot_tracking",
        os.path.basename(base))
    group_col = "species" if metric_name != FAKE_RATE_NAME else "__no_species_axis__"
    n_plotted = 0
    for value_col, err_col, suffix, log_y, ymin, marker_loc in _plot_specs(metric_name):
        if getattr(args, "eta_slices", False):
            # One figure per species group with ALL eta bins in the same
            # plot (16 curves, one per 0.5-wide bin, no eta aggregation).
            # Used for the acceptance survey (clean only - acceptance is
            # background-free), one invocation per region-rule JSON.
            slices = []
            for center in report.eta_centers_for_rule(
                    df["eta_bin_center"].dropna().unique(), meta.get("region")):
                frame = report.aggregate_species_eta_bin(
                    df, value_col, err_col,
                    count_cols=_GROUP_COUNTS.get((metric_name, value_col)),
                    eta_center=center)
                if frame.empty:
                    continue
                lo, hi = center - 0.25, center + 0.25
                frame["eta_label"] = f"[{lo:.2f},{hi:.2f}]"
                frame["eta_center"] = center
                slices.append(frame)
            if not slices:
                print(f"[plot/{metric_name}] skip eta slices (no binned rows)")
                continue
            allf = pd.concat(slices, ignore_index=True)
            order = [f"[{c - 0.25:.2f},{c + 0.25:.2f}]"
                     for c in sorted(allf["eta_center"].unique())]
            allf["eta_label"] = pd.Categorical(allf["eta_label"], categories=order,
                                               ordered=True)
            for group, sub in allf.groupby("species_group", observed=True):
                slug = str(group).split("/")[0].rstrip("+-")
                plot_path = f"{pbase}_{suffix}_eta_slices_{slug}.png"
                slice_title = (
                    f"{metric_name} {group} ({meta.get('dataset_tag', '')}, "
                    f"{meta.get('region', 'central')} rule)"
                )
                if meta.get("prompt_primary"):
                    slice_title += "  [prompt primary]"
                report.plot_metric_vs_p(
                    sub, value_col, err_col, plot_path, group_col="eta_label",
                    marker_col=None, group_color=None, log_y=log_y,
                    ymin=ymin, marker_legend_loc=marker_loc,
                    legend_title="eta bin",
                    cl_hint=_cl_hint(value_col),
                    title=slice_title,
                )
                print(f"[plot/{metric_name}] wrote {plot_path}")
                n_plotted += 1
            continue
        if getattr(args, "grouped", False):
            window = getattr(args, "eta_window", None)
            window_pair = None
            window_tag = ""
            if window:
                try:
                    lo_s, hi_s = window.split(",")
                    window_pair = (float(lo_s), float(hi_s))
                except ValueError:
                    raise SystemExit(
                        f"--eta-window expects 'LO,HI' (got {window!r}).")
                window_tag = f"_window_{window_pair[0]:+.2f}_{window_pair[1]:+.2f}"
            frame = report.aggregate_eta_species(
                df, value_col, err_col,
                count_cols=_GROUP_COUNTS.get((metric_name, value_col)),
                eta_region_filter=getattr(args, "eta_region", None),
                eta_window=window_pair)
            region_tag = f"_{args.eta_region}" if getattr(args, "eta_region", None) else ""
            region_tag = region_tag.replace(" ", "_")
            plot_path = f"{pbase}_{suffix}_grouped{region_tag}{window_tag}.png"
            group_col = "species_group"
            marker = "eta_region"
            extra_lbl = getattr(args, "eta_region", None) or ""
            if window_pair is not None:
                extra_lbl = (f"{extra_lbl}, " if extra_lbl else "") + f"eta in [{window_pair[0]:+.2f},{window_pair[1]:+.2f}]"
            ptitle = _prompt_plot_title(meta, metric_name, extra_lbl)
        else:
            frame = df
            plot_path = f"{pbase}_{suffix}.png"
            group_col = "species" if metric_name != FAKE_RATE_NAME else "__no_species_axis__"
            marker = "eta_bin_center"
            ptitle = _prompt_plot_title(meta, metric_name)
        group_color = "black" if metric_name == FAKE_RATE_NAME else None
        report.plot_metric_vs_p(
            frame, value_col, err_col, plot_path, group_col=group_col,
            marker_col=marker, group_color=group_color, log_y=log_y,
            ymin=ymin, marker_legend_loc=marker_loc,
            title=ptitle,
            cl_hint=_cl_hint(value_col),
            insufficient_col=_INSUFFICIENT_COL.get((metric_name, value_col)),
        )
        print(f"[plot/{metric_name}] wrote {plot_path}")
        n_plotted += 1
    if n_plotted == 0:
        print(f"[plot/{metric_name}] no plot configured for metric {metric_name!r} (JSON/markdown only)")
    return df


def _run_compare(args: argparse.Namespace):
    os.makedirs(args.out_dir, exist_ok=True)
    out_base = os.path.join(args.out_dir, f"{args.metric}_comparison")
    df = compare_module.compare_metric(args.clean, args.bkg, out_base + ".json", out_base + ".md")
    print(f"[compare/{args.metric}] wrote {out_base}.json and {out_base}.md ({len(df)} bins compared)")
    return df


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m trkperf", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    for name, fn in _SPECIES_METRIC_FUNCTIONS.items():
        p = sub.add_parser(name, help=f"Compute the {name} metric.")
        _add_common_args(p)
        p.add_argument(
            "--species",
            nargs="*",
            default=None,
            choices=list(config.SPECIES),
            metavar="SPECIES",
            help="Restrict to these species (default: all species in config.SPECIES).",
        )
        if name in REGION_METRICS:
            p.add_argument(
                "--region",
                default="central",
                choices=sorted(config.TRACKING_REGIONS),
                help="Detector region for the acceptance definition "
                "(default: central; writes <metric>_<region>_<tag> outputs).",
            )
        if name in ("efficiency", "resolution"):
            _add_reco_cut_args(p)
        if name in ("acceptance", "efficiency", "resolution"):
            _add_prompt_primary_args(p)
        p.set_defaults(func=_run_species_metric(name, fn))

    p = sub.add_parser(FAKE_RATE_NAME, help="Compute the fake-rate metric (no species axis).")
    _add_common_args(p)
    _add_reco_cut_args(p)
    _add_prompt_primary_args(p)
    p.set_defaults(func=_run_fake_rate)

    p = sub.add_parser("compare", help="Compare a metric's clean vs bkg_mixed JSON results.")
    p.add_argument("--metric", required=True, help="Metric name, used only for output file naming.")
    p.add_argument("--clean", required=True, help="Path to the clean-run JSON output.")
    p.add_argument("--bkg", required=True, help="Path to the bkg_mixed-run JSON output.")
    p.add_argument("--out-dir", default="output")
    p.set_defaults(func=_run_compare)

    p = sub.add_parser(
        "plot",
        help="Re-render the metric-vs-p PNG(s) for an existing JSON result "
        "(no grid access) - useful after a plotting change.",
    )
    p.add_argument("--json", required=True, help="Path to a metric-run JSON output.")
    p.add_argument(
        "--plots-dir",
        default="output/plot_tracking",
        help="Directory for rendered PNGs (JSON/markdown/ROOT stay next to "
        "the input JSON; use --plots-dir <json-dir> for the old behaviour).",
    )
    p.add_argument(
        "--metric",
        default=None,
        help="Metric name for the plot spec; default: inferred from the JSON metadata.",
    )
    p.add_argument(
        "--grouped",
        action="store_true",
        help="Group curves by merged species (e+/e-, pi+/pi-, K+/K-, proton, "
        "antiproton kept separate), recomputed from summed counts "
        "(report.aggregate_eta_species). Add --eta-region for one plot per "
        "detector region; writes <base>_<suffix>_grouped[_<region>].png.",
    )
    p.add_argument(
        "--eta-region",
        default=None,
        choices=("barrel", "forward endcap", "backward endcap"),
        help="With --grouped, keep only one detector region's bins (one plot "
        "per region). Pair with the region-correct rule: central JSONs for "
        "barrel, <region>-rule JSONs (acceptance_<region>_<tag>) for endcaps.",
    )
    p.add_argument(
        "--eta-slices",
        action="store_true",
        help="One figure per species group with all eta bins in the same "
        "plot (16 curves, one per 0.5-wide bin, no eta aggregation); writes "
        "<base>_<suffix>_eta_slices_<group>.png. For the acceptance survey "
        "(clean only); run once per region-rule JSON.",
    )
    p.add_argument(
        "--eta-window",
        default=None,
        metavar="LO,HI",
        help="With --grouped, additionally restrict to eta bins with centres "
        "in [LO,HI] (e.g. -1.0,1.0 for the |eta|<1.0 core inside the "
        "barrel); writes <base>_<suffix>_grouped[_<region>]_window_<LO>_<HI>.png.",
    )
    p.set_defaults(func=_run_plot)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
