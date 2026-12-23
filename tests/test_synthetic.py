"""Unit tests using synthetic data - no files, no network required.

These pin down the pure-logic pieces (the Gaussian fit, binomial error,
the clean-vs-background comparison join) independently of any real EDM4eic
file, so they run instantly and should never be skipped.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

from trkperf import binning, compare, config, io, matching, report


class TestGaussianFit(unittest.TestCase):
    def test_recovers_known_mu_sigma(self):
        rng = np.random.default_rng(seed=42)
        true_mu, true_sigma = 0.01, 0.05
        values = rng.normal(true_mu, true_sigma, size=20000)
        fit = binning.fit_gaussian_core(values)
        self.assertTrue(fit.converged)
        self.assertAlmostEqual(fit.mu, true_mu, delta=0.02)
        self.assertAlmostEqual(fit.sigma, true_sigma, delta=0.02)
        self.assertGreater(fit.chi2_over_ndf, 0)

    def test_reports_not_converged_on_too_few_entries(self):
        fit = binning.fit_gaussian_core(np.array([0.01, 0.02]))
        self.assertFalse(fit.converged)

    def test_rejects_sigma_beyond_physical_maximum(self):
        # Resolution is sigma on (pT_reco - pT_truth)/pT_truth; sigma = 1.0
        # is a 100% resolution, the physical maximum. A distribution whose
        # true width far exceeds that (here sigma = 3.0 -> a residual larger
        # than the momentum itself, unphysical / a diverged fit) must be
        # flagged non-converged, NOT reported as a huge number.
        rng = np.random.default_rng(seed=7)
        values = rng.normal(0.0, 3.0, size=20000)
        fit = binning.fit_gaussian_core(values)
        self.assertFalse(fit.converged)
        self.assertTrue(np.isnan(fit.sigma))

    def test_wide_sigma_is_capped_at_config_max(self):
        # A moderately-but-not-insanely wide residual (sigma ~ 0.4) is within
        # [0, RESOLUTION_MAX_SIGMA], so it fits and the returned sigma
        # respects the upper bound rather than ever exceeding 1.0.
        rng = np.random.default_rng(seed=3)
        values = rng.normal(0.0, 0.4, size=20000)
        fit = binning.fit_gaussian_core(values)
        self.assertLessEqual(fit.sigma, 1.0 + 1e-9)


class TestBinomialError(unittest.TestCase):
    def test_zero_denominator_is_nan(self):
        # No data -> no error bar, not a zero-width one.
        err = binning.binomial_error(0, 0)
        self.assertTrue(np.isnan(float(err)))

    @unittest.skipIf(binning._beta_quantile_fn() is None,
                     "exact CP identity needs PyROOT (fallback is Wilson)")
    def test_te_efficiency_clopper_pearson_by_definition(self):
        # CP identity: at lo the upper-tail P(X>=k)=alpha/2, at hi the
        # lower-tail P(X<=k)=alpha/2 (exact binomial sums, no scipy).
        import math
        for k, n in [(1, 10), (3, 7), (37, 182), (5, 10)]:
            lo, hi = binning.binomial_interval(k, n, cl=0.95)
            p_hi = sum(math.comb(n, i) * hi ** i * (1 - hi) ** (n - i)
                       for i in range(k + 1))
            p_lo = sum(math.comb(n, i) * lo ** i * (1 - lo) ** (n - i)
                       for i in range(k, n + 1))
            self.assertAlmostEqual(p_hi, 0.025, places=4)
            self.assertAlmostEqual(p_lo, 0.025, places=4)

    @unittest.skipIf(binning._beta_quantile_fn() is None,
                     "exact C-P edge values need PyROOT")
    def test_asymmetric_at_the_edges(self):
        lo, hi = binning.binomial_interval(0, 100)
        self.assertEqual(lo, 0.0)            # exact edge
        self.assertAlmostEqual(hi, 0.0362, places=4)   # 1-0.025^(1/100), not 0
        lo2, hi2 = binning.binomial_interval(100, 100)
        self.assertEqual(hi2, 1.0)
        self.assertAlmostEqual(lo2, 0.9638, places=4)
        # widths are one-sided at the edges
        self.assertEqual(float(0.0 - lo), 0.0)
        self.assertAlmostEqual(
            float(binning.binomial_error(0, 100)), 0.0362, places=4)

    def test_error_is_the_conservative_half_span(self):
        for k, n in [(0, 10), (50, 100), (99, 100), (3, 7)]:
            lo, hi = binning.binomial_interval(k, n)
            p = k / n
            self.assertAlmostEqual(float(binning.binomial_error(k, n)),
                                   max(p - lo, hi - p), places=12)

    def test_perfect_and_empty_rates_still_have_width(self):
        # The normal approximation returns exactly 0 at k=0 and k=n - the
        # most-quoted bins (efficiency ~1, fake rate ~0) must not report
        # zero-width errors.
        self.assertGreater(float(binning.binomial_error(20, 20)), 0.0)
        between = float(binning.binomial_error(0, 20))
        self.assertGreater(between, 0.0)
        self.assertLess(between, 1.0)


class TestFullBinGrid(unittest.TestCase):
    def test_grid_covers_every_species_bin_combination(self):
        from trkperf import config

        grid = binning.full_bin_grid(["pi+", "K+"])
        n_p = len(config.P_BIN_EDGES) - 1
        n_eta = len(config.ETA_BIN_EDGES) - 1
        self.assertEqual(len(grid), 2 * n_p * n_eta)
        self.assertTrue((grid["p_bin_center"] > 0).all())

    def test_grid_bins_match_assign_bins_categories(self):
        df = pd.DataFrame({"p": [0.5, 5.0], "eta": [0.1, -2.0]})
        binned = binning.assign_bins(df)
        grid = binning.full_bin_grid(None)
        self.assertEqual(
            list(grid["p_bin"].cat.categories),
            list(binned["p_bin"].cat.categories),
        )
        self.assertEqual(
            list(grid["eta_bin"].cat.categories),
            list(binned["eta_bin"].cat.categories),
        )
        self.assertNotIn("species", grid.columns)


class TestEmptyInputGrids(unittest.TestCase):
    """Metrics over zero rows still return the full schema on the full grid.

    Empty bins must be explicitly reported (NaN values, insufficient_stats),
    never a missing table or a missing column that breaks report/compare.
    """

    def test_acceptance_empty_input_returns_full_flagged_grid(self):
        from trkperf import config
        from trkperf.metrics import acceptance

        empty_truth = pd.DataFrame({
            "file_id": pd.Series(dtype="int64"), "event": pd.Series(dtype="int64"),
            "idx": pd.Series(dtype="int64"), "generator_status": pd.Series(dtype="int64"),
            "species": pd.Series(dtype="object"), "pt": pd.Series(dtype="float64"),
            "p": pd.Series(dtype="float64"), "eta": pd.Series(dtype="float64"),
        })
        empty_layers = pd.DataFrame({
            "file_id": pd.Series(dtype="int64"), "event": pd.Series(dtype="int64"),
            "idx": pd.Series(dtype="int64"),
            "n_hits_total": pd.Series(dtype="int64"),
            "n_hits_si": pd.Series(dtype="int64"),
        })
        with mock.patch("trkperf.truth.read_truth_particles", return_value=empty_truth), \
             mock.patch("trkperf.truth.read_truth_hit_counts", return_value=empty_layers):
            result = acceptance.compute_acceptance(["unreadable.root"])
        n_p = len(config.P_BIN_EDGES) - 1
        n_eta = len(config.ETA_BIN_EDGES) - 1
        self.assertEqual(len(result), len(config.SPECIES) * n_p * n_eta)
        self.assertTrue(result["insufficient_stats"].all())
        self.assertTrue((result["n_generated"] == 0).all())
        self.assertTrue(result["acceptance"].isna().all())
        self.assertIn("skipped_files", result.attrs)
        self.assertEqual(result.attrs["run_params"]["min_hits"], config.ACCEPTANCE_MIN_HITS)
        self.assertEqual(result.attrs["run_params"]["min_silicon_hits"],
                         config.ACCEPTANCE_MIN_SILICON_HITS)

    def test_resolution_empty_matches_keep_schema(self):
        from trkperf import config
        from trkperf.metrics import resolution

        empty_pairs = pd.DataFrame({
            "species": pd.Series(dtype="object"), "is_matched": pd.Series(dtype="bool"),
            "reco_pt": pd.Series(dtype="float64"), "pt": pd.Series(dtype="float64"),
            "reco_p": pd.Series(dtype="float64"), "p": pd.Series(dtype="float64"),
            "eta": pd.Series(dtype="float64"),
        })
        with mock.patch("trkperf.truth.read_truth_particles", return_value=empty_pairs), \
             mock.patch("trkperf.truth.select_primary", return_value=empty_pairs), \
             mock.patch("trkperf.reco.read_reco_tracks", return_value=empty_pairs), \
             mock.patch("trkperf.matching.read_associations", return_value=empty_pairs), \
             mock.patch("trkperf.reco.read_reco_track_hit_counts",
                        return_value=pd.DataFrame({
                            "file_id": pd.Series(dtype="int64"),
                            "event": pd.Series(dtype="int64"),
                            "idx": pd.Series(dtype="int64"),
                            "n_reco_hits": pd.Series(dtype="int64"),
                            "n_reco_si_hits": pd.Series(dtype="int64")})), \
             mock.patch("trkperf.matching.build_matched_pairs", return_value=empty_pairs):
            result = resolution.compute_resolution(["unreadable.root"])
        n_p = len(config.P_BIN_EDGES) - 1
        n_eta = len(config.ETA_BIN_EDGES) - 1
        self.assertEqual(len(result), len(config.SPECIES) * n_p * n_eta)
        for col in ("mu", "sigma", "mu_err", "sigma_err", "chi2_ndf"):
            self.assertIn(col, result.columns)
            self.assertTrue(result[col].isna().all())
        self.assertFalse(result["fit_converged"].any())
        self.assertTrue(result["insufficient_stats"].all())


class TestCompareMetric(unittest.TestCase):
    def test_ratio_and_difference_on_synthetic_acceptance(self):
        clean = pd.DataFrame(
            {
                "species": ["pi+", "pi+"],
                "p_bin_center": [1.0, 2.0],
                "eta_bin_center": [0.0, 0.0],
                "acceptance": [0.8, 0.9],
                "acceptance_err": [0.02, 0.01],
                "insufficient_stats": [False, False],
            }
        )
        bkg = clean.copy()
        bkg["acceptance"] = [0.4, 0.6]
        bkg["acceptance_err"] = [0.03, 0.02]

        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))

        merged = merged.sort_values("p_bin_center")
        np.testing.assert_allclose(
            merged["acceptance_ratio_bkg_over_clean"].to_numpy(), [0.4 / 0.8, 0.6 / 0.9]
        )
        np.testing.assert_allclose(
            merged["acceptance_diff_bkg_minus_clean"].to_numpy(), [0.4 - 0.8, 0.6 - 0.9]
        )
        self.assertFalse(merged["insufficient_stats"].any())

    def test_asymmetric_inputs_keep_err_scalars_equal_max_half_span(self):
        # audit of 3970a50c: the directional _err columns must be
        # max(low, up) for BOTH ratio and diff (a stale post-block
        # assignment once clobbered diff_err with hypot(half-span)).
        clean = pd.DataFrame({
            "species": ["pi+"], "p_bin_center": [1.0], "eta_bin_center": [0.0],
            "acceptance": [0.02], "acceptance_err": [0.02],
            "acceptance_err_low": [0.001], "acceptance_err_up": [0.03],
            "insufficient_stats": [False]})
        bkg = pd.DataFrame({
            "species": ["pi+"], "p_bin_center": [1.0], "eta_bin_center": [0.0],
            "acceptance": [0.0], "acceptance_err": [0.6],
            "acceptance_err_low": [0.0], "acceptance_err_up": [0.9],
            "insufficient_stats": [False]})
        with tempfile.TemporaryDirectory() as tmp:
            cp, bp = Path(tmp) / "c.json", Path(tmp) / "b.json"
            report.to_json(clean, str(cp))
            report.to_json(bkg, str(bp))
            merged = compare.compare_metric(str(cp), str(bp))
        row = merged.iloc[0]
        for stem in ("acceptance_ratio_bkg_over_clean",
                     "acceptance_diff_bkg_minus_clean"):
            self.assertAlmostEqual(float(row[stem + "_err"]),
                                   max(row[stem + "_err_low"],
                                       row[stem + "_err_up"]), places=12,
                                   msg=stem)
        # diff band is directional: low pairs (el_b, eu_c), up (eu_b, el_c)
        self.assertAlmostEqual(float(row["acceptance_diff_bkg_minus_clean_err_low"]),
                               float(np.hypot(0.0, 0.03)), places=12)
        self.assertAlmostEqual(float(row["acceptance_diff_bkg_minus_clean_err_up"]),
                               float(np.hypot(0.9, 0.001)), places=12)

    def test_zero_clean_value_gives_nan_ratio_not_a_crash(self):
        clean = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.0],
                "fake_rate_err": [0.0],
            }
        )
        bkg = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.1],
                "fake_rate_err": [0.02],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))

        self.assertTrue(np.isnan(merged["fake_rate_ratio_bkg_over_clean"].iloc[0]))
        self.assertAlmostEqual(merged["fake_rate_diff_bkg_minus_clean"].iloc[0], 0.1)

    def test_compare_pid_confusion_joins_on_reco_species(self):
        clean = pd.DataFrame(
            {
                "species": ["pi+", "pi+", "K+", "K+"],
                "reco_species": ["pi+", "K+", "pi+", "K+"],
                "p_bin_center": [1.0, 1.0, 1.0, 1.0],
                "eta_bin_center": [0.0, 0.0, 0.0, 0.0],
                "confusion_frac": [0.9, 0.1, 0.2, 0.8],
                "confusion_frac_err": [0.03, 0.03, 0.04, 0.04],
                "insufficient_stats": [False, False, False, False],
            }
        )
        bkg = clean.copy()
        bkg["confusion_frac"] = [0.85, 0.15, 0.25, 0.75]

        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))

        merged = merged.sort_values(["species", "reco_species"]).reset_index(drop=True)
        # The outer join may reorder rows; match expected values to the
        # actual (species, reco_species) ordering produced by the merge.
        expected_map = {
            ("K+", "K+"): 0.75 / 0.8,
            ("K+", "pi+"): 0.25 / 0.2,
            ("pi+", "K+"): 0.15 / 0.1,
            ("pi+", "pi+"): 0.85 / 0.9,
        }
        expected = [
            expected_map[(row["species"], row["reco_species"])]
            for _, row in merged.iterrows()
        ]
        np.testing.assert_allclose(
            merged["confusion_frac_ratio_bkg_over_clean"].to_numpy(),
            np.array(expected),
        )

    def test_compare_pid_confusion_joins_on_truth_species(self):
        # Regression: the join keys omitted truth_species, so a clean
        # (pi+ -> K+) row joined a bkg (pi- -> K+) row in the same bin and
        # the "comparison" compared different truth species.
        cols = {
            "p_bin_center": [1.0],
            "eta_bin_center": [0.0],
            "reco_species": ["K+"],
            "confusion_frac_err": [0.03],
            "insufficient_stats": [False],
        }
        clean = pd.DataFrame({**cols, "truth_species": ["pi+"],
                              "confusion_frac": [0.1]})
        bkg = pd.DataFrame({**cols, "truth_species": ["pi-"],
                            "confusion_frac": [0.2]})
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))
        # Different truth species must NOT join: two rows, NaN opposite.
        self.assertEqual(len(merged), 2)
        self.assertTrue(
            merged["confusion_frac_ratio_bkg_over_clean"].isna().all())

    def test_joins_on_string_bin_labels(self):
        # String interval labels are the primary join keys: float centers
        # must never be the thing holding two rows together.
        clean = pd.DataFrame(
            {
                "species": ["pi+"],
                "p_bin": ["(0.5, 1.0]"],
                "eta_bin": ["(0.0, 0.5]"],
                "p_bin_center": [0.75],
                "eta_bin_center": [0.25],
                "acceptance": [0.8],
                "acceptance_err": [0.02],
                "insufficient_stats": [False],
            }
        )
        bkg = clean.copy()
        bkg["acceptance"] = [0.4]
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(
            merged["acceptance_ratio_bkg_over_clean"].iloc[0], 0.5
        )

    def test_zero_bkg_value_has_finite_ratio_error(self):
        # R = 0 is well-defined (b = 0); its error is db/|c|, not NaN.
        clean = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.5],
                "fake_rate_err": [0.05],
            }
        )
        bkg = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.0],
                "fake_rate_err": [0.02],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))
        self.assertEqual(merged["fake_rate_ratio_bkg_over_clean"].iloc[0], 0.0)
        self.assertAlmostEqual(
            merged["fake_rate_ratio_bkg_over_clean_err"].iloc[0], 0.02 / 0.5
        )

    def test_null_errors_are_coerced_not_fatal(self):
        # JSON nulls arrive as None/object: they must become NaN, never a
        # to_numpy(dtype=float) exception.
        clean = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.5],
                "fake_rate_err": [None],
            }
        )
        bkg = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.4],
                "fake_rate_err": [0.03],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))
        self.assertAlmostEqual(
            merged["fake_rate_ratio_bkg_over_clean"].iloc[0], 0.8
        )

    def test_bkg_only_pair_still_appears(self):
        # A value/err pair present on only one side must show up with NaNs
        # opposite, never silently vanish from the comparison.
        clean = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.5],
                "fake_rate_err": [0.05],
            }
        )
        bkg = pd.DataFrame(
            {
                "p_bin_center": [1.0],
                "eta_bin_center": [0.0],
                "fake_rate": [0.4],
                "fake_rate_err": [0.03],
                "purity": [0.9],
                "purity_err": [0.01],
            }
        )
        with tempfile.TemporaryDirectory() as tmp:
            clean_path = Path(tmp) / "clean.json"
            bkg_path = Path(tmp) / "bkg.json"
            report.to_json(clean, str(clean_path))
            report.to_json(bkg, str(bkg_path))
            merged = compare.compare_metric(str(clean_path), str(bkg_path))
        self.assertIn("purity_diff_bkg_minus_clean", merged.columns)
        self.assertTrue(merged["purity_clean"].isna().all())
        self.assertTrue(merged["purity_diff_bkg_minus_clean"].isna().all())
        self.assertAlmostEqual(merged["purity_bkg"].iloc[0], 0.9)


class TestReadFlatMultiFailures(unittest.TestCase):
    """`io.read_flat_multi(max_failures=...)` skips flaky files instead of
    aborting the whole run - this is what makes the +background grid runs
    robust against the overseas xrootd endpoint dropping connections."""

    def test_zero_failures_is_strict(self):
        # By default any file I/O failure is fatal.
        with mock.patch.object(io, "open_tree", side_effect=OSError("boom")):
            with self.assertRaises(RuntimeError):
                io.read_flat_multi(
                    ["root://fake/file.root"], {"x": "T/x"}, max_failures=0
                )

    def test_tolerated_failure_is_skipped_not_fatal(self):
        # A failure within max_failures is skipped; good files still come back.
        good = pd.DataFrame({"file_id": [0], "event": [0], "idx": [0], "x": [1.0]})

        def fake_open(path, tree_name="events"):
            if path == "BAD":
                raise OSError("transient network error")
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        with mock.patch.object(io, "open_tree", side_effect=fake_open), \
             mock.patch.object(io, "read_flat", side_effect=fake_read):
            result = io.read_flat_multi(
                ["BAD", "GOOD"], {"x": "T/x"}, max_failures=1
            )

        self.assertEqual(len(result), 1)  # only the good file's row

    def test_exceeding_max_failures_raises(self):
        good = pd.DataFrame({"file_id": [0], "event": [0], "idx": [0], "x": [1.0]})

        def fake_open(path, tree_name="events"):
            raise OSError("transient network error")

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        with mock.patch.object(io, "open_tree", side_effect=fake_open), \
             mock.patch.object(io, "read_flat", side_effect=fake_read):
            with self.assertRaises(RuntimeError):
                io.read_flat_multi(
                    ["A", "B", "C"], {"x": "T/x"}, max_failures=1
                )

    def test_shared_budget_covers_all_reads_of_a_run(self):
        # Two reads sharing one budget: the first failure is tolerated, the
        # second one (shared total 2 > 1) aborts - budgets must not reset.
        good = pd.DataFrame({"file_id": [0], "event": [0], "idx": [0], "x": [1.0]})

        def fake_open(path, tree_name="events"):
            if path.startswith("BAD"):
                raise OSError("transient network error")
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        shared: dict = {}
        with mock.patch.object(io, "open_tree", side_effect=fake_open), \
             mock.patch.object(io, "read_flat", side_effect=fake_read):
            first = io.read_flat_multi(
                ["BAD", "GOOD"], {"x": "T/x"}, max_failures=1, shared_failures=shared
            )
            self.assertEqual(len(first), 1)
            self.assertEqual(shared["skipped"], ["BAD"])
            with self.assertRaises(RuntimeError):
                io.read_flat_multi(
                    ["BAD-again", "GOOD"], {"x": "T/x"}, max_failures=1,
                    shared_failures=shared,
                )

    def test_shared_skip_set_keeps_tables_aligned(self):
        # A path that failed once is skipped immediately by later reads of the
        # same run: every joined table covers the same file subset.
        good = pd.DataFrame({"file_id": [0], "event": [0], "idx": [0], "x": [1.0]})
        calls = []

        def fake_open(path, tree_name="events"):
            calls.append(path)
            if path == "BAD":
                raise OSError("transient network error")
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        shared: dict = {}
        with mock.patch.object(io, "open_tree", side_effect=fake_open), \
             mock.patch.object(io, "read_flat", side_effect=fake_read):
            io.read_flat_multi(
                ["BAD", "GOOD"], {"x": "T/x"}, max_failures=5, shared_failures=shared
            )
            n_calls_after_first = len(calls)
            second = io.read_flat_multi(
                ["BAD", "GOOD"], {"x": "T/x"}, max_failures=5, shared_failures=shared
            )
        # The second read never retried BAD (only GOOD was opened again).
        self.assertEqual(calls.count("BAD"), n_calls_after_first - 1)
        self.assertEqual(len(second), 1)


class TestPerFileFilter(unittest.TestCase):
    """`read_flat_multi(per_file_filter=...)` shrinks the accumulated table
    per file, but the cache stash must always hold the RAW (unfiltered)
    data - otherwise a filtered run would permanently poison the shared
    content-addressed cache for any consumer that needs the full table."""

    def test_filter_is_applied_to_returned_rows(self):
        import trkperf.io as io

        good = pd.DataFrame(
            {"file_id": [0, 0], "event": [0, 0], "idx": [0, 1], "x": [1.0, 2.0]}
        )

        def fake_open(path, tree_name="events"):
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        with mock.patch.object(io, "open_tree", side_effect=fake_open), \
             mock.patch.object(io, "read_flat", side_effect=fake_read):
            result = io.read_flat_multi(
                ["A"], {"x": "T/x"}, per_file_filter=lambda df: df[df["x"] > 1.0]
            )

        self.assertEqual(len(result), 1)
        self.assertEqual(result["x"].iloc[0], 2.0)

    def test_cache_stashes_raw_not_filtered(self):
        import trkperf.io as io

        good = pd.DataFrame(
            {"file_id": [0, 0], "event": [0, 0], "idx": [0, 1], "x": [1.0, 2.0]}
        )
        calls = {"count": 0}

        def fake_open(path, tree_name="events"):
            calls["count"] += 1
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(io, "open_tree", side_effect=fake_open), \
                 mock.patch.object(io, "read_flat", side_effect=fake_read):
                filtered = io.read_flat_multi(
                    ["A"], {"x": "T/x"}, cache_dir=tmp,
                    per_file_filter=lambda df: df[df["x"] > 1.0],
                )
            self.assertEqual(len(filtered), 1)
            # Second read with NO filter must still see the RAW 2-row table:
            # the stash was written unfiltered.
            with mock.patch.object(io, "open_tree", side_effect=fake_open), \
                 mock.patch.object(io, "read_flat", side_effect=fake_read):
                raw = io.read_flat_multi(["A"], {"x": "T/x"}, cache_dir=tmp)
            self.assertEqual(len(raw), 2, "cache must hold the raw table")

    def test_read_truth_partcles_primary_only(self):
        from trkperf import truth

        table = pd.DataFrame(
            {
                "file_id": [0, 0, 0],
                "event": [0, 0, 0],
                "idx": [0, 1, 2],
                "pdg": [211, 22, 211],
                "generator_status": [1, 3, 1],
                "px": [1.0, 2.0, 3.0],
                "py": [0.0, 1.0, 0.0],
                "pz": [0.0, 0.0, 0.0],
                "mass": [0.139, 0.0, 0.139],
            }
        )
        with mock.patch.object(truth.io, "read_flat_multi", return_value=table) as mocked:
            truth.read_truth_particles(["A"], primary_only=True)
        # primary_only must be realised by passing a per-file filter to io,
        # so the memory win happens inside read_flat_multi's accumulation.
        filt = mocked.call_args.kwargs["per_file_filter"]
        kept = filt(table.copy())
        self.assertEqual(len(kept), 2)  # the two generator_status == 1 rows
        self.assertEqual(sorted(kept["idx"]), [0, 2])
        # The default (primary_only=False) must pass no filter at all.
        with mock.patch.object(truth.io, "read_flat_multi", return_value=table) as mocked2:
            truth.read_truth_particles(["A"])
        self.assertIsNone(mocked2.call_args.kwargs.get("per_file_filter"))


class TestLayerCountKeepFilter(unittest.TestCase):
    """`read_truth_hit_counts(keep_particles=...)` must drop
    background-particle hit rows DURING accumulation (that is the OOM fix)
    while returning exactly the counts the merge-on-truth would have kept."""

    _HITS = {
        ("A", "C1"): [(0, 0), (0, 1), (0, 7)],   # (event, particle_idx); 7 = background
        ("A", "C2"): [(0, 0), (0, 7)],
        ("B", "C1"): [(0, 3)],
        ("B", "C2"): [],
    }

    def _read(self, keep):
        from trkperf import truth

        def fake_open(path, tree_name="events"):
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            branch = columns["particle_idx"]
            coll = branch.split("_")[1]
            rows = self._HITS[(("A", "B")[file_id], coll)]
            return pd.DataFrame({
                "file_id": pd.Series([file_id] * len(rows), dtype="int64"),
                "event": pd.Series([e for e, _ in rows], dtype="int64"),
                "idx": pd.Series(range(len(rows)), dtype="int64"),  # hit bookkeeping
                "particle_idx": pd.Series([p for _, p in rows], dtype="int64"),
            })

        with mock.patch.object(io, "open_tree", side_effect=fake_open), \
             mock.patch.object(io, "read_flat", side_effect=fake_read), \
             mock.patch.object(truth, "_collection_present", return_value=True):
            return truth.read_truth_hit_counts(
                ["A", "B"], collections=("C1", "C2"), silicon=("C1",),
                keep_particles=keep)

    def test_keep_matches_merge_then_zero_fill(self):
        # _HITS: particle 0 hits C1 and C2 (total 2, si 1); particle 1 only
        # C1; particle 7 (background) C1+C2; particle 3 (file B) only C1.
        full = self._read(None)
        # Unfiltered table carries the background particle's row...
        self.assertIn(7, set(full["idx"]))
        keep = pd.DataFrame({"file_id": [0, 0, 1], "event": [0, 0, 0],
                             "idx": [0, 1, 3]})
        got = self._read(keep)
        # ...and it (plus any other non-kept particle) must be gone.
        self.assertNotIn(7, set(got["idx"]))
        expect = pd.DataFrame({"file_id": [0, 0, 1], "event": [0, 0, 0],
                               "idx": [0, 1, 3],
                               "n_hits_total": [2, 1, 1], "n_hits_si": [1, 1, 1]})
        cols = ["file_id", "event", "idx", "n_hits_total", "n_hits_si"]
        pd.testing.assert_frame_equal(
            got[cols].sort_values(cols, ignore_index=True).reset_index(drop=True),
            expect)
        # Bit-identity claim: merging full counts onto the same keys gives the
        # identical table.
        merged = (keep.merge(full, on=["file_id", "event", "idx"], how="inner")
                  [cols].sort_values(cols, ignore_index=True).reset_index(drop=True))
        pd.testing.assert_frame_equal(
            got[cols].sort_values(cols, ignore_index=True).reset_index(drop=True),
            merged)

    def test_keep_empty_returns_empty_contract(self):
        keep = pd.DataFrame({"file_id": [], "event": [], "idx": []})
        got = self._read(keep)
        self.assertEqual(len(got), 0)
        self.assertEqual(list(got.columns),
                         ["file_id", "event", "idx", "n_hits_total", "n_hits_si"])


class TestReadCache(unittest.TestCase):
    """The per-file read cache makes a relaunched network run free over
    already-processed files: first read stashes a pickle, a second read of the
    same file (even with a different list position) loads the stash and never
    touches the network."""

    def test_cached_file_is_not_reopened_and_file_id_is_re_stamped(self):
        import trkperf.io as io

        good = pd.DataFrame({"file_id": [0], "event": [0], "idx": [0], "x": [1.0]})
        calls = {"count": 0}

        def fake_open(path, tree_name="events"):
            calls["count"] += 1
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(io, "open_tree", side_effect=fake_open), \
                 mock.patch.object(io, "read_flat", side_effect=fake_read):
                first = io.read_flat_multi(  # noqa: F841 - warms the cache; assertions use `second`
                    ["A"], {"x": "T/x"}, cache_dir=tmp, max_failures=0
                )
                second = io.read_flat_multi(
                    ["A"], {"x": "T/x"}, cache_dir=tmp, max_failures=0
                )

        self.assertEqual(calls["count"], 1, "second read re-opened the network file")
        self.assertEqual(len(second), 1)
        # file_id is re-stamped to the position in THIS run's list.
        self.assertEqual(int(second["file_id"].iloc[0]), 0)

    def test_cache_is_keyed_on_columns(self):
        import trkperf.io as io

        good = pd.DataFrame({"file_id": [0], "event": [0], "idx": [0], "x": [1.0]})
        calls = {"count": 0}

        def fake_open(path, tree_name="events"):
            calls["count"] += 1
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(io, "open_tree", side_effect=fake_open), \
                 mock.patch.object(io, "read_flat", side_effect=fake_read):
                io.read_flat_multi(["A"], {"x": "T/x"}, cache_dir=tmp)
                # Same file, different branch set -> must not reuse the stash.
                io.read_flat_multi(["A"], {"y": "T/y"}, cache_dir=tmp)

        self.assertEqual(calls["count"], 2, "different branch sets must not share a cache entry")

    def test_process_wide_cache_dir_via_set_cache_dir(self):
        import trkperf.io as io

        good = pd.DataFrame({"file_id": [9], "event": [0], "idx": [0], "x": [1.0]})
        calls = {"count": 0}

        def fake_open(path, tree_name="events"):
            calls["count"] += 1
            return mock.Mock()

        def fake_read(tree, columns, file_id=0):
            return good.copy()

        with tempfile.TemporaryDirectory() as tmp:
            io.set_cache_dir(tmp)
            try:
                with mock.patch.object(io, "open_tree", side_effect=fake_open), \
                     mock.patch.object(io, "read_flat", side_effect=fake_read):
                    io.read_flat_multi(["A"], {"x": "T/x"})
                    io.read_flat_multi(["A"], {"x": "T/x"})
            finally:
                io.set_cache_dir(None)

        self.assertEqual(calls["count"], 1, "set_cache_dir default was not honoured")


class TestChunkedMetrics(unittest.TestCase):
    """chunk_files must not change numbers: the merge regroups additive
    counts (efficiency) or concatenates residuals before fitting
    (resolution), so chunked and single-pass runs are bit-identical."""

    FILES = ["A", "B", "C"]

    def _patch_reads(self):
        def _truth(file_paths, **kw):
            rows = []
            for fid, p in enumerate(file_paths):
                v = {"A": 0.0, "B": 0.3, "C": 0.0}[p]
                for j, (sp, pt, eta) in enumerate(
                    [("e-", 1.0, 0.0), ("pi+", 2.0, 1.5), ("e-", 0.5, -1.5)]
                ):
                    rows.append({"file_id": fid, "event": 0, "idx": j,
                                 "generator_status": 1, "species": sp,
                                 "pt": pt + v, "p": pt + v, "eta": eta})
            return pd.DataFrame(rows)

        def _layers(file_paths, **kw):
            rows = []
            for fid, _p in enumerate(file_paths):
                for j, n in enumerate([4, 0, 4]):
                    if n:
                        rows.append({"file_id": fid, "event": 0, "idx": j,
                                     "n_hits_total": n,
                                     "n_hits_si": n})
            return pd.DataFrame(rows, columns=["file_id", "event", "idx",
                                               "n_hits_total", "n_hits_si"])

        def _reco(file_paths, **kw):
            rows = []
            for fid, p in enumerate(file_paths):
                pts = [1.05, 2.1] if p != "C" else [float("inf"), 2.1]
                for j in range(2):
                    rows.append({"file_id": fid, "event": 0, "idx": j,
                                 "pt": pts[j], "eta": [0.05, 1.55][j],
                                 "phi": [0.1, 0.2][j], "p": [1.1, 2.2][j],
                                 "charge": [-1, 1][j], "pdg": [11, 211][j],
                                 "chi2": [1.0, 2.0][j], "ndf": [5, 5][j]})
            return pd.DataFrame(rows)

        def _assoc(file_paths, **kw):
            rows = []
            for fid, _p in enumerate(file_paths):
                for j in range(2):
                    rows.append({"file_id": fid, "event": 0, "idx": j,
                                 "weight": 0.9, "rec_idx": j, "sim_idx": j})
            return pd.DataFrame(rows)

        def _hit_counts(file_paths, **kw):
            # every track comfortably passes the default 4/3 reco cut, so the
            # chunked-vs-single-pass equivalence is not confounded by gating.
            rows = []
            for fid, _p in enumerate(file_paths):
                for j in range(2):
                    rows.append({"file_id": fid, "event": 0, "idx": j,
                                 "n_reco_hits": 6, "n_reco_si_hits": 4})
            return pd.DataFrame(rows)

        return (mock.patch("trkperf.truth.read_truth_particles", side_effect=_truth),
                mock.patch("trkperf.truth.read_truth_hit_counts", side_effect=_layers),
                mock.patch("trkperf.reco.read_reco_tracks", side_effect=_reco),
                mock.patch("trkperf.matching.read_associations", side_effect=_assoc),
                mock.patch("trkperf.reco.read_reco_track_hit_counts",
                           side_effect=_hit_counts))

    def test_efficiency_chunked_equals_single_pass(self):
        from trkperf.metrics import efficiency

        patches = self._patch_reads()
        with patches[0], patches[1], patches[2], patches[3], patches[4]:
            single = efficiency.compute_efficiency(self.FILES)
            chunked = efficiency.compute_efficiency(self.FILES, chunk_files=1)
            big = efficiency.compute_efficiency(self.FILES, chunk_files=99)
        pd.testing.assert_frame_equal(single, chunked)
        pd.testing.assert_frame_equal(single, big)
        # Sanity on the fixture itself: file B's e- sits in acceptance with a
        # match, the unmatched truth row counts in the denominator only.
        got = single[(single["species"] == "e-") & (single["n_truth"] > 0)]
        self.assertTrue((got["n_matched"] <= got["n_truth"]).all())

    def test_resolution_chunked_sees_identical_values(self):
        from trkperf.metrics import resolution

        patches = self._patch_reads()
        calls: list = []

        def fake_fit(values, *a, **k):
            calls.append(np.sort(np.asarray(values, dtype=float)))
            return binning.GaussianFitResult(len(values), 0.01, 0.02, 0.001,
                                             0.002, 1.0, 1, True)

        with patches[0], patches[1], patches[2], patches[3], patches[4], \
                mock.patch.object(binning, "fit_gaussian_core", side_effect=fake_fit):
            r_single = resolution.compute_resolution(self.FILES)
            single_calls = list(calls)
            calls.clear()
            r_chunked = resolution.compute_resolution(self.FILES, chunk_files=1)
            chunked_calls = list(calls)
        pd.testing.assert_frame_equal(r_single, r_chunked)
        # The fitter must see the same per-bin value multisets: same number
        # of fitted bins, same sorted values bin by bin.
        self.assertEqual(len(single_calls), len(chunked_calls))
        key = lambda v: (len(v), float(v[0]) if len(v) else 0.0)
        for a, b in zip(sorted(single_calls, key=key), sorted(chunked_calls, key=key)):
            np.testing.assert_array_equal(a, b)
        # n_matched counts every binned row (the inf-delta row from file C
        # included): chunking must not silently drop it.
        self.assertEqual(int(r_single["n_matched"].sum()),
                         int(r_chunked["n_matched"].sum()))
        self.assertGreater(int(r_single["n_matched"].sum()), 0)


class TestTrackingRegions(unittest.TestCase):
    """Endcap acceptance regions use their own collections/threshold (PLAN.md 4.1)."""

    def test_region_registry_is_sane(self):
        from trkperf import config

        for region, spec in config.TRACKING_REGIONS.items():
            self.assertTrue(len(spec["collections"]) >= 2, region)
            self.assertGreaterEqual(spec["min_hits"], 1, region)
            self.assertLessEqual(spec["min_silicon_hits"], spec["min_hits"], region)
        self.assertEqual(config.TRACKING_REGIONS["central"]["min_hits"],
                         config.ACCEPTANCE_MIN_HITS)

    def test_unknown_region_raises(self):
        from trkperf.metrics import acceptance, efficiency

        with self.assertRaises(ValueError):
            acceptance.compute_acceptance([], region="nosecone")
        with self.assertRaises(ValueError):
            efficiency.compute_efficiency([], region="nosecone")

    def test_backward_acceptance_counts_endcap_hits(self):
        # Two backward electrons: one with BackwardMPGD+TrackerEndcap hits
        # (in), one with nothing (out). Central rule would reject both.
        from trkperf import config
        from trkperf.metrics import acceptance

        truth = pd.DataFrame({
            "file_id": [0, 0], "event": [0, 0], "idx": [0, 1],
            "generator_status": [1, 1], "species": ["e-", "e-"],
            "pt": [1.0, 1.0], "p": [3.0, 3.0], "eta": [-2.75, -2.75],
        })
        layers = pd.DataFrame({
            "file_id": [0], "event": [0], "idx": [0],
            "n_hits_total": [4], "n_hits_si": [3],
        })
        with mock.patch("trkperf.truth.read_truth_particles", return_value=truth), \
             mock.patch("trkperf.truth.read_truth_hit_counts",
                        return_value=layers) as rl:
            result = acceptance.compute_acceptance(["f.root"], region="backward")
        _, kwargs = rl.call_args
        self.assertEqual(list(kwargs["collections"]),
                         list(config.TRACKING_REGIONS["backward"]["collections"]))
        got = result[(result["species"] == "e-") & (result["n_generated"] > 0)]
        self.assertEqual(int(got["n_generated"].iloc[0]), 2)
        self.assertEqual(int(got["n_in_acceptance"].iloc[0]), 1)
        self.assertEqual(result.attrs["run_params"]["region"], "backward")


class TestEtaRegions(unittest.TestCase):
    def _ratio_df(self):
        # Two eta bins in barrel (-0.75, +0.75), one backward:
        # regional acceptance must equal summed counts, never mean of ratios.
        return pd.DataFrame([
            {"species": "e-", "p_bin_center": 1.0, "eta_bin_center": -0.75,
             "acceptance": 0.5, "acceptance_err": 0.1, "n_generated": 100,
             "n_in_acceptance": 50, "insufficient_stats": False},
            {"species": "e-", "p_bin_center": 1.0, "eta_bin_center": 0.75,
             "acceptance": 1.0, "acceptance_err": 0.0, "n_generated": 300,
             "n_in_acceptance": 300, "insufficient_stats": False},
            {"species": "e-", "p_bin_center": 1.0, "eta_bin_center": -2.75,
             "acceptance": 0.0, "acceptance_err": 0.0, "n_generated": 1000,
             "n_in_acceptance": 0, "insufficient_stats": False},
        ])

    def test_region_assignment(self):
        from trkperf import report

        # Split at |eta| = config.BARREL_ETA_MAX = 1.5 (a bin EDGE): the
        # +-1.25 bins still belong to the barrel (barrel collections fire
        # there), the first endcap bins are +-1.75.
        self.assertEqual(report.eta_region(-3.75), "backward endcap")
        self.assertEqual(report.eta_region(-1.75), "backward endcap")
        self.assertEqual(report.eta_region(-1.25), "barrel")
        self.assertEqual(report.eta_region(-0.75), "barrel")
        self.assertEqual(report.eta_region(0.75), "barrel")
        self.assertEqual(report.eta_region(1.25), "barrel")
        self.assertEqual(report.eta_region(1.75), "forward endcap")
        self.assertEqual(report.eta_region(3.75), "forward endcap")
        self.assertEqual(report.eta_region(float("nan")), "unknown")

    def test_barrel_split_sits_on_a_bin_edge(self):
        # A split inside a bin would assign one 0.5-wide bin to two regions.
        from trkperf import config

        edges = set(np.round(config.ETA_BIN_EDGES, 9))
        self.assertIn(round(config.BARREL_ETA_MAX, 9), edges)
        self.assertIn(round(-config.BARREL_ETA_MAX, 9), edges)
        # every bin centre maps to exactly one region, symmetric in eta
        centres = 0.5 * (config.ETA_BIN_EDGES[:-1] + config.ETA_BIN_EDGES[1:])
        for c in centres:
            self.assertNotEqual(report.eta_region(float(c)), "unknown")
        self.assertEqual(
            sum(report.eta_region(float(c)) == "barrel" for c in centres), 6)

    def test_species_groups(self):
        from trkperf import report

        groups = report.SPECIES_GROUPS
        self.assertEqual(groups["e-"], groups["e+"])
        self.assertEqual(groups["pi+"], groups["pi-"])
        self.assertEqual(groups["K+"], groups["K-"])
        # Proton and antiproton stay separate (beam-charge asymmetry).
        self.assertNotEqual(groups["proton"], groups["antiproton"])
        # charge-conjugate merge is exact: (30 + 70) / (100 + 100) = 0.5
        df = pd.DataFrame([
            {"species": "e-", "p_bin_center": 1.0, "eta_bin_center": 0.25,
             "acceptance": 0.3, "acceptance_err": 0.05, "n_generated": 100,
             "n_in_acceptance": 30, "insufficient_stats": False},
            {"species": "e+", "p_bin_center": 1.0, "eta_bin_center": 0.25,
             "acceptance": 0.7, "acceptance_err": 0.05, "n_generated": 100,
             "n_in_acceptance": 70, "insufficient_stats": False},
        ])
        agg = report.aggregate_eta_species(
            df, "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"))
        self.assertEqual(len(agg), 1)
        self.assertEqual(agg.iloc[0]["species_group"], groups["e-"])
        self.assertEqual(agg.iloc[0]["eta_region"], "barrel")
        self.assertAlmostEqual(agg.iloc[0]["acceptance"], 0.5)

    def test_eta_slice_keeps_eta_granularity(self):
        df = pd.DataFrame([
            {"species": "e-", "p_bin_center": 1.0, "eta_bin_center": 0.25,
             "acceptance": 0.3, "acceptance_err": 0.05, "n_generated": 100,
             "n_in_acceptance": 30, "insufficient_stats": False},
            {"species": "e+", "p_bin_center": 1.0, "eta_bin_center": 0.25,
             "acceptance": 0.7, "acceptance_err": 0.05, "n_generated": 100,
             "n_in_acceptance": 70, "insufficient_stats": False},
            {"species": "e-", "p_bin_center": 1.0, "eta_bin_center": -2.75,
             "acceptance": 1.0, "acceptance_err": 0.01, "n_generated": 1000,
             "n_in_acceptance": 1000, "insufficient_stats": False},
        ])
        one = report.aggregate_species_eta_bin(
            df, "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"), eta_center=0.25)
        self.assertEqual(len(one), 1)
        self.assertAlmostEqual(one.iloc[0]["acceptance"], 0.5)
        self.assertEqual(one.iloc[0]["n"], 200.0)
        other = report.aggregate_species_eta_bin(
            df, "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"), eta_center=-2.75)
        self.assertEqual(len(other), 1)
        self.assertAlmostEqual(other.iloc[0]["acceptance"], 1.0)
        empty = report.aggregate_species_eta_bin(
            df, "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"), eta_center=3.75)
        self.assertTrue(empty.empty)
        self.assertIn("species_group", empty.columns)

    def test_markerless_plot_still_gets_a_colour_legend(self):
        # Regression: with marker_col=None, plot_metric_vs_p used to leave
        # color_map unset, so multi-curve figures shipped with NO legend.
        import matplotlib
        from unittest import mock

        matplotlib.use("Agg")
        frame = pd.DataFrame([
            {"eta_label": "[0.00,0.50]", "p_bin_center": 1.0,
             "acceptance": 0.5, "acceptance_err": 0.05,
             "insufficient_stats": False},
            {"eta_label": "[0.50,1.00]", "p_bin_center": 1.0,
             "acceptance": 0.7, "acceptance_err": 0.05,
             "insufficient_stats": False},
        ])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "legend.png")
            with mock.patch.object(matplotlib.pyplot, "close"):
                report.plot_metric_vs_p(
                    frame, "acceptance", "acceptance_err", path,
                    group_col="eta_label", marker_col=None, legend_title="eta bin")
            self.assertTrue(os.path.exists(path))
            import matplotlib.pyplot as plt

            fig = plt.gcf()
            legends = [c for c in fig.axes[0].get_children()
                       if isinstance(c, matplotlib.legend.Legend)]
            self.assertTrue(legends, "no legend drawn")
            texts = [t.get_text() for t in legends[0].get_texts()]
            self.assertEqual(texts, ["[0.00,0.50]", "[0.50,1.00]"])
            self.assertEqual(legends[0].get_title().get_text(), "eta bin")
            plt.close("all")

    def test_ratio_recovered_exactly(self):
        agg = report.aggregate_eta_species(
            self._ratio_df(), "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"))
        # barrel: (50 + 300) / (100 + 300) = 0.875, NOT mean(0.5, 1.0) = 0.75
        barrel = agg[(agg["species_group"] == "e+/e-") & (agg["eta_region"] == "barrel")].iloc[0]
        self.assertAlmostEqual(barrel["acceptance"], 0.875)
        self.assertEqual(barrel["n"], 400.0)
        self.assertFalse(barrel["insufficient_stats"])
        # backward: 0 / 1000
        back = agg[(agg["species_group"] == "e+/e-") & (agg["eta_region"] == "backward endcap")].iloc[0]
        self.assertEqual(back["acceptance"], 0.0)
        self.assertEqual(set(agg["eta_region"]), {"barrel", "backward endcap"})

    def test_floor_reapplied(self):
        df = self._ratio_df()
        df.loc[df["eta_bin_center"] == 0.75, "n_generated"] = 10
        df.loc[df["eta_bin_center"] == 0.75, "n_in_acceptance"] = 10
        agg = report.aggregate_eta_species(
            df, "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"))
        barrel = agg[agg["eta_region"] == "barrel"].iloc[0]
        # (50 + 10) / (100 + 10) exact, n=110 passes the floor
        self.assertAlmostEqual(barrel["acceptance"], 60.0 / 110.0)
        df.loc[df["eta_bin_center"] == -0.75, "n_generated"] = 5
        agg2 = report.aggregate_eta_species(
            df, "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"))
        barrel2 = agg2[agg2["eta_region"] == "barrel"].iloc[0]
        self.assertTrue(barrel2["insufficient_stats"])  # n = 15 < 50

    def test_sigma_n_weighted(self):
        df = pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "sigma": 0.10, "sigma_err": 0.01, "n_matched": 200,
             "fit_converged": True, "insufficient_stats": False},
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": 0.25,
             "sigma": 0.20, "sigma_err": 0.02, "n_matched": 200,
             "fit_converged": True, "insufficient_stats": False},
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": 0.75,
             "sigma": 9.99, "sigma_err": 0.001, "n_matched": 200,
             "fit_converged": False, "insufficient_stats": False},
        ])
        agg = report.aggregate_eta_species(df, "sigma", "sigma_err", count_cols=None)
        row = agg.iloc[0]
        # N-weighted mean (equal N -> plain mean of the two converged widths);
        # the non-converged row is excluded even though its tiny sigma_err
        # would dominate an inverse-variance weighting - the whole point of
        # switching: sigma_err is derived FROM sigma/N, so 1/err^2 weights
        # re-introduce a sample-size bias.
        self.assertAlmostEqual(row["sigma"], 0.15, places=6)
        # error propagates the MEMBERS' sigma_err (bootstrap-carrying):
        # sqrt((200*0.01)^2 + (200*0.02)^2) / 400
        self.assertAlmostEqual(row["sigma_err"],
                               np.sqrt((200 * 0.01) ** 2 + (200 * 0.02) ** 2) / 400,
                               places=9)
        # n = entries actually IN the pooled mean (non-converged row excluded),
        # so the statistics floor reflects what the value is made of.
        self.assertEqual(row["n"], 400.0)

    def test_eta_centers_follow_their_rule(self):
        centers = [-3.75, -1.75, -1.25, -0.75, 0.75, 1.25, 1.75, 3.75]
        self.assertEqual(
            report.eta_centers_for_rule(centers, "backward"),
            [-3.75, -1.75])
        self.assertEqual(
            report.eta_centers_for_rule(centers, "central"),
            [-1.25, -0.75, 0.75, 1.25])
        self.assertEqual(
            report.eta_centers_for_rule(centers, "forward"),
            [1.75, 3.75])
        # Unknown rule (older JSONs): keep everything, old behaviour.
        self.assertEqual(
            report.eta_centers_for_rule(centers, None), sorted(centers))
        self.assertEqual(
            report.eta_centers_for_rule(centers, "nosecone"), sorted(centers))

    def test_eta_region_filter_keeps_one_region(self):
        agg = report.aggregate_eta_species(
            self._ratio_df(), "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"),
            eta_region_filter="barrel")
        self.assertTrue((agg["eta_region"] == "barrel").all())
        self.assertEqual(len(agg), 1)
        self.assertAlmostEqual(agg.iloc[0]["acceptance"], 0.875)

    def test_eta_window_restricts_to_bin_centers_in_range(self):
        agg = report.aggregate_eta_species(
            self._ratio_df(), "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"),
            eta_region_filter="barrel", eta_window=(-1.0, 1.0))
        self.assertEqual(len(agg), 1)
        # (-0.75 and +0.75 kept, -2.75 outside the barrel anyway):
        # (50 + 300) / (100 + 300) = 0.875
        self.assertAlmostEqual(agg.iloc[0]["acceptance"], 0.875)
        narrow = report.aggregate_eta_species(
            self._ratio_df(), "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"),
            eta_window=(0.0, 1.0))
        self.assertEqual(len(narrow), 1)
        # only the +0.75 bin: 300/300 = 1.0
        self.assertAlmostEqual(narrow.iloc[0]["acceptance"], 1.0)
        empty = report.aggregate_eta_species(
            self._ratio_df(), "acceptance", "acceptance_err",
            count_cols=("n_in_acceptance", "n_generated"),
            eta_window=(3.0, 4.0))
        self.assertTrue(empty.empty)


class TestCollectionProbe(unittest.TestCase):
    """_collection_present must never mistake a transient open failure for a
    genuinely absent branch (regression: on the flaky 26.07.1 endpoint a
    failed probe zeroed whole endcap collections for a run)."""

    def _tree(self, present: bool = True):
        tree = mock.MagicMock()
        if present:
            tree.arrays.return_value = {"b": mock.MagicMock()}
        else:
            tree.arrays.side_effect = ValueError("bad branch")
        return tree

    def test_transient_open_failure_falls_through_to_next_file(self):
        from trkperf import truth

        with mock.patch("trkperf.truth.io.open_tree",
                        side_effect=[RuntimeError("expired"), self._tree(True)]):
            self.assertTrue(truth._collection_present(["f0", "f1"], "b"))

    def test_genuine_absence_detected_on_opened_file(self):
        from trkperf import truth

        with mock.patch("trkperf.truth.io.open_tree",
                        return_value=self._tree(False)):
            self.assertFalse(truth._collection_present(["f0"], "b"))

    def test_no_file_opens_fails_loud_downstream(self):
        from trkperf import truth

        with mock.patch("trkperf.truth.io.open_tree",
                        side_effect=RuntimeError("expired")):
            # True: let the normal read path raise through the shared
            # failure budget rather than silently zeroing the collection.
            self.assertTrue(truth._collection_present(["f0", "f1"], "b"))


class TestRecoHitCut(unittest.TestCase):
    """The reco-side N_hit / N_si quality cut on the fake-rate metric
    (reco.read_reco_track_hit_counts filter): it excludes sub-threshold tracks
    from BOTH numerator and denominator, is ON by default with the 4/3 floor
    (the same rule truth acceptance applies), and is a true no-op - never
    even reading the hit tables - when explicitly disabled with 0/0."""

    @staticmethod
    def _flagged(n=20):
        # all tracks in one (p, eta) cell so grouping yields a single row
        return pd.DataFrame({
            "file_id": [0] * n,
            "event": list(range(n)),
            "idx": list(range(n)),
            "p": [2.0] * n,
            "eta": [0.2] * n,
            "is_fake": [False] * (n // 2) + [True] * (n // 2),
        })

    @staticmethod
    def _counts(n=20):
        # idx 0,1 (real) have only 3 total hits; idx 10,11 (fake) have only 2
        # silicon -> 4 tracks fail the >=4 total & >=3 silicon cut.
        n_hit = np.full(n, 6); n_si = np.full(n, 4)
        n_hit[0] = n_hit[1] = 3
        n_si[10] = n_si[11] = 2
        return pd.DataFrame({"file_id": [0] * n, "event": list(range(n)),
                             "idx": list(range(n)),
                             "n_reco_hits": n_hit, "n_reco_si_hits": n_si})

    def _run(self, **kw):
        from trkperf.metrics import fake_rate as FR
        with mock.patch("trkperf.reco.read_reco_tracks", return_value=pd.DataFrame()), \
             mock.patch("trkperf.matching.read_associations", return_value=pd.DataFrame()), \
             mock.patch("trkperf.matching.find_fake_tracks", return_value=self._flagged()):
            return FR.compute_fake_rate(["f"], **kw)

    def test_cut_removes_from_both_numerator_and_denominator(self):
        counts = self._counts()
        with mock.patch("trkperf.reco.read_reco_track_hit_counts", return_value=counts):
            out = self._run()          # defaults: 4/3 (config.RECO_MIN_*)
        # 20 tracks - 4 failing = 16 kept; removed fakes (2) shrink numerator too
        self.assertEqual(int(out["n_tracks"].sum()), 16)
        self.assertEqual(int(out["n_fake"].sum()), 8)          # 10 fakes - 2 removed
        self.assertEqual(out.attrs["run_params"]["n_reco_cut_removed"], 4)
        self.assertEqual(out.attrs["run_params"]["min_reco_hits"],
                         config.RECO_MIN_HITS)
        self.assertEqual(out.attrs["run_params"]["min_reco_si_hits"],
                         config.RECO_MIN_SILICON_HITS)

    def test_explicit_zero_off_never_reads_hit_tables(self):
        with mock.patch("trkperf.reco.read_reco_track_hit_counts",
                        side_effect=AssertionError("must not be called")):
            out = self._run(min_reco_hits=0, min_reco_si_hits=0)
        self.assertEqual(int(out["n_tracks"].sum()), 20)
        self.assertEqual(int(out["n_fake"].sum()), 10)
        self.assertEqual(out.attrs["run_params"]["n_reco_cut_removed"], 0)


class TestRecoHitRegionScoping(unittest.TestCase):
    """The reco-side hit classification mirrors the truth region sets: TOF
    counts in its OWN region (barrel TOF in central, endcap TOF in the
    endcaps); the endcap sets also credit barrel silicon (option B - the
    vertex barrel reaches |eta|~2.9, so transition tracks really cross it)."""

    def test_region_sets_mirror_truth(self):
        tr_c, si_c = config.reco_hit_collections("central")
        tr_f, si_f = config.reco_hit_collections("forward")
        tr_b, si_b = config.reco_hit_collections("backward")
        # central: 7 tracking systems + barrel TOF, never endcap TOF,
        # 3 silicon systems
        self.assertIn("TOFBarrelClusterHits", tr_c)
        self.assertNotIn("TOFEndcapClusterHits", tr_c)
        self.assertNotIn("TOFBarrelClusterHits", si_c)   # TOF is never Si
        self.assertEqual(si_c, set(config.SILICON_RECO_HIT_COLLECTIONS))
        # forward: endcap MPGD + endcap Si + TOF endcap + barrel silicon
        self.assertIn("TOFEndcapClusterHits", tr_f)
        self.assertIn("ForwardMPGDEndcapRecHits", tr_f)
        self.assertIn("SiBarrelVertexRecHits", tr_f)
        self.assertIn("SiBarrelTrackerRecHits", tr_f)
        self.assertNotIn("MPGDBarrelRecHits", tr_f)   # barrel gas: not forward
        self.assertEqual(si_f, set(config.SILICON_RECO_HIT_COLLECTIONS))
        # backward: mirror image
        self.assertIn("TOFEndcapClusterHits", tr_b)
        self.assertIn("SiBarrelVertexRecHits", tr_b)
        self.assertNotIn("ForwardMPGDEndcapRecHits", tr_b)
        self.assertEqual(si_b, set(config.SILICON_RECO_HIT_COLLECTIONS))

    def test_fingerprint_deterministic_across_processes(self):
        # repr(set) order varies with PYTHONHASHSEED; hashing it made every
        # fresh process miss the .v3 reco-hit cache (audit 2026-12-01).
        import subprocess, sys
        code = ("import sys; sys.path.insert(0, {repo!r});"
                "from trkperf.reco import _region_set_fingerprint;"
                "print(_region_set_fingerprint('central'),"
                "      _region_set_fingerprint('auto'))").format(
                    repo=str(__import__("pathlib").Path(__file__).resolve().parents[1]))
        outs = {subprocess.run([sys.executable, "-c", code],
                               capture_output=True, text=True,
                               check=True).stdout for _ in range(3)}
        self.assertEqual(len(outs), 1,
                         f"fingerprint varies across processes: {outs}")

    def test_silicon_predicate(self):
        self.assertTrue(config.is_silicon_reco_hit("SiEndcapTrackerRecHits"))
        self.assertTrue(config.is_silicon_reco_hit("SiBarrelVertexRecHits"))
        self.assertFalse(config.is_silicon_reco_hit("TOFEndcapClusterHits"))
        self.assertFalse(config.is_silicon_reco_hit("ForwardMPGDEndcapRecHits"))
        # renamed production: Si-prefixed endcap-tracker name maps via tokens
        self.assertTrue(config.is_silicon_reco_hit("SiTrackerEndcapHits"))
        # a non-Si name cannot be inferred silicon from the barrel token alone
        self.assertFalse(config.is_silicon_reco_hit("MPGDBarrelRecHits"))


class TestEfficiencyRecoGate(unittest.TestCase):
    """Efficiency numerators must honour the same reco-track 4/3 cut that
    fake-rate/resolution apply; denominators must not change."""

    def _patches(self, hits_ok):
        truth_df = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0,
                                  "generator_status": 1, "species": "pi+",
                                  "pt": 2.0, "p": 2.0, "eta": 0.2}])
        layers = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0,
                                "n_hits_total": 5, "n_hits_si": 4}])
        reco_df = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0, "pt": 2.1,
                                 "eta": 0.2, "phi": 0.0, "p": 2.1, "charge": 1,
                                 "pdg": 211, "chi2": 3.0, "ndf": 4.0}])
        assoc_df = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0,
                                  "weight": 0.9, "rec_idx": 0, "sim_idx": 0}])
        counts = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0,
                                "n_reco_hits": 6 if hits_ok else 3,
                                "n_reco_si_hits": 4 if hits_ok else 2}])
        return (mock.patch("trkperf.truth.read_truth_particles", return_value=truth_df),
                mock.patch("trkperf.truth.read_truth_hit_counts", return_value=layers),
                mock.patch("trkperf.reco.read_reco_tracks", return_value=reco_df),
                mock.patch("trkperf.matching.read_associations", return_value=assoc_df),
                mock.patch("trkperf.reco.read_reco_track_hit_counts", return_value=counts))

    def test_matched_track_failing_reco_cut_leaves_numerator(self):
        from trkperf.metrics import efficiency
        p = self._patches(hits_ok=False)
        with p[0], p[1], p[2], p[3], p[4]:
            out = efficiency.compute_efficiency(["f"], species=["pi+"],
                                                chunk_files=0)
        row = out[(out["species"] == "pi+") & (out["n_truth"] > 0)].iloc[0]
        self.assertEqual(int(row["n_truth"]), 1)
        self.assertEqual(int(row["n_in_acceptance"]), 1)   # denominator unchanged
        self.assertEqual(int(row["n_matched"]), 0)         # gated out
        self.assertEqual(int(row["n_matched_in_acceptance"]), 0)
        self.assertEqual(out.attrs["run_params"]["n_reco_cut_removed"], 1)

    def test_passing_track_counted(self):
        from trkperf.metrics import efficiency
        p = self._patches(hits_ok=True)
        with p[0], p[1], p[2], p[3], p[4]:
            out = efficiency.compute_efficiency(["f"], species=["pi+"])
        row = out[(out["species"] == "pi+") & (out["n_truth"] > 0)].iloc[0]
        self.assertEqual(int(row["n_matched"]), 1)
        self.assertEqual(int(row["n_matched_in_acceptance"]), 1)
        self.assertEqual(out.attrs["run_params"]["n_reco_cut_removed"], 0)

    def test_per_column_statistics_floors(self):
        # n_truth >= 50 but n_in_acceptance < 50 must keep the ABSOLUTE value
        # plottable (insufficient_stats_absolute False) while the within-
        # acceptance column stays flagged - the whole point of splitting flags.
        from trkperf.metrics import efficiency
        rows = []
        for j in range(80):                       # 80 primaries, 1 accepted
            rows.append({"file_id": 0, "event": j, "idx": 0,
                         "generator_status": 1, "species": "pi+",
                         "pt": 2.0, "p": 2.0, "eta": 0.2})
        truth_df = pd.DataFrame(rows)
        layers = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0,
                                "n_hits_total": 5, "n_hits_si": 4}])
        reco_df = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0, "pt": 2.1,
                                 "eta": 0.2, "phi": 0.0, "p": 2.1, "charge": 1,
                                 "pdg": 211, "chi2": 3.0, "ndf": 4.0}])
        assoc_df = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0,
                                  "weight": 0.9, "rec_idx": 0, "sim_idx": 0}])
        counts = pd.DataFrame([{"file_id": 0, "event": 0, "idx": 0,
                                "n_reco_hits": 6, "n_reco_si_hits": 4}])
        with mock.patch("trkperf.truth.read_truth_particles", return_value=truth_df), \
             mock.patch("trkperf.truth.read_truth_hit_counts", return_value=layers), \
             mock.patch("trkperf.reco.read_reco_tracks", return_value=reco_df), \
             mock.patch("trkperf.matching.read_associations", return_value=assoc_df), \
             mock.patch("trkperf.reco.read_reco_track_hit_counts", return_value=counts):
            out = efficiency.compute_efficiency(["f"] * 80, species=["pi+"],
                                                min_reco_hits=0, min_reco_si_hits=0)
        cell = out[out["n_truth"] > 0]
        self.assertGreaterEqual(int(cell["n_truth"].sum()), config.MIN_ENTRIES_PER_BIN)
        self.assertLess(int(cell["n_in_acceptance"].sum()), config.MIN_ENTRIES_PER_BIN)
        self.assertFalse(bool(cell["insufficient_stats_absolute"].iloc[0]))
        self.assertTrue(bool(cell["insufficient_stats_within_acceptance"].iloc[0]))
        # back-compat row-level flag == within-acceptance floor
        self.assertTrue(bool(cell["insufficient_stats"].iloc[0]))

    def test_off_restores_previous_behaviour(self):
        from trkperf.metrics import efficiency
        p = self._patches(hits_ok=False)
        with p[0], p[1], p[2], p[3], p[4]:
            out = efficiency.compute_efficiency(
                ["f"], species=["pi+"], min_reco_hits=0, min_reco_si_hits=0)
        row = out[(out["species"] == "pi+") & (out["n_truth"] > 0)].iloc[0]
        self.assertEqual(int(row["n_matched"]), 1)


class TestResolutionFitGuards(unittest.TestCase):
    """Underflow/overflow must not count towards the >=4 fit-points guard, and
    a failed core refit is non-converged, never the tail-contaminated pass 1."""

    def test_mostly_out_of_range_is_not_converged(self):
        vals = np.array([0.010, 0.012, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0])
        fit = binning.fit_gaussian_core(vals, hist_range=(-0.05, 0.05), n_bins=50)
        # only 2 entries inside the range: GetEntries()==8 would fool the old
        # guard; Integral(1,nbins)==4-strict must stop it
        self.assertFalse(fit.converged)

    def test_good_gaussian_still_converges(self):
        rng = np.random.default_rng(3)
        fit = binning.fit_gaussian_core(rng.normal(0.0, 0.05, 2000),
                                        hist_range=(-0.5, 0.5))
        self.assertTrue(fit.converged)
        self.assertGreater(fit.chi2_over_ndf, 0)   # ndf>0 enforced


class TestRatioZeroDenominator(unittest.TestCase):
    """v_clean == 0 with v_bkg > 0 must be NaN, not IEEE +inf."""

    def test_zero_clean_value_yields_nan(self):
        clean = pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "fake_rate": 0.0, "fake_rate_err": 0.001,
             "n_fake": 0, "n_tracks": 1000, "insufficient_stats": False}])
        bkg = pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "fake_rate": 0.05, "fake_rate_err": 0.002,
             "n_fake": 50, "n_tracks": 1000, "insufficient_stats": False}])
        m = report.bkg_over_clean_ratio(clean, bkg, "fake_rate", "fake_rate_err",
                                        count_cols=("n_fake", "n_tracks"))
        self.assertTrue(np.isnan(m["ratio"].iloc[0]))
        self.assertTrue(np.isnan(m["ratio_err"].iloc[0]))
        self.assertFalse(np.isinf(m["ratio"].iloc[0]))


class TestInvertedWindowRejected(unittest.TestCase):
    """A med0 outside hist_range must not enable ROOT auto-buffered binning."""

    def test_values_far_outside_range_are_not_converged(self):
        vals = np.array([3.0, 3.05, 2.95, 3.1, 2.9, 3.02, 2.98, 3.07])
        fit = binning.fit_gaussian_core(vals, hist_range=(-0.5, 0.5))
        self.assertFalse(fit.converged)
        self.assertTrue(np.isnan(fit.sigma))


class TestGeometricCentres(unittest.TestCase):
    """p_bin_center is the log-mean of the (log-spaced) bin."""

    def test_centres_geometric(self):
        # pd.cut rounds interval bounds to 3 decimals (precision=3), so the
        # first p bin is (0.1, 0.237] and its centre sqrt(0.1*0.237).
        expected = float(np.sqrt(0.1 * 0.237))
        got = binning.assign_bins(pd.DataFrame({"p": [0.15], "eta": [0.0]}))
        self.assertAlmostEqual(float(got["p_bin_center"].iloc[0]), expected, places=10)
        # the geometric centre is strictly below the arithmetic mid on log bins
        self.assertLess(float(got["p_bin_center"].iloc[0]), (0.1 + 0.237) / 2)
        # grid rows use the same centres (merge keys align)
        grid = binning.full_bin_grid(None)
        self.assertAlmostEqual(float(grid["p_bin_center"].iloc[0]), expected, places=10)
        # eta centres stay arithmetic (linear bins)
        self.assertAlmostEqual(float(grid["eta_bin_center"].iloc[0]),
                               (config.ETA_BIN_EDGES[0] + config.ETA_BIN_EDGES[1]) / 2,
                               places=10)


class TestResolutionCoreErrors(unittest.TestCase):
    """sigma_err/mu_err come from the core entry count, not the binned
    covariance (measured inflated 50-200% in thin 26.07.1 bins)."""

    def test_core_error_scaling(self):
        rng = np.random.default_rng(7)
        vals = rng.normal(0.0, 0.05, size=4000)
        fit = binning.fit_gaussian_core(vals)
        self.assertTrue(fit.converged)
        self.assertLess(abs(fit.sigma - 0.05), 0.005)
        # n_core ~ all 4000 (range covers >5 sigma); expect ~ sigma/sqrt(2N)
        expect = fit.sigma / np.sqrt(2 * 4000)
        self.assertLess(abs(fit.sigma_err - expect) / expect, 0.15)
        self.assertLess(fit.sigma_err, fit.sigma / np.sqrt(2 * 500))  # not inflated

    def test_tight_pass1_range_keeps_narrow_cores_fittable(self):
        # a 0.004-wide core in the default [-0.5, 0.5] full window: with the
        # old fixed pass-1 range, 100 bins = 0.01 width > the core itself.
        rng = np.random.default_rng(11)
        vals = rng.normal(0.0, 0.004, size=3000)
        fit = binning.fit_gaussian_core(vals)
        self.assertTrue(fit.converged)
        self.assertLess(abs(fit.sigma - 0.004), 0.0015)


class TestBestAssociationNoDoubleCount(unittest.TestCase):
    """A reconstructed track can appear in CentralCKFTrackAssociations once per
    contributing MC particle (e.g. a 6-hit track: 5/6 from A, 1/6 from B -> two
    association rows). The fake-rate grain must be ONE row per track, judged by
    the DOMINANT association, so the denominator/numerator never double-count
    a track. This is the exact case raised in review."""

    def _reco(self):
        return pd.DataFrame({"file_id": [0, 0], "event": [0, 0], "idx": [0, 1],
                             "p": [2.0, 3.0], "eta": [0.2, 0.5]})

    def _assoc(self):
        # track 0: two associations (5/6 -> sim0, 1/6 -> sim1); track 1: only 1/6.
        return pd.DataFrame({"file_id": [0, 0, 0], "event": [0, 0, 0], "idx": [0, 1, 2],
                             "rec_idx": [0, 0, 1], "sim_idx": [0, 1, 2],
                             "weight": [5 / 6, 1 / 6, 1 / 6]})

    def test_best_per_track_collapses_to_one_row(self):
        best = matching._best_association(self._assoc(), ["file_id", "event", "rec_idx"])
        self.assertEqual(len(best), 2)                      # 3 assoc rows -> 2 tracks
        self.assertFalse(best.duplicated(["rec_idx"]).any())
        # the surviving row for track 0 is the dominant 5/6, not 1/6
        w0 = float(best.loc[best["rec_idx"] == 0, "weight"].iloc[0])
        self.assertAlmostEqual(w0, 5 / 6)

    def test_find_fake_tracks_is_per_track_and_majority_judged(self):
        f = matching.find_fake_tracks(self._reco(), self._assoc(),
                                      weight_threshold=0.5).reset_index(drop=True)
        self.assertEqual(len(f), 2)                         # one row per track
        self.assertEqual(f["idx"].tolist(), [0, 1])         # no fan-out / duplication
        self.assertFalse(bool(f.loc[f["idx"] == 0, "is_fake"].item()))  # best 5/6 -> real
        self.assertTrue(bool(f.loc[f["idx"] == 1, "is_fake"].item()))   # best 1/6 -> fake

    def test_n_tracks_equals_reco_count(self):
        # the fake-rate denominator cannot exceed the number of reco tracks.
        f = matching.find_fake_tracks(self._reco(), self._assoc(), 0.5)
        self.assertEqual(len(f), len(self._reco()))

    def test_exact_half_split_is_a_fake(self):
        # A track whose hits split exactly 0.5 / 0.5 between two particles is a
        # strict-majority tie: neither owns it, so it is a FAKE (and the same
        # track cannot be claimed by both in resolution).
        reco = pd.DataFrame({"file_id": [0], "event": [0], "idx": [0],
                             "p": [2.0], "pt": [1.9], "eta": [0.2], "phi": [0.0],
                             "charge": [1.0], "pdg": [0], "chi2": [5.0], "ndf": [4.0]})
        assoc = pd.DataFrame({"file_id": [0, 0], "event": [0, 0], "idx": [0, 1],
                              "rec_idx": [0, 0], "sim_idx": [0, 1],
                              "weight": [0.5, 0.5]})
        f = matching.find_fake_tracks(reco, assoc, weight_threshold=0.5)
        self.assertTrue(bool(f["is_fake"].item()))
        # and the truth-keyed pair table marks BOTH particles unmatched for it
        truth = pd.DataFrame({"file_id": [0, 0], "event": [0, 0], "idx": [0, 1],
                              "p": [2.0, 2.0], "eta": [0.2, 0.2]})
        pairs = matching.build_matched_pairs(truth, reco, assoc, weight_threshold=0.5)
        self.assertFalse(pairs["is_matched"].any())
        # a 0.51 vs 0.49 split still resolves: owner matched, other fake
        assoc2 = assoc.copy(); assoc2["weight"] = [0.51, 0.49]
        f2 = matching.find_fake_tracks(reco, assoc2, weight_threshold=0.5)
        self.assertFalse(bool(f2["is_fake"].item()))
        p2 = matching.build_matched_pairs(truth, reco, assoc2, weight_threshold=0.5)
        self.assertEqual(int(p2.sort_values("idx")["is_matched"].to_numpy().sum()), 1)


class TestTrackHitCounts(unittest.TestCase):
    """Regression for the token-fallback counting bug: an UNKNOWN reco hit
    collection matched by the token rule must be counted on EVERY occurrence,
    not only the first (the _UNKNOWN_SEEN warning-dedup must never gate the
    count itself)."""

    def test_unknown_token_name_counted_every_occurrence(self):
        from trkperf import reco
        trk, si = config.reco_hit_collections("forward")
        names = ["SiEndcapTrackerRecHits",        # known: tracking + silicon
                 "MysteryEndcapTrackerHits",      # unknown: tokens endcap+tracker
                 "MysteryEndcapTrackerHits"]      # second occurrence
        cnt_h, cnt_s = reco._track_hit_counts(names, trk, si, "forward")
        self.assertEqual((cnt_h, cnt_s), (3, 1))
        # repeated across tracks/files (after the NOTE was already emitted)
        cnt_h2, cnt_s2 = reco._track_hit_counts(names, trk, si, "forward")
        self.assertEqual((cnt_h2, cnt_s2), (3, 1))

    def test_other_region_known_name_never_counts(self):
        from trkperf import reco
        trk_f, si_f = config.reco_hit_collections("forward")
        # forward set now includes barrel silicon (option B); the one name
        # that belongs to NO forward system is the backward MPGD -> 0 credit
        cnt_h, cnt_s = reco._track_hit_counts(
            ["SiBarrelVertexRecHits", "TOFEndcapClusterHits",
             "BackwardMPGDEndcapRecHits"], trk_f, si_f, "forward")
        self.assertEqual((cnt_h, cnt_s), (2, 1))   # vtxb(1si)+tof, not the bwd mpgd


class TestRatioPooling(unittest.TestCase):
    """bkg_over_clean_ratio's sigma path pools N-weighted (same estimator as
    aggregate_eta_species), and zero values give NaN errors, not 0*inf."""

    def _frame(self, scale):
        return pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "sigma": 0.10 * scale, "sigma_err": 0.001, "n_matched": 300,
             "fit_converged": True, "insufficient_stats": False},
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": 0.25,
             "sigma": 0.20 * scale, "sigma_err": 0.001, "n_matched": 100,
             "fit_converged": True, "insufficient_stats": False},
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": 0.75,
             "sigma": 5.0 * scale, "sigma_err": 0.0001, "n_matched": 60,
             "fit_converged": False, "insufficient_stats": True},
        ])

    def test_sigma_pooled_n_weighted(self):
        # N-weighted mean of the two converged widths: (0.10*300+0.20*100)/400
        # = 0.125 (inverse-variance would be ~0.10).
        m = report.bkg_over_clean_ratio(self._frame(1.0), self._frame(1.5),
                                        "sigma", "sigma_err", count_cols=None)
        self.assertAlmostEqual(float(m["ratio"].iloc[0]), 1.5, places=6)

    def test_shared_cell_intersection_blocks_simpson(self):
        # clean has a second, far-|eta| wide-sigma cell that bkg cannot
        # contribute (non-converged there); pooling each side over its OWN
        # cells used to yield a fake 0.2 "improvement".
        clean = pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "sigma": 0.10, "sigma_err": 0.005, "n_matched": 100,
             "fit_converged": True},
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": 0.75,
             "sigma": 0.90, "sigma_err": 0.005, "n_matched": 100,
             "fit_converged": True},
        ])
        bkg = pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "sigma": 0.10, "sigma_err": 0.005, "n_matched": 100,
             "fit_converged": True},
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": 0.75,
             "sigma": 0.90, "sigma_err": float("nan"), "n_matched": 40,
             "fit_converged": False},
        ])
        m = report.bkg_over_clean_ratio(clean, bkg, "sigma", "sigma_err",
                                        count_cols=None)
        self.assertAlmostEqual(float(m["ratio"].iloc[0]), 1.0, places=9)

    def test_member_err_propagates_into_ratio_err(self):
        clean, bkg = self._frame(1.0), self._frame(1.5)
        m = report.bkg_over_clean_ratio(clean[clean.fit_converged],
                                        bkg[bkg.fit_converged],
                                        "sigma", "sigma_err", count_cols=None)
        # each side: sqrt(sum (N_i e_i)^2)/sum N over the two converged cells
        # (class _frame: e=(0.001, 0.001) at N=(300, 100))
        e_side = np.sqrt((300 * 0.001) ** 2 + (100 * 0.001) ** 2) / 400.0
        v_c = 0.125
        expect = np.sqrt((e_side / v_c) ** 2 + (1.5 * v_c * e_side / v_c ** 2) ** 2)
        self.assertAlmostEqual(float(m["ratio_err"].iloc[0]), float(expect), places=9)

    def test_zero_value_yields_finite_absolute_error(self):
        # count-based: bkg k=0 of n>0 -> v=0 with finite Wilson error ->
        # ratio 0.0 and FINITE ratio_err (e_bkg/v_clean), not 0*inf NaN
        clean = pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "fake_rate": 0.02, "fake_rate_err": 0.004,
             "n_fake": 20, "n_tracks": 1000, "insufficient_stats": False}])
        bkg = pd.DataFrame([
            {"species": "pi+", "p_bin_center": 1.0, "eta_bin_center": -0.25,
             "fake_rate": 0.0, "fake_rate_err": 0.001,
             "n_fake": 0, "n_tracks": 1000, "insufficient_stats": False}])
        m = report.bkg_over_clean_ratio(clean, bkg, "fake_rate", "fake_rate_err",
                                        count_cols=("n_fake", "n_tracks"))
        self.assertEqual(float(m["ratio"].iloc[0]), 0.0)
        self.assertTrue(np.isfinite(m["ratio_err"].iloc[0]))
        # Two INDEPENDENT samples: Newcombe/MOVER-R (Fieller closed form).
        # k_b = 0 -> R_L = 0 exactly; R_U = hi_b / sqrt(lo_c(2v_c - lo_c)),
        # the zero-numerator limit of the general root.
        from trkperf import binning
        lo_b, hi_b = binning.binomial_interval(0, 1000)
        lo_c, hi_c = binning.binomial_interval(20, 1000)
        self.assertAlmostEqual(float(m["ratio_err_low"].iloc[0]), 0.0, places=12)
        self.assertAlmostEqual(float(m["ratio_err_up"].iloc[0]),
                               hi_b / np.sqrt(lo_c * (2 * 0.02 - lo_c)), places=9)

    def test_two_independent_samples_asymmetric_band(self):
        # Neither side at the edge: band still asymmetric (ratio of
        # independent binomial intervals), NOT a symmetric binomial CI on
        # the ratio value itself.
        clean = pd.DataFrame([{"species": "pi+", "p_bin_center": 1.0,
                               "eta_bin_center": -0.25, "fake_rate": 0.02,
                               "fake_rate_err": 0.004, "n_fake": 20,
                               "n_tracks": 1000, "insufficient_stats": False}])
        bkg = clean.copy()
        bkg["fake_rate"] = 0.04
        bkg["n_fake"] = 40
        m = report.bkg_over_clean_ratio(clean, bkg, "fake_rate",
                                        "fake_rate_err",
                                        count_cols=("n_fake", "n_tracks"))
        from trkperf import binning
        lo_c, hi_c = binning.binomial_interval(20, 1000)
        lo_b, hi_b = binning.binomial_interval(40, 1000)
        # independent re-implementation of the DIRECTIONAL Fieller MOVER-R:
        A = 0.04 * 0.02
        Slo_b, Shi_b = lo_b * (2 * 0.04 - lo_b), hi_b * (2 * 0.04 - hi_b)
        Slo_c, Shi_c = lo_c * (2 * 0.02 - lo_c), hi_c * (2 * 0.02 - hi_c)
        rl = Slo_b / (A + np.sqrt(A * A - Slo_b * Shi_c))
        ru = (A + np.sqrt(A * A - Shi_b * Slo_c)) / Slo_c
        self.assertAlmostEqual(float(m["ratio"].iloc[0]), 2.0, places=12)
        self.assertAlmostEqual(float(m["ratio_err_low"].iloc[0]), 2.0 - rl, places=9)
        self.assertAlmostEqual(float(m["ratio_err_up"].iloc[0]), ru - 2.0, places=9)
        self.assertNotAlmostEqual(2.0 - rl, ru - 2.0, places=4)
        # tighter than the Cartesian box on both sides
        self.assertLess(float(m["ratio_err_up"].iloc[0]), hi_b / lo_c - 2.0)
        self.assertLess(float(m["ratio_err_low"].iloc[0]), 2.0 - lo_b / hi_c)

    def test_ratio_mover_handles_edges(self):
        from trkperf import binning
        def fr(k, n):
            return pd.DataFrame([{"species": "pi+", "p_bin_center": 1.0,
                                  "eta_bin_center": -0.25, "fake_rate": k / n,
                                  "fake_rate_err": 0.001, "n_fake": k,
                                  "n_tracks": n, "insufficient_stats": False}])
        # k_b == 0: band [0, hi_b/sqrt(S(lo_c))], no log(0) anywhere
        m = report.bkg_over_clean_ratio(fr(20, 1000), fr(0, 1000),
                                        "fake_rate", "fake_rate_err",
                                        count_cols=("n_fake", "n_tracks"))
        lo_c, hi_c = binning.binomial_interval(20, 1000)
        lo_b, hi_b = binning.binomial_interval(0, 1000)
        self.assertEqual(float(m["ratio_err_low"].iloc[0]), 0.0)
        self.assertAlmostEqual(float(m["ratio_err_up"].iloc[0]),
                               hi_b / np.sqrt(lo_c * (2 * 0.02 - lo_c)), places=9)
        # DIRECTIONAL asymmetry: near theta = 1 the lower band must be the
        # WIDER one (scalar-variance implementations invert this).
        r, rl_, ru_ = binning.ratio_interval_mover(0.95, 0.8873, 0.9836,
                                                   0.98, 0.9645, 0.9903)
        self.assertGreater(float(r - rl_), float(ru_ - r))
        # non-fraction inputs allowed (compare.py generality)
        rr = binning.ratio_interval_mover(2.0, 1.5, 2.6, 0.5, 0.3, 0.75)
        self.assertTrue(np.all(np.isfinite(rr)))
        # audit 6ddbc88c: k_b = 0 with SMALL k_c (hi_c > 2 v_c ->
        # S(hi_c) < 0) must NOT NaN the valid ratio of 0.
        fr_c = fr(3, 1000)
        m4 = report.bkg_over_clean_ratio(fr_c, fr(0, 200), "fake_rate",
                                         "fake_rate_err",
                                         count_cols=("n_fake", "n_tracks"))
        self.assertEqual(float(m4["ratio"].iloc[0]), 0.0)
        self.assertEqual(float(m4["ratio_err_low"].iloc[0]), 0.0)
        self.assertTrue(bool(np.isfinite(m4["ratio_err_up"].iloc[0])))
        # unbounded CI (lo_c == 0 with v_c > 0) keeps the point ratio
        rr = binning.ratio_interval_mover(0.1, 0.02, 0.2, 0.05, 0.0, 0.15)
        self.assertAlmostEqual(float(np.asarray(rr[0])), 2.0, places=12)
        self.assertTrue(bool(np.isnan(np.asarray(rr[1]))))
        # clean at k_c == n_c (v=1): interval recovery must stay POSITIVE
        # (symmetric form at the 1 edge), not collapse to zero
        m2 = report.bkg_over_clean_ratio(fr(100, 100), fr(50, 1000),
                                         "fake_rate", "fake_rate_err",
                                         count_cols=("n_fake", "n_tracks"))
        self.assertTrue(np.isfinite(m2["ratio_err_up"].iloc[0]))
        self.assertGreater(float(m2["ratio_err_up"].iloc[0]), 0.0)
        # denominator 0 -> NaN ratio, not inf
        m3 = report.bkg_over_clean_ratio(fr(0, 1000), fr(5, 1000),
                                         "fake_rate", "fake_rate_err",
                                         count_cols=("n_fake", "n_tracks"))
        self.assertTrue(bool(np.isnan(m3["ratio"].iloc[0])))

    def test_ratio_sigma_n_excludes_nonconverged(self):
        # >=50 non-converged entries must NOT clear the floor for the pooled
        # sigma cell (n counts only converged, pooled entries)
        base = self._frame(1.0)
        junk = base.copy()
        junk["fit_converged"] = False
        junk["sigma"] = 0.111
        m = report.bkg_over_clean_ratio(base[base.fit_converged], junk,
                                        "sigma", "sigma_err", count_cols=None)
        self.assertTrue(bool(m["insufficient_stats"].iloc[0]))

class TestBootstrapSigmaErr(unittest.TestCase):
    """Phase H: sigma_err = max(seeded full-protocol bootstrap scatter,
    analytic Gaussian-core bound)."""

    def _tail_data(self):
        rng = np.random.default_rng(99)
        v = rng.normal(0, 0.03, 400)
        mask = rng.random(400) < 0.10
        v[mask] = rng.normal(0, 0.09, int(mask.sum()))
        return v

    def test_bootstrap_deterministic(self):
        v = self._tail_data()
        a = binning.fit_gaussian_core(v)
        b = binning.fit_gaussian_core(v)
        self.assertTrue(a.converged and b.converged)
        self.assertEqual(a.sigma_err, b.sigma_err)
        self.assertEqual(a.sigma, b.sigma)

    def test_bootstrap_inflates_vs_pure_bound_on_tails(self):
        v = self._tail_data()
        base = binning.fit_gaussian_core(v, bootstrap=0)
        boot = binning.fit_gaussian_core(v, bootstrap=40)
        bound = base.sigma / np.sqrt(2.0 * (base.n_entries))  # n_core approx
        self.assertGreaterEqual(base.sigma_err, bound * 0.5)
        self.assertGreater(boot.sigma_err, base.sigma_err)
        self.assertLessEqual(boot.sigma_err, 4.0 * base.sigma_err + 1e-12)
        # sigma/mu values untouched by the bootstrap (error-only change)
        self.assertEqual(boot.sigma, base.sigma)
        self.assertEqual(boot.mu, base.mu)


class TestPromptPrimary(unittest.TestCase):
    """Prompt-primary vertex cut relative to the event PV (gen4.end > gen21.end > gen1.med)."""

    def test_pv_priority_gen4_end_beats_isr_displaced_gen21_vtx(self):
        from trkperf import truth
        raw = pd.DataFrame([
            # event 0: ISR trap (like real Event 887): genStatus==21[0] has an
            # upstream creation vertex z=+2250 mm, while genStatus==4 endpoint
            # (and gen21 endpoint) sits at the true collision PV (0.1, 0.0, -32.5).
            {"file_id": 0, "event": 0, "idx": 0, "generator_status": 4,
             "vx": 0.0, "vy": 0.0, "vz": 0.0, "ex": 0.1, "ey": 0.0, "ez": -32.5},
            {"file_id": 0, "event": 0, "idx": 1, "generator_status": 21,
             "vx": 50.8, "vy": -2.2, "vz": 2250.0, "ex": 0.1, "ey": 0.0, "ez": -32.5},
            {"file_id": 0, "event": 0, "idx": 2, "generator_status": 1,
             "vx": 0.1, "vy": 0.0, "vz": -32.5, "ex": 10.0, "ey": 10.0, "ez": 100.0},
            {"file_id": 0, "event": 0, "idx": 3, "generator_status": 1,
             "vx": 5.1, "vy": 0.0, "vz": -32.5, "ex": 20.0, "ey": 20.0, "ez": 200.0},
            {"file_id": 0, "event": 0, "idx": 4, "generator_status": 0,
             "vx": 0.1, "vy": 0.0, "vz": -32.5, "ex": 30.0, "ey": 30.0, "ez": 300.0},
            # event 1: no genStatus==4 -> falls back to genStatus==21 endpoint
            {"file_id": 0, "event": 1, "idx": 0, "generator_status": 21,
             "vx": 99.0, "vy": 99.0, "vz": 999.0, "ex": 0.2, "ey": -0.1, "ez": 30.0},
            {"file_id": 0, "event": 1, "idx": 1, "generator_status": 1,
             "vx": 0.2, "vy": -0.1, "vz": 30.0, "ex": 0.0, "ey": 0.0, "ez": 0.0},
            {"file_id": 0, "event": 1, "idx": 2, "generator_status": 1,
             "vx": 0.2, "vy": -0.1, "vz": 35.0, "ex": 0.0, "ey": 0.0, "ez": 0.0},
            # event 2: neither gen4 nor gen21 -> median of genStatus==1 vertices
            {"file_id": 0, "event": 2, "idx": 0, "generator_status": 1,
             "vx": 1.0, "vy": 0.0, "vz": 10.0, "ex": 0.0, "ey": 0.0, "ez": 0.0},
            {"file_id": 0, "event": 2, "idx": 1, "generator_status": 1,
             "vx": 1.0, "vy": 0.0, "vz": 10.0, "ex": 0.0, "ey": 0.0, "ez": 0.0},
            {"file_id": 0, "event": 2, "idx": 2, "generator_status": 1,
             "vx": 4.0, "vy": 0.0, "vz": 10.0, "ex": 0.0, "ey": 0.0, "ez": 0.0},
        ])
        vtx = truth._vertex_offsets_from_df(raw)
        self.assertEqual(len(vtx), 7)  # only genStatus == 1 rows
        e0 = vtx[vtx["event"] == 0].set_index("idx")
        self.assertAlmostEqual(float(e0.loc[2, "vtx_dr_mm"]), 0.0, places=9)
        self.assertAlmostEqual(float(e0.loc[3, "vtx_dr_mm"]), 5.0, places=9)
        kept = truth.filter_prompt_primary(
            vtx[["file_id", "event", "idx"]], vtx, max_dr_mm=1.0, max_dz_mm=1.0
        )
        self.assertEqual(list(kept[kept["event"] == 0]["idx"]), [2])
        self.assertEqual(list(kept[kept["event"] == 1]["idx"]), [1])
        self.assertEqual(sorted(kept[kept["event"] == 2]["idx"].tolist()), [0, 1])

    def test_fake_rate_excludes_non_prompt_matches_not_marks_fake(self):
        from unittest import mock
        from trkperf.metrics import fake_rate as FR
        # 4 reco tracks at p=2.0 GeV, eta=0.0:
        #   idx=0: w=0.9 to sim_idx=10 (prompt gen1, dr=0, dz=0) -> REAL prompt
        #   idx=1: w=0.9 to sim_idx=11 (displaced gen1, dr=25 mm) -> EXCLUDED
        #   idx=2: w=0.9 to sim_idx=12 (GEANT4 secondary gen0, absent from vtx_df) -> EXCLUDED
        #   idx=3: w=0.3 to sim_idx=10 (combinatorial ghost, w<=0.5) -> FAKE
        reco_df = pd.DataFrame({
            "file_id": [0, 0, 0, 0], "event": [0, 0, 0, 0], "idx": [0, 1, 2, 3],
            "p": [2.0, 2.0, 2.0, 2.0], "pt": [2.0, 2.0, 2.0, 2.0],
            "eta": [0.0, 0.0, 0.0, 0.0], "phi": [0.0, 0.0, 0.0, 0.0],
        })
        assoc_df = pd.DataFrame({
            "file_id": [0, 0, 0, 0], "event": [0, 0, 0, 0], "idx": [0, 1, 2, 3],
            "rec_idx": [0, 1, 2, 3], "sim_idx": [10, 11, 12, 10],
            "weight": [0.9, 0.9, 0.9, 0.3],
        })
        vtx_df = pd.DataFrame({
            "file_id": [0, 0], "event": [0, 0], "idx": [10, 11],
            "vtx_dr_mm": [0.0, 25.0], "vtx_dz_mm": [0.0, 0.0],
        })
        with mock.patch("trkperf.reco.read_reco_tracks", return_value=reco_df), \
             mock.patch("trkperf.matching.read_associations", return_value=assoc_df), \
             mock.patch("trkperf.truth.read_truth_vertex_offsets", return_value=vtx_df):
            out = FR.compute_fake_rate(
                ["f0.root"], min_reco_hits=0, min_reco_si_hits=0,
                max_vtx_dr_mm=1.0, max_vtx_dz_mm=1.0,
            )
        # Only idx=0 (real prompt) and idx=3 (ghost) remain; idx=1,2 excluded!
        self.assertEqual(int(out["n_tracks"].sum()), 2)
        self.assertEqual(int(out["n_fake"].sum()), 1)
        self.assertEqual(out.attrs["run_params"]["n_non_prompt_tracks_excluded"], 2)

    def test_skipped_vertex_file_drops_tracks_cleanly_even_without_reco_cut(self):
        from unittest import mock
        from trkperf.metrics import fake_rate as FR
        # File 0 succeeds; file 1 fails during read_truth_vertex_offsets and is
        # added to shared['skipped']. With min_reco_hits=0, file 1's tracks must
        # be dropped completely - neither counted as fake nor as excluded.
        reco_df = pd.DataFrame({
            "file_id": [0, 1], "event": [0, 0], "idx": [0, 0],
            "p": [2.0, 2.0], "pt": [2.0, 2.0], "eta": [0.0, 0.0], "phi": [0.0, 0.0],
        })
        assoc_df = pd.DataFrame({
            "file_id": [0, 1], "event": [0, 0], "idx": [0, 0],
            "rec_idx": [0, 0], "sim_idx": [5, 5], "weight": [0.95, 0.95],
        })

        def fake_vtx(paths, *, max_failures=0, shared_failures=None):
            shared_failures.setdefault("skipped", []).append(paths[1])
            return pd.DataFrame({
                "file_id": [0], "event": [0], "idx": [5],
                "vtx_dr_mm": [0.0], "vtx_dz_mm": [0.0],
            })

        with mock.patch("trkperf.reco.read_reco_tracks", return_value=reco_df), \
             mock.patch("trkperf.matching.read_associations", return_value=assoc_df), \
             mock.patch("trkperf.truth.read_truth_vertex_offsets", side_effect=fake_vtx):
            out = FR.compute_fake_rate(
                ["f0.root", "f1.root"], max_failures=1,
                min_reco_hits=0, min_reco_si_hits=0,
                max_vtx_dr_mm=1.0, max_vtx_dz_mm=1.0,
            )
        self.assertEqual(int(out["n_tracks"].sum()), 1)
        self.assertEqual(int(out["n_fake"].sum()), 0)
        self.assertEqual(out.attrs["run_params"]["n_non_prompt_tracks_excluded"], 0)
        self.assertEqual(out.attrs["skipped_files"], ["f1.root"])

    def test_vtx_cache_key_hashes_recipe_and_plot_title_respects_mode(self):
        from unittest import mock
        from trkperf import cli, truth
        k1 = truth._vtx_cache_path("/c", "root://x//a.root")
        with mock.patch.object(truth, "_PV_RECIPE", "changed"):
            k2 = truth._vtx_cache_path("/c", "root://x//a.root")
        self.assertNotEqual(k1, k2)
        # Canonical plot title stays None; prompt mode annotates [prompt primary]
        self.assertIsNone(cli._prompt_plot_title({"dataset_tag": "clean26071"}, "efficiency"))
        self.assertIn(
            "[prompt primary]",
            cli._prompt_plot_title(
                {"dataset_tag": "clean26071", "prompt_primary": True},
                "efficiency", "barrel",
            ),
        )

    def test_cli_prompt_primary_flags(self):
        from trkperf import cli
        p = cli.build_parser()
        for cmd in ("acceptance", "efficiency", "resolution", "fake-rate"):
            args = p.parse_args([cmd, "--dataset-tag", "clean26071", "--prompt-primary"])
            dr, dz = cli._resolve_vtx_cuts(args)
            self.assertEqual(dr, config.PROMPT_PRIMARY_MAX_DR_MM)
            self.assertEqual(dz, config.PROMPT_PRIMARY_MAX_DZ_MM)
            args0 = p.parse_args([cmd, "--dataset-tag", "clean26071"])
            self.assertEqual(cli._resolve_vtx_cuts(args0), (None, None))


if __name__ == "__main__":
    unittest.main()
