"""Bin assignment and the Gaussian-core fit used by the resolution metric.

Binning and fitting are kept separate from the metric modules so both can be
tested/reused independently (e.g. a future PID module will want the same
p/eta binning without needing anything from resolution.py).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import config


def _root():
    """Lazy-import ROOT (a heavy dependency) on first use.

    Kept behind a function so binning.py's non-fit parts (bin assignment,
    binomial error) import and run without PyROOT, which is only needed by
    the resolution fit.
    """
    import ROOT

    ROOT.gROOT.SetBatch(True)  # headless: never pop up a canvas
    return ROOT


#: Monotonic id used to give every ROOT histogram/function a unique name.
#: gROOT caches objects by name; reusing the same name for a later histogram
#: in the same process silently returns the *stale* first object (classic ROOT
#: gotcha), so each fit pass needs its own name.
_ROOT_OBJECT_COUNTER = [0]


def _next_root_name(base: str) -> str:
    _ROOT_OBJECT_COUNTER[0] += 1
    return f"{base}_{_ROOT_OBJECT_COUNTER[0]}"


def _geometric_center(interval) -> float:
    """log-mean (geometric) centre of a momentum interval.

    p bins are log-spaced, so the centre quoted on plots/tables is sqrt(lo*hi)
    - the arithmetic mid would bias every point high on log-x (e.g. 0.3995 vs
    0.365 for (0.237,0.562]). eta bins are linear, so ``.mid`` stays correct.
    """
    return float(np.sqrt(interval.left * interval.right))


def assign_bins(
    df: pd.DataFrame,
    p_col: str = "p",
    eta_col: str = "eta",
    p_edges: np.ndarray = config.P_BIN_EDGES,
    eta_edges: np.ndarray = config.ETA_BIN_EDGES,
) -> pd.DataFrame:
    """Add categorical p_bin/eta_bin columns, plus their numeric centers.

    Binning is in TOTAL momentum p (criterion change 2026-10; the frames fed
    here carry truth p for the truth-side metrics and the track's own p for
    the fake rate). p_bin_center is the geometric mean of the (log-spaced)
    interval; eta_bin_center the arithmetic one. Rows falling outside
    [p_edges[0], p_edges[-1]] or [eta_edges[0], eta_edges[-1]] get
    p_bin/eta_bin = NaN (pandas' default pd.cut behaviour) - callers should
    drop these before computing a metric, they are out of the analysis'
    defined phase space, not a bug.
    """
    out = df.copy()
    out["p_bin"] = pd.cut(out[p_col], bins=p_edges)
    out["eta_bin"] = pd.cut(out[eta_col], bins=eta_edges)
    # astype(float): on an empty frame Series.apply preserves the input's
    # categorical dtype, which would poison every downstream fillna/merge.
    out["p_bin_center"] = out["p_bin"].apply(
        lambda i: _geometric_center(i) if pd.notna(i) else np.nan
    ).astype(float)
    out["eta_bin_center"] = out["eta_bin"].apply(
        lambda i: i.mid if pd.notna(i) else np.nan
    ).astype(float)
    return out


def _bin_categories(edges: np.ndarray) -> pd.IntervalIndex:
    """The exact categoricals ``assign_bins`` cuts with.

    ``pd.cut`` rounds breakpoints to ``precision=3`` decimals, so rebuilding
    categories from the raw edges (e.g. via ``from_breaks``) yields
    *different* intervals that would never merge-match. Deriving them through
    ``pd.cut`` itself keeps grid and result keys identical by construction.
    """
    return pd.cut(pd.Series([float(edges[0])]), bins=np.asarray(edges)).cat.categories


def full_bin_grid(species: list[str] | None) -> pd.DataFrame:
    """Cartesian species x p x eta grid (categorical bins + centers).

    A groupby only yields observed bins, so bins with zero entries would be
    silently absent from a metric table. AGENTS.md requires those reported as
    insufficient statistics instead, so every metric right-joins its counts
    onto this grid. ``species=None`` means "no species axis" (fake rate).
    The categoricals are built from the same edges ``assign_bins`` cuts with,
    so the merge keys match exactly.
    """
    p = _bin_categories(config.P_BIN_EDGES)
    eta = _bin_categories(config.ETA_BIN_EDGES)
    recs = []
    specs: list = [None] if species is None else list(species)
    for s in specs:
        for pi in p:
            for ei in eta:
                recs.append((s, pi, ei, _geometric_center(pi), ei.mid))
    grid = pd.DataFrame(
        recs, columns=["species", "p_bin", "eta_bin", "p_bin_center", "eta_bin_center"]
    )
    if species is None:
        grid = grid.drop(columns=["species"])
    grid["p_bin"] = pd.Categorical(grid["p_bin"], categories=p)
    grid["eta_bin"] = pd.Categorical(grid["eta_bin"], categories=eta)
    return grid


def gaussian(x: np.ndarray, amplitude: float, mu: float, sigma: float) -> np.ndarray:
    """Plain Gaussian, no offset - the resolution fit is signal-only (a
    truth-matched residual distribution, not a peak over background).

    Kept for symmetry with the ROOT "gaus" TF1 formula
    (A * exp(-0.5*((x-mu)/sigma)^2)); the actual fit is done by ROOT.
    """
    return amplitude * np.exp(-0.5 * ((x - mu) / sigma) ** 2)


@dataclass
class GaussianFitResult:
    """Result of :func:`fit_gaussian_core`, including the diagnostics needed
    to judge whether the fit should be trusted (AGENTS.md Definition of
    done: chi2/ndf of order 1 - chi2 here is the Poisson deviance G^2)."""

    n_entries: int
    mu: float
    sigma: float
    mu_err: float
    sigma_err: float
    chi2: float
    ndf: int
    converged: bool

    @property
    def chi2_over_ndf(self) -> float:
        return self.chi2 / self.ndf if self.ndf > 0 else float("nan")


def fit_gaussian_core(
    values: np.ndarray,
    hist_range: tuple[float, float] = config.RESOLUTION_FIT_HIST_RANGE,
    n_bins: int = config.RESOLUTION_FIT_HIST_BINS,
    core_sigma: float = config.RESOLUTION_FIT_CORE_SIGMA,
    max_sigma: float = config.RESOLUTION_MAX_SIGMA,
    bootstrap: int | None = None,
) -> GaussianFitResult:
    """Two-pass Gaussian fit to the core of a residual distribution, using ROOT.

    The fit is done by ROOT's ``TH1F.Fit(TF1("gaus"))`` (not scipy), so the
    numbers a user re-fits by hand in a ROOT session match trkperf's exactly,
    and the fitted TF1 can be drawn with the standard ROOT plotting tools.

    Pass 1: robust range from the data (median +/- 5 x 1.4826 x MAD, clipped
    to hist_range, so a narrow core is not binned at 0.01-wide steps from a
    fixed +/-0.5 window), histogrammed and fitted to get a rough (mu, sigma).
    Pass 2: re-histogram and re-fit restricted to
    [mu - core_sigma*sigma, mu + core_sigma*sigma] from pass 1, so
    non-Gaussian tails (mis-reconstruction, bremsstrahlung, hard scattering)
    do not bias the reported width. The pass-2 result is what is returned;
    if pass 2 fails to converge the bin is reported NON-converged - pass 1's
    width includes the tails and must not masquerade as a core resolution.

    Uncertainties: the fit is a binned POISSON LIKELIHOOD fit ("L", since
    2026-11-30; the default Pearson chi2 mis-curves sparse histograms -
    50-60 empty bins out of 100 in thin 26.07.1 bins - inflating par errors
    2-5x and biasing sigma). With "L" ROOT's own covariance agrees with the
    analytic Gaussian-core bound; we still report sigma_err =
    sigma / sqrt(2 * n_core) and mu_err = sigma / sqrt(n_core), with n_core
    the entries inside the final fit range. chi2/ndf is computed explicitly
    as the binned Poisson (Baker-Cousins) deviance G^2, asymptotically
    chi2 with nbins-npar dof (res.Chi2() under "L" is -2 ln L, not usable).

    sigma_err/mu_err: analytic Gaussian-core bound (sigma/sqrt(2 n_core),
    sigma/sqrt(n_core)) FLOORED UP by a seeded n-bootstrap of the whole
    two-pass protocol (config.RESOLUTION_FIT_BOOTSTRAP trials; the tail-
    driven pass-2 window jitter makes the analytic bound ~1.2-1.45x
    optimistic on tail-bearing bins, MC-measured; a within-window kurtosis
    correction does NOT capture it).

    The Gaussian's sigma is constrained (via TF1::SetParLimits) to
    [0, max_sigma]. Since resolution is defined on
    Delta(p)/p = (p_reco - p_truth) / p_truth, a width of 1.0 means a
    100% resolution - the natural physical maximum. A fit that hits the upper
    bound, or otherwise fails to converge, is reported as ``converged=False``
    (sigma/NaN) rather than an unphysical huge number.

    A `GaussianFitResult` is always returned, even on failure
    (`converged=False`, other fields NaN) - callers must check `converged`
    and `n_entries` before trusting `sigma`; this function never raises just
    because a fit didn't converge (that is an expected outcome for a
    low-statistics bin, not a bug).
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    n_entries = len(values)

    ROOT = _root()

    def _fit(vals: np.ndarray, rng: tuple[float, float]) -> tuple | None:
        # Degenerate/inverted window (pathological med0 outside hist_range
        # could clip to xup <= xlow, which makes TH1F silently switch to
        # ROOT's auto-buffered axis and fit arbitrary outliers instead of
        # rejecting the bin) -> refuse the fit.
        if not (np.isfinite(rng[0]) and np.isfinite(rng[1])) or rng[0] >= rng[1]:
            return None
        h = ROOT.TH1F(
            _next_root_name("h"), "h", n_bins, rng[0], rng[1]
        )
        # Detach from gDirectory: TH1F registers itself globally, and one
        # histogram per fit x thousands of bins per run would leak the whole
        # set into ROOT's current directory for the process lifetime.
        h.SetDirectory(0)
        for v in vals:
            h.Fill(float(v))
        # Count only IN-RANGE entries: Fill() bumps GetEntries() for
        # under/overflow too, and 4 outside points must not let ROOT fit the
        # 3 parameters to fewer than 4 real values.
        if int(h.Integral(1, h.GetNbinsX())) < 4:
            return None
        f = ROOT.TF1(_next_root_name("f"), "gaus", rng[0], rng[1])
        # NB: no TF1.SetDirectory in this ROOT - TF1 is not registered in
        # gDirectory by the constructor (unlike TH1F), so only the histogram
        # needed detaching above.
        # Only constrain sigma (the physical quantity of interest): lower bound
        # keeps it positive; upper bound = RESOLUTION_MAX_SIGMA (1.0) enforces
        # the physical maximum on Delta(p)/p. Leave the amplitude free.
        f.SetParLimits(2, 1e-9, float(max_sigma))
        # Seed the parameters (amplitude, mean, sigma) from the data so they
        # start inside their bounds - avoids ROOT's "bounds outside current
        # value" chatter and gives the minimiser a sensible starting point.
        peak_bin = int(h.GetMaximumBin())
        f.SetParameters(
            float(h.GetBinContent(peak_bin)),
            float(h.GetBinCenter(peak_bin)),
            # keep the seed strictly inside SetParLimits: h.GetRMS() is 0 for
            # a degenerate all-one-bin histogram and would sit on the bound.
            max(1e-9, min(float(h.GetRMS()), max_sigma)),
        )
        try:
            # "L": binned POISSON LIKELIHOOD fit, not the default Pearson
            # chi2. Thin bins (n_core ~ 100-300 spread over 100 bins) leave
            # 50-60 empty bins with 1-3 counts elsewhere; the chi2 machinery
            # (sqrt(N) errors, GLH empty-bin prescription) mis-curved the
            # surface there - inflating par errors 2-5x AND biasing sigma,
            # verified on 26.07.1 (chi2: err 17-26% vs likelihood: 6.2% ==
            # sigma/sqrt(2 n_core) on the same histogram). With "L" the fit,
            # its covariance, and our analytic sigma_err all agree.
            res = h.Fit(f, "S Q R N L")
        except Exception:
            return None
        # A failed/degenerate fit can return a null or empty TFitResultPtr.
        # Any attribute access on a null one raises ReferenceError (attempt to
        # access a null-pointer) outside PyROOT's normal fit-return handling -
        # guard the whole inspection so such a bin is reported non-converged
        # instead of crashing the run. `not res` from the old guard cannot be
        # relied on alone: a partially-initialised result can be truthy yet
        # still raise on member access.
        try:
            is_empty = res.IsEmpty()
            status = res.Status()
            popt = list(res.Parameters())
            perr = list(res.Errors())
        except ReferenceError:
            return None
        if is_empty or status != 0:
            return None
        ndf = int(res.Ndf())
        if ndf <= 0:
            # A fit with zero (or negative) degrees of freedom has no
            # goodness-of-fit and no meaningful covariance - degenerate, not
            # converged.
            return None
        # If the fit pinned sigma against the physical maximum, the data is
        # not describable by any physical resolution -> treat as failed.
        if popt[2] >= max_sigma * 0.999:
            return None
        # Goodness-of-fit: res.Chi2() under "L" is -2 ln L, not a chi2-type
        # statistic - use the binned Poisson (Baker-Cousins) likelihood-ratio
        # deviance G^2 = 2*sum[ m - c + c*ln(c/m) ], the natural companion of
        # the likelihood fit (asymptotically chi2_{nbins-npar}; the c*ln term
        # is dropped for empty bins). Unlike a Pearson sum divided by a
        # floored model value, a stray count in a far tail bin adds O(ln),
        # not O(1/m) - it cannot blow up the far_and_bad_chi2 guard below.
        nb = h.GetNbinsX()
        if nb - 3 <= 0:
            return None
        gof = 0.0
        for i in range(1, nb + 1):
            c_i = h.GetBinContent(i)
            m_i = max(f.Eval(h.GetBinCenter(i)), 1e-300)
            gof += m_i - c_i
            if c_i > 0:
                gof += c_i * np.log(c_i / m_i)
        return popt, perr, float(2.0 * gof), nb - 3

    def _fit_fast(vals: np.ndarray, rng: tuple) -> tuple | None:
        """_fit equivalent building the histogram via np.histogram +
        SetContent (O(C) ROOT calls instead of one Fill per entry) - used
        only by bootstrap trials, where the primary-fit bit-compatibility
        with the Fill path does not matter (verified equal bin contents;
        fit start-seed via GetRMS sees identical contents either way)."""
        if not (np.isfinite(rng[0]) and np.isfinite(rng[1])) or rng[0] >= rng[1]:
            return None
        edges = np.linspace(rng[0], rng[1], n_bins + 1)
        counts, _ = np.histogram(vals, bins=edges)
        h = ROOT.TH1F(_next_root_name("h"), "h", n_bins, rng[0], rng[1])
        h.SetDirectory(0)
        for i, c in enumerate(counts):
            if c:
                h.SetBinContent(i + 1, float(c))
        nb_low = int(np.count_nonzero(vals < rng[0]))
        nb_hi = int(np.count_nonzero(vals > rng[1]))
        if nb_low:
            h.SetBinContent(0, float(nb_low))
        if nb_hi:
            h.SetBinContent(n_bins + 1, float(nb_hi))
        if int(counts.sum()) < 4:
            return None
        f = ROOT.TF1(_next_root_name("f"), "gaus", rng[0], rng[1])
        f.SetParLimits(2, 1e-9, float(max_sigma))
        peak_bin = int(h.GetMaximumBin())
        f.SetParameters(
            float(h.GetBinContent(peak_bin)),
            float(h.GetBinCenter(peak_bin)),
            max(1e-9, min(float(h.GetRMS()), max_sigma)),
        )
        try:
            res = h.Fit(f, "S Q R N L")
            if res.IsEmpty() or res.Status() != 0:
                return None
            if int(res.Ndf()) <= 0:
                # degenerate (resample collapsed into <=3 occupied bins):
                # no meaningful covariance - mirror _fit's guard.
                return None
            popt = list(res.Parameters())
            perr = list(res.Errors())
        except Exception:
            return None
        if popt[2] >= max_sigma * 0.999:
            return None
        gof = 0.0
        for i in range(1, n_bins + 1):
            c_i = h.GetBinContent(i)
            m_i = max(f.Eval(h.GetBinCenter(i)), 1e-300)
            gof += m_i - c_i
            if c_i > 0:
                gof += c_i * np.log(c_i / m_i)
        return popt, perr, float(2.0 * gof), n_bins - 3

    def _protocol(vals: np.ndarray, fast: bool) -> dict | None:
        """The full two-pass core fit + guards; None = not converged."""
        _fit_ = _fit_fast if fast else _fit
        n_e = len(vals)
        # Pass-1 range: robust core window from the data itself (median +/- 5 x
        # 1.4826 x MAD, >= one hist_range bin wide), clipped to the configured
        # range. A fixed +/-0.5 window would bin a 0.004-wide core in 0.01
        # steps, so pass 2 could never resolve it.
        if n_e >= 8:
            med0 = float(np.median(vals))
            mad0 = float(np.median(np.abs(vals - med0)))
            half = max(5.0 * 1.4826 * mad0,
                       (hist_range[1] - hist_range[0]) / n_bins)
            r1 = (max(hist_range[0], med0 - half), min(hist_range[1], med0 + half))
        else:
            r1 = hist_range
        pass1 = _fit_(vals, r1)
        if pass1 is None:
            return None
        popt1, _perr1, _chi2_1, _ndf_1 = pass1
        mu1, sigma1 = popt1[1], popt1[2]
        core_range = (mu1 - core_sigma * abs(sigma1), mu1 + core_sigma * abs(sigma1))
        pass2 = _fit_(vals, core_range)
        if pass2 is None:
            # No clean core refit: pass 1's width includes the non-Gaussian
            # tails (brems, mis-reconstruction), so reporting it as a
            # converged CORE width would be silently wrong.
            return None
        popt, perr, chi2, ndf = pass2
        mu, sigma = float(popt[1]), abs(float(popt[2]))
        # Reject a center far outside the data's central mass with a poor
        # goodness-of-fit (the fit collapsed onto a spurious blob).
        med = float(np.median(vals))
        if (abs(mu - med) > 3.0 * (sigma + 1e-9)
                and (chi2 / ndf if ndf > 0 else 1.0) > 5.0):
            return None
        if not np.all(np.isfinite(perr)):
            return None
        n_core = int(np.count_nonzero((vals >= core_range[0]) & (vals <= core_range[1])))
        if n_core < 4:
            return None
        return dict(mu=mu, sigma=sigma, chi2=chi2, ndf=ndf, n_core=n_core)

    result = _protocol(values, fast=False)
    if result is None:
        return GaussianFitResult(
            n_entries=n_entries, mu=float("nan"), sigma=float("nan"),
            mu_err=float("nan"), sigma_err=float("nan"),
            chi2=float("nan"), ndf=0, converged=False)
    sigma = result["sigma"]
    n_core = result["n_core"]
    # Analytic floor: unbinned Gaussian-core bound sigma/sqrt(2 n_core),
    # mu sigma/sqrt(n_core) (see docstring).
    sigma_err = float(sigma / np.sqrt(2.0 * n_core))
    mu_err = float(sigma / np.sqrt(float(n_core)))

    if bootstrap is None:
        bootstrap = config.RESOLUTION_FIT_BOOTSTRAP
    if bootstrap and n_entries >= 24 and n_core >= 8:
        # Seeded full-protocol bootstrap: resample, rerun BOTH passes
        # (window jitter included), take the empirical scatter when it
        # exceeds the analytic bound. Seed from the data hash -> identical
        # errors on every rerun of the same bin (reproducibility).
        seed = int.from_bytes(
            hashlib.blake2b(np.ascontiguousarray(values).tobytes(),
                            digest_size=8).digest(), "little")
        rg = np.random.default_rng(seed)
        trials = int(bootstrap)
        draws = []
        for _ in range(trials):
            idx = rg.integers(0, n_entries, n_entries)
            r = _protocol(values[idx], fast=True)
            if r is not None:
                draws.append(r["sigma"])
        if len(draws) >= max(16, int(0.4 * trials)):
            scatter = float(np.std(draws, ddof=1))
            if scatter > sigma_err:
                factor = min(scatter / sigma_err, 4.0)
                sigma_err *= factor
                mu_err *= factor

    return GaussianFitResult(
        n_entries=n_entries,
        mu=result["mu"],
        sigma=sigma,
        mu_err=mu_err,
        sigma_err=sigma_err,
        chi2=result["chi2"],
        ndf=result["ndf"],
        converged=True,
    )


def _wilson_pair(k_i: float, n_i: float, cl: float = 0.95) -> tuple[float, float]:
    """Wilson score interval - closed-form fallback when PyROOT is absent."""
    z = {0.95: 1.96, 0.90: 1.645, 0.99: 2.576}.get(round(cl, 2), 1.96)
    denom = 1.0 + z * z / n_i
    center = (k_i / n_i + z * z / (2.0 * n_i)) / denom
    half = z * np.sqrt((k_i / n_i) * (1 - k_i / n_i) / n_i
                       + z * z / (4.0 * n_i * n_i)) / denom
    return float(np.clip(center - half, 0.0, 1.0)), float(np.clip(center + half, 0.0, 1.0))


def _beta_quantile_fn():
    """ROOT.Math.beta_quantile - the function TEfficiency's Clopper-Pearson
    ("C") branch uses; None if PyROOT unavailable (Wilson fallback)."""
    try:
        import ROOT  # noqa: PLC0415 - lazy, keeps fractions usable without PyROOT
        return ROOT.Math.beta_quantile
    except Exception:
        return None


def binomial_interval(k: np.ndarray | int, n: np.ndarray | int,
                      cl: float | None = None) -> tuple:
    """TEfficiency (Clopper-Pearson) binomial interval for k/n.

    Exactly TEfficiency's "C" option: lo = beta_quantile((1-cl)/2; k, n-k+1)
    (0 at k=0), hi = beta_quantile(1-(1-cl)/2; k+1, n-k) (1 at k=n) - the
    construction makes BOTH binomial tails equal (1-cl)/2, verified in the
    test suite against exact tail sums. Asymmetric near the edges, never
    zero-width at k=0 or k=n (exactly the most-quoted bins: efficiency ~1,
    fake rate ~0). NaN where n == 0; cl defaults to config.BINOMIAL_CL.
    Falls back to the Wilson score interval where PyROOT is unavailable
    (closed form kept for that fallback only - this project's sanctioned
    beta quantile is ROOT's).
    """
    if cl is None:
        cl = config.BINOMIAL_CL
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    kk, nn = np.broadcast_arrays(k, n)
    lo = np.full(nn.shape, np.nan)
    hi = np.full(nn.shape, np.nan)
    a = (1.0 - cl) / 2.0
    bq = _beta_quantile_fn()
    flat_k, flat_n = kk.ravel(), nn.ravel()
    flat_lo, flat_hi = lo.ravel(), hi.ravel()
    for i in range(flat_k.size):
        n_i, k_i = float(flat_n[i]), float(flat_k[i])
        if not (n_i > 0) or not np.isfinite(k_i):
            continue
        k_i = min(max(k_i, 0.0), n_i)
        if bq is None:
            flat_lo[i], flat_hi[i] = _wilson_pair(k_i, n_i, cl)
        else:
            flat_lo[i] = 0.0 if k_i <= 0 else float(bq(a, k_i, n_i - k_i + 1))
            flat_hi[i] = 1.0 if k_i >= n_i else float(bq(1.0 - a, k_i + 1.0, n_i - k_i))
    # endpoints must bracket the POINT ESTIMATE k/n exactly (kills the
    # ~1e-17 float noise that made err_low negative at k = 0 in the
    # fallback path)
    with np.errstate(divide="ignore", invalid="ignore"):
        pv = np.where(nn > 0, kk / nn, np.nan)
    lo = np.minimum(lo, pv)
    hi = np.maximum(hi, pv)
    return lo, hi


def _mover_sq(v, lim):
    """(z*sigma)^2 recovered for ONE direction from a component CI endpoint:
    if lim = v -+ d is a normal-approximation limit at signed distance d,
    then v^2 - d^2 = lim*(2v - lim). Works for any real v (not only
    fractions); <= 0 when the recovered interval reaches past 0."""
    v = np.asarray(v, dtype=float)
    lim = np.asarray(lim, dtype=float)
    return lim * (2.0 * v - lim)


def ratio_interval_mover(v_b, lo_b, hi_b, v_c, lo_c, hi_c) -> tuple:
    """Newcombe/MOVER-R (Fieller closed form) band for R = theta_b/theta_c
    of two INDEPENDENT quantities, from each side's own CI endpoints.

    DIRECTIONAL recovery (Zou & Donner 2008; Newcombe 2010): the lower limit
    pairs (-b, +c) and the upper limit pairs (+b, -c) - two separate
    quadratic roots, so the band is genuinely asymmetric and never forces
    up > low:
        R_L = S(lo_b) / (A + sqrt(A^2 - S(lo_b)*S(hi_c)))
        R_U = (A + sqrt(A^2 - S(hi_b)*S(lo_c))) / S(lo_c)
    with A = v_b*v_c and S(x) = x*(2v - x) = v^2 - (v-x)^2 the squared
    signed z*sigma recovered from that side's endpoint.

    Edge behaviour falls out of the closed form - no log(), no [0,1]
    assumption (compare.py may call this for any paired metric):
      * v_b == 0 (k_b = 0, e.g. clean zero fake counts): S(lo_b) = 0 ->
        R_L = 0 exactly, R_U = hi_b / sqrt(S(lo_c)) - tighter than the
        Cartesian hi_b/lo_c and it widens correctly as the denominator
        interval approaches 0.
      * S(lo_c) <= 0 (denominator CI touches/crosses 0, e.g. k_c = 0):
        Fieller-UNBOUNDED interval -> NaN bounds; the ratio POINT stays
        finite whenever v_c != 0 (an unbounded CI is not a missing value).
      * k_b = 0 with tiny k_c (1..7 at 95 % CL, where hi_c > 2v_c makes
        S(hi_c) < 0): exact lower root 0.0, upper root still finite.
      * negative discriminants (float noise only) clamp to 0.
    Conservative like the Clopper-Pearson endpoints it is built from
    (MC-verified: ~98 % coverage; a non-directional scalar variant
    under-covered at 90.9 % near p ~ 1).
    """
    v_b = np.asarray(v_b, dtype=float)
    v_c = np.asarray(v_c, dtype=float)
    lo_b = np.asarray(lo_b, dtype=float)
    hi_b = np.asarray(hi_b, dtype=float)
    lo_c = np.asarray(lo_c, dtype=float)
    hi_c = np.asarray(hi_c, dtype=float)
    A = v_b * v_c
    S_lo_b, S_hi_b = _mover_sq(v_b, lo_b), _mover_sq(v_b, hi_b)
    S_lo_c, S_hi_c = _mover_sq(v_c, lo_c), _mover_sq(v_c, hi_c)
    with np.errstate(divide="ignore", invalid="ignore"):
        disc_lo = np.maximum(A * A - S_lo_b * S_hi_c, 0.0)
        disc_up = np.maximum(A * A - S_hi_b * S_lo_c, 0.0)
        den_lo = A + np.sqrt(disc_lo)
        # S(lo_b) = 0 with v_b >= 0 (CP k_b = 0, or any numerator CI
        # reaching 0): the quadratic S(hi_c)R^2 - 2AR + 0 = 0 has the EXACT
        # lower root 0 whatever the sign of S(hi_c) - small k_c (1..7 at
        # 95 % CL) has hi_c > 2v_c, i.e. S(hi_c) < 0, and dividing by it
        # would NaN a perfectly valid ratio of 0 (audit 6ddbc88c).
        r_low = np.where(
            (v_b >= 0) & (lo_b == 0), 0.0,
            np.where(den_lo > 0, S_lo_b / np.where(den_lo > 0, den_lo, 1.0),
                     (A - np.sqrt(disc_lo)) /
                     np.where(S_hi_c != 0, S_hi_c, np.nan)))
        r_up = (A + np.sqrt(disc_up)) / S_lo_c
        ratio = v_b / v_c
    # An UNBOUNDED/missing CI must not overwrite a finite point estimate
    # with NaN (Fieller: denominator interval crossing 0 leaves the ratio
    # point defined, the interval not).
    bad_ratio = ~(np.isfinite(ratio))
    bad_ci = bad_ratio | (S_lo_c <= 0) | ~np.isfinite(r_low) | ~np.isfinite(r_up)
    return (np.where(bad_ratio, np.nan, ratio),
            np.where(bad_ci, np.nan, r_low), np.where(bad_ci, np.nan, r_up))


def binomial_error(k: np.ndarray | int, n: np.ndarray | int) -> np.ndarray:
    """Conservative symmetric width of binomial_interval: max(value - lo,
    hi - value), the 95 % CL TEfficiency (Clopper-Pearson) half-span.

    Kept as the ``*_err`` convention for consumers that propagate a single
    symmetric number (compare.py, the ratio figures' pooled side errors);
    the metrics also publish the asymmetric pair as ``*_err_low``/
    ``*_err_up`` for plots. Never zero at k=0 or k=n; NaN where n == 0.
    """
    lo, hi = binomial_interval(k, n)
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = np.where(n > 0, np.clip(k / n, 0.0, 1.0), np.nan)
    return np.where(n > 0, np.maximum(p - lo, hi - p), np.nan)
