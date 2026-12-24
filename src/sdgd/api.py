"""Public interface of the SDGD package.

The main entry point is :func:`sdgd_test`, which applies the simulation-free
multi-scale local test of Kabanga Ntolo and Mwanza Lubukayi (SDGD II) to a
planar point pattern observed in a window W.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import shapely
from scipy.interpolate import RegularGridInterpolator
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry

from ._core import ms_edge, sdgd_count as C, sdgd_edge as E, sdgd_inhom as I, sdgd_multiscale as ms
from ._core.peak_refine import refined_max

__all__ = ["sdgd_test", "SDGDResult", "simulate_poisson", "scale_range", "metric_constants"]

#: Metric constants (c_x, c_s) of the two fields, for r = 1/2 (Proposition 4).
METRIC = {0: (0.5, 1.0), 2: (ms_edge.CX, ms_edge.CS)}


def metric_constants(order: int):
    """Return (c_x, c_s), the constants of the induced metric of the order-0 or order-2 field (r = 1/2)."""
    return METRIC[order]


def _as_window(window, pts) -> BaseGeometry:
    if window is None:
        x0, y0 = pts.min(0); x1, y1 = pts.max(0)
        return box(x0, y0, x1, y1)
    if isinstance(window, BaseGeometry):
        return window
    w = np.asarray(window, dtype=float)
    if w.shape == (4,):
        return box(*w)
    if w.ndim == 2 and w.shape[1] == 2:
        return Polygon(w)
    raise ValueError("window must be a shapely geometry, a bounding box (xmin, ymin, xmax, ymax) "
                     "or an (n, 2) array of polygon vertices")


def scale_range(window, intensity: float, r: float = 0.5, n_min: float = 40.0, frac: float = 10.0):
    """Default scales: from the scale holding ``n_min`` effective points to 1/``frac`` of the smallest
    side of the bounding box, spaced by log(2)/4."""
    return ms_edge.scale_range(window, intensity, r, n_min, frac)


def simulate_poisson(window, intensity, rng=None) -> np.ndarray:
    """Simulate a Poisson process in ``window``. ``intensity`` is a number (homogeneous case) or a
    function ``f(x, y)`` bounded by ``intensity.max`` (attribute) for thinning."""
    rng = np.random.default_rng(rng)
    if window is None:
        raise ValueError("a window is required")
    W = _as_window(window, None)
    x0, y0, x1, y1 = W.bounds
    lam_max = getattr(intensity, "max", intensity) if callable(intensity) else float(intensity)
    n = rng.poisson(lam_max * (x1 - x0) * (y1 - y0))
    P = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    P = P[shapely.contains_xy(W, P[:, 0], P[:, 1])]
    if callable(intensity):
        P = P[rng.uniform(0, lam_max, len(P)) < intensity(P[:, 0], P[:, 1])]
    return P


@dataclass
class SDGDResult:
    """Result of :func:`sdgd_test`.

    Attributes
    ----------
    p_value : dict
        Family-wise p-values over all positions and scales: ``"order0"`` (weighted count),
        ``"order2"`` (two-scale dispersion contrast) and ``"combined"`` (Bonferroni over the two).
    max_stat : dict
        Maximum of |T| over positions and scales, after the parabolic refinement (Lemma 8).
    threshold : dict
        Simultaneous threshold t_alpha of each field at level ``alpha``.
    lkc : dict
        Intrinsic volumes (Lipschitz-Killing curvatures) L0..L3 of the parameter space.
    sigmas : ndarray
        Scales tested.
    fields : list of dict
        One entry per scale: ``sigma``, ``grid`` (m, 2), ``T0`` and ``T2`` (m,).
    """
    p_value: dict
    max_stat: dict
    threshold: dict
    lkc: dict
    sigmas: np.ndarray
    fields: list
    alpha: float
    null: str
    n_points: int
    theta: Optional[np.ndarray] = None
    window: Optional[BaseGeometry] = field(default=None, repr=False)

    def exceedances(self, order: int = 0, alpha: Optional[float] = None):
        """Grid points where |T| exceeds the simultaneous threshold, as a list of dicts
        (sigma, x, y, T). Positive T: excess (order 0) or concentration (order 2); negative T:
        deficit (order 0) or hollow (order 2). The family-wise error over all listed points is
        controlled at level ``alpha``."""
        L = self.lkc[order]
        t = ms.threshold(L, alpha if alpha is not None else self.alpha)
        key = "T0" if order == 0 else "T2"
        out = []
        for f in self.fields:
            T = f[key]
            if len(T) == 0:
                continue
            idx = np.where(np.abs(T) > t)[0]
            out += [dict(sigma=f["sigma"], x=float(f["grid"][i, 0]), y=float(f["grid"][i, 1]), T=float(T[i]))
                    for i in idx]
        return out

    def summary(self) -> str:
        lines = [f"SDGD multi-scale local test ({self.null} null, {self.n_points} points, "
                 f"{len(self.sigmas)} scales from {self.sigmas[0]:.4g} to {self.sigmas[-1]:.4g})"]
        for k, name in ((0, "order 0 (weighted count)"), (2, "order 2 (dispersion contrast)")):
            key = f"order{k}"
            lines.append(f"  {name:32s} max |T| = {self.max_stat[key]:6.3f}   threshold({self.alpha:g}) = "
                         f"{self.threshold[key]:6.3f}   p = {self.p_value[key]:.3g}")
        lines.append(f"  {'combined (Bonferroni)':32s} p = {self.p_value['combined']:.3g}")
        return "\n".join(lines)

    def __str__(self):
        return self.summary()


def _lkc(res, sig, cx, cs, W):
    areas = [a for *_, a in res]
    if len(sig) == 1:
        lam = cx / sig[0] ** 2
        return [1.0, 0.5 * W.length * math.sqrt(lam), areas[0] * lam, 0.0]
    af = lambda s: float(np.interp(math.log(s), np.log(sig), areas))
    return ms.lkc(af, lambda s: W.length, ms_edge.ncorner_eff(W), sig[0], sig[-1], cx, cs, 0.0)


def sdgd_test(points, window=None, null: str = "csr", degree: int = 2,
              covariates: Optional[Sequence[Callable]] = None, sigmas=None, alpha: float = 0.05,
              r: float = 0.5, tau: float = 3.0, refine: bool = True) -> SDGDResult:
    """Simulation-free multi-scale local test for a planar point pattern.

    Parameters
    ----------
    points : array_like, shape (n, 2)
        Point coordinates.
    window : shapely geometry, (xmin, ymin, xmax, ymax), (k, 2) vertices, or None
        Observation window W. ``None`` uses the bounding box of the points (not recommended).
    null : {"csr", "inhom"}
        Null hypothesis: homogeneous Poisson ("csr") or inhomogeneous Poisson with a log-linear
        intensity fitted by maximum likelihood ("inhom").
    degree : int
        Degree of the polynomial trend in the coordinates for ``null="inhom"`` (0, 1 or 2).
    covariates : sequence of callables f(x, y), optional
        Extra spatial covariates of the log-linear intensity (``null="inhom"`` only).
    sigmas : array_like, optional
        Scales to test. By default :func:`scale_range`.
    alpha : float
        Level used for the reported thresholds and :meth:`SDGDResult.exceedances`.
    r : float
        Ratio of the two scales of the order-2 contrast. Only r = 1/2 has tabulated metric constants.
    tau : float
        Kernel truncation radius, in units of sigma.
    refine : bool
        Apply the parabolic refinement of the grid maximum (Lemma 8 / Proposition 14).

    Returns
    -------
    SDGDResult
    """
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError("points must be an (n, 2) array")
    if abs(r - 0.5) > 1e-12:
        raise NotImplementedError("metric constants are tabulated for r = 1/2 only")
    W = _as_window(window, pts)
    inside = shapely.contains_xy(W, pts[:, 0], pts[:, 1])
    pts = pts[inside]
    n = len(pts)
    if n < 50:
        raise ValueError(f"only {n} points inside the window; the method needs at least about 50")
    theta = None
    if null == "csr":
        rho = n / W.area
        sig = np.asarray(sigmas, float) if sigmas is not None else ms_edge.scale_range(W, rho, r)
        res = C.fields(pts, W, rho, sig, r=r, tau=tau)
    elif null == "inhom":
        sig = np.asarray(sigmas, float) if sigmas is not None else ms_edge.scale_range(W, n / W.area, r)
        h = 0.25 * sig[0]; pad = tau * sig[-1] / r + 2 * h
        ras = E.Raster(W, h, pad)
        cr = cp = None
        if covariates is not None:
            cr = [f(ras.X, ras.Y) for f in covariates]; cp = [f(pts[:, 0], pts[:, 1]) for f in covariates]
        lam, _, theta = I.fit_loglinear(pts, W, ras, degree, cr, cp)
        itp = RegularGridInterpolator((ras.xs, ras.ys), lam, bounds_error=False, fill_value=0.0)
        fn = lambda X, Y: itp(np.stack([np.asarray(X).ravel(), np.asarray(Y).ravel()], -1)).reshape(np.shape(X))
        Zfun = lambda X, Y: I.design(X, Y, W.bounds, degree, None if covariates is None else [f(X, Y) for f in covariates])
        res = I.fields_inhom(pts, W, sig, lam_raster=fn, r=r, tau=tau, Zfun=Zfun)
    else:
        raise ValueError('null must be "csr" or "inhom"')
    L = {k: _lkc(res, sig, *METRIC[k], W) for k in (0, 2)}
    mx, thr, pv = {}, {}, {}
    for k, idx in ((0, 2), (2, 3)):
        vals = [np.nanmax(np.abs(rr[idx])) for rr in res if len(rr[idx])]
        m = float(max(vals)) if vals else 0.0
        if refine and vals:
            m = float(max(m, refined_max(res, idx)))
        key = f"order{k}"
        mx[key] = m
        thr[key] = float(ms.threshold(L[k], alpha))
        pv[key] = float(ms.p_value_max(m, L[k])) if m > 1.5 else 1.0
    pv["combined"] = min(1.0, 2 * min(pv["order0"], pv["order2"]))
    flds = [dict(sigma=float(s), grid=G, T0=T0, T2=T2) for (s, G, T0, T2, _) in res]
    return SDGDResult(p_value=pv, max_stat=mx, threshold=thr, lkc=L, sigmas=sig, fields=flds,
                      alpha=alpha, null=null, n_points=n, theta=theta, window=W)
