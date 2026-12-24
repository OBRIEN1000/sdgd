"""Tests concurrents pour une fenetre quelconque : fonction L globale (MAD, enveloppe Monte Carlo,
correction par bordure) et quadrats (chi-deux, cellules ponderees par leur aire dans W)."""
import math

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
import shapely
from shapely.geometry import box


def csr_in(W, n, rng):
    x0, y0, x1, y1 = W.bounds
    out = []
    while sum(len(o) for o in out) < n:
        P = np.column_stack([rng.uniform(x0, x1, 2 * n), rng.uniform(y0, y1, 2 * n)])
        out.append(P[shapely.contains_xy(W, P[:, 0], P[:, 1])])
    return np.vstack(out)[:n]


def L_mad(pts, W, rs, dist_bd=None):
    n = len(pts); lam = n / W.area
    if dist_bd is None:
        dist_bd = shapely.distance(W.boundary, shapely.points(pts))
    tree = cKDTree(pts)
    stat = 0.0
    for r in rs:
        ok = dist_bd > r
        if ok.sum() < 10:
            continue
        cnt = tree.query_ball_point(pts[ok], r, return_length=True) - 1
        K = cnt.mean() / lam
        stat = max(stat, abs(math.sqrt(K / math.pi) - r))
    return stat


def L_test(pts, W, rs, nsim=99, seed=0):
    rng = np.random.default_rng(seed)
    obs = L_mad(pts, W, rs)
    sims = [L_mad(csr_in(W, len(pts), rng), W, rs) for _ in range(nsim)]
    p = (1 + sum(s >= obs for s in sims)) / (nsim + 1)
    return obs, p


def quadrat_test(pts, W, k=8, min_frac=0.5):
    x0, y0, x1, y1 = W.bounds
    xe = np.linspace(x0, x1, k + 1); ye = np.linspace(y0, y1, k + 1)
    H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=[xe, ye])
    A = np.array([[W.intersection(box(xe[i], ye[j], xe[i + 1], ye[j + 1])).area for j in range(k)] for i in range(k)])
    cell = (xe[1] - xe[0]) * (ye[1] - ye[0])
    keep = A >= min_frac * cell
    n = H[keep].sum(); e = n * A[keep] / A[keep].sum()
    chi = ((H[keep] - e) ** 2 / e).sum()
    return chi, stats.chi2.sf(chi, keep.sum() - 1)
