"""
Test global sur toute la carte : approximation par la caracteristique d'Euler
(Adler & Taylor ; Worsley) pour le champ T(x), d=2, CSR.

  P( max_x |T(x)| > t ) ~= 2 * [ (1-Phi(t)) + (P/2) sqrt(l2) e^{-t^2/2} / (2 pi)
                                 + A l2 t e^{-t^2/2} / (2 pi)^{3/2} ]
  A = aire, P = perimetre de la zone testee, l2 = Var(dT/dx_1).

l2 est estime par differences finies sur des paires de points tres proches.
Usage : python3 sdgd_global.py --reps 100 --seed 1   (sortie : max|T| par motif)
"""
import argparse
import math

import numpy as np
from scipy import optimize, stats
from scipy.spatial import cKDTree

from sdgd_null import local_logV, null_constants


def T_at(pts, tree, x, K, ss, sl, tau):
    lS = local_logV(pts, tree, x, ss, tau)
    lL = local_logV(pts, tree, x, sl, tau)
    return (0.5 * (lL - lS) - K["z0"] - K["beta"]) / K["sZ"]


def ec_two_sided(t, A, P, l2):
    e = math.exp(-t * t / 2)
    one = stats.norm.sf(t) + (P / 2) * math.sqrt(l2) * e / (2 * math.pi) \
        + A * l2 * t * e / (2 * math.pi) ** 1.5
    return 2 * one


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rho", type=float, default=10 ** 3.9)
    ap.add_argument("--step", type=float, default=0.0075)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    d, ss, sl, tau = 2, 0.03, 0.09, 3.0
    buf = tau * sl
    g = np.arange(buf, 1 - buf + 1e-9, a.step)
    grid = np.array([(u, v) for u in g for v in g])
    h = 0.001
    maxes, diffs = [], []
    for _ in range(a.reps):
        n = rng.poisson(a.rho)
        pts = rng.random((n, d))
        tree = cKDTree(pts)
        K = null_constants(ss, sl, d, tau, n)
        T = T_at(pts, tree, grid, K, ss, sl, tau)
        maxes.append(np.abs(T).max())
        x0 = buf + (1 - 2 * buf - h) * rng.random((40, d))
        x1 = x0.copy(); x1[:, 0] += h
        diffs.append((T_at(pts, tree, x1, K, ss, sl, tau) - T_at(pts, tree, x0, K, ss, sl, tau)) / h)
    np.savez(f"global_seed{a.seed}.npz", maxes=np.array(maxes), diffs=np.concatenate(diffs),
             side=1 - 2 * buf, rho=a.rho, step=a.step)
    print("done", a.seed, len(maxes))


if __name__ == "__main__":
    main()
