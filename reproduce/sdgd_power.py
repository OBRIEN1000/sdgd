"""
Essai de puissance du test ponctuel T (loi nulle asymptotique) sur quelques alternatives.
Evaluation aux points de donnees, point evalue retire, zone interieure, d=2.
Usage : python3 sdgd_power.py --reps 150 --seed 7
"""
import argparse
import math

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

from sdgd_null import local_logV, null_constants

SS, SL, TAU, D = 0.03, 0.09, 3.0, 2


def csr(rng, rho=5000):
    return rng.random((rng.poisson(rho), 2))


def thomas(rng, kappa, mu, sc):
    par = rng.random((rng.poisson(kappa * 1.4), 2)) * 1.2 - 0.1  # parents sur fenetre elargie
    kids = [p + sc * rng.standard_normal((rng.poisson(mu), 2)) for p in par]
    pts = np.concatenate(kids) if kids else np.empty((0, 2))
    return pts[np.all((pts >= 0) & (pts <= 1), axis=1)]


def matern2(rng, rho0, r):
    pts = rng.random((rng.poisson(rho0), 2))
    marks = rng.random(len(pts))
    tree = cKDTree(pts)
    keep = np.ones(len(pts), bool)
    for i, nb in enumerate(tree.query_ball_point(pts, r)):
        nb = [j for j in nb if j != i]
        if nb and marks[nb].min() < marks[i]:
            keep[i] = False
    return pts[keep]


def inhom(rng, lam_fun, lam_max):
    pts = rng.random((rng.poisson(lam_max), 2))
    return pts[rng.random(len(pts)) < lam_fun(pts) / lam_max]


def power(gen, rng, reps, n_eval=25):
    buf = TAU * SL
    T_all = []
    for _ in range(reps):
        pts = gen(rng)
        n = len(pts)
        tree = cKDTree(pts)
        K = null_constants(SS, SL, D, TAU, n)
        inside = np.where(np.all((pts > buf) & (pts < 1 - buf), axis=1))[0]
        pick = rng.choice(inside, size=min(n_eval, len(inside)), replace=False)
        x = pts[pick]
        lS = local_logV(pts, tree, x, SS, TAU, True, pick)
        lL = local_logV(pts, tree, x, SL, TAU, True, pick)
        T_all.append((0.5 * (lL - lS) - K["z0"] - K["beta"]) / K["sZ"])
    T = np.concatenate(T_all)
    return (2 * stats.norm.sf(np.abs(T)) < 0.05).mean(), np.median(T)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    alts = {
        "CSR (controle)": lambda r: csr(r),
        "Thomas fort (50 amas x 100, sd 0.02)": lambda r: thomas(r, 50, 100, 0.02),
        "Thomas faible (500 amas x 10, sd 0.03)": lambda r: thomas(r, 500, 10, 0.03),
        "Thomas grande echelle (100 amas x 50, sd 0.06)": lambda r: thomas(r, 100, 50, 0.06),
        "Matern II, inhibition r=0.008": lambda r: matern2(r, 9000, 0.008),
        "Gradient log-lineaire exp(2x)": lambda r: inhom(r, lambda p: 1700 * np.exp(2 * p[:, 0]), 1700 * math.e ** 2),
        "Bosse gaussienne large (sd 0.15)": lambda r: inhom(
            r, lambda p: 2500 + 6000 * np.exp(-((p - 0.5) ** 2).sum(1) / (2 * 0.15 ** 2)), 8500),
    }
    for name, g in alts.items():
        pw, med = power(g, rng, a.reps)
        print(f"{name:48s} rejet 5% = {pw:.3f}   mediane T = {med:+.2f}")


if __name__ == "__main__":
    main()
