"""Asymetrie de T en interieur sous CSR, en fonction de N = rho 4 pi sigma_S^2 (r = 1/2, tau = 3).
Sous CSR et en interieur, la loi de T ne depend que de N (invariance d'echelle) : ce tableau se calcule
une seule fois, pour toutes les fenetres et toutes les intensites.
Usage : python3 skew_table.py --reps 400"""
import argparse, math
from multiprocessing import Pool
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
from sdgd_null import null_constants
from sdgd_multiscale import logV_at

R, TAU = 0.5, 3.0
NS = (40, 100)


def one(args):
    N, seed = args
    rng = np.random.default_rng(seed)
    rho = 4000.0
    sig = math.sqrt(N / (rho * 4 * math.pi))
    side = max(1.0, 14 * sig / R)
    n = rng.poisson(rho * side * side)
    pts = rng.random((n, 2)) * side
    tree = cKDTree(pts)
    m = TAU * sig / R
    x = m + (side - 2 * m) * rng.random((60, 2))
    K = null_constants(sig, sig / R, 2, TAU, n / side ** 2)
    T = (0.5 * (logV_at(pts, tree, x, sig / R) - logV_at(pts, tree, x, sig)) - K["z0"] - K["beta"]) / K["sZ"]
    return T


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=400); a = ap.parse_args()
    with Pool(4) as p:
        for N in NS:
            T = np.concatenate(p.map(one, [(N, 50000 + int(N) * 1000 + i) for i in range(a.reps)]))
            g = stats.skew(T)
            Tc = T - g / 6 * (T ** 2 - 1)
            print(f"N={N:4d} n={len(T)} et={T.std():.3f} asym={g:+.3f} asym*sqrt(N)={g*math.sqrt(N):.2f} "
                  f"P(T>3.5)={np.mean(T>3.5):.5f} P(T<-3.5)={np.mean(T<-3.5):.5f} (gauss {stats.norm.sf(3.5):.5f}) "
                  f"apres correction : P(T>3.5)={np.mean(Tc>3.5):.5f} P(T<-3.5)={np.mean(Tc<-3.5):.5f}", flush=True)


if __name__ == "__main__":
    main()
