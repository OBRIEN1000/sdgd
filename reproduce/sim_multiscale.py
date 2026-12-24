"""
Taille et puissance du test multi-echelle SDGD (calibration par caracteristique d'Euler), comparees a :
 - SDGD a une seule echelle (petite ou grande), seuil par caracteristique d'Euler 2D (carte),
 - test global de la fonction L (statistique MAD, enveloppe de 19 simulations CSR, alpha = 5 %),
 - test des quadrats (chi-deux, 8 x 8).
Fenetre [0, 2]^2, intensite ~ 2000 par unite d'aire.
Usage : python3 sim_multiscale.py --reps 100 --procs 4
"""
import argparse
import math
import time
from multiprocessing import Pool

import numpy as np
from scipy import stats
from scipy.spatial import cKDTree

import sdgd_multiscale as ms

SIDE, RHO, R, TAU = 2.0, 2000.0, 0.5, 3.0
K_ERO = TAU / R
CX, CS = 1.7431, 5.9945


def inside_rect(G, m):
    return np.all((G >= m) & (G <= SIDE - m), axis=1)


def geometry(sigmas):
    area = lambda s: max(SIDE - 2 * K_ERO * s, 0) ** 2
    per = lambda s: 4 * max(SIDE - 2 * K_ERO * s, 0)
    L = ms.lkc(area, per, 4, sigmas[0], sigmas[-1], CX, CS, K_ERO)
    return L


def ec2d_threshold(sig, alpha=0.05):
    side = SIDE - 2 * K_ERO * sig
    lam = CX / sig ** 2
    L = [1.0, 2 * side * math.sqrt(lam), side * side * lam, 0.0]
    return ms.threshold(L, alpha)


# ------------------------------------------------------------------ concurrents
def L_mad(pts, rs):
    n = len(pts); lam = n / SIDE ** 2
    tree = cKDTree(pts)
    stat = 0.0
    for r in rs:
        ok = np.all((pts > r) & (pts < SIDE - r), axis=1)
        if ok.sum() < 10:
            continue
        cnt = tree.query_ball_point(pts[ok], r, return_length=True) - 1
        K = cnt.mean() / lam
        stat = max(stat, abs(math.sqrt(K / math.pi) - r))
    return stat


def L_test(pts, rng, rs, nsim=19):
    obs = L_mad(pts, rs)
    sims = [L_mad(rng.random((len(pts), 2)) * SIDE, rs) for _ in range(nsim)]
    return obs > max(sims)


def quadrat_test(pts, k=8):
    H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=k, range=[[0, SIDE], [0, SIDE]])
    e = len(pts) / k ** 2
    chi = ((H - e) ** 2 / e).sum()
    return stats.chi2.sf(chi, k * k - 1) < 0.05


# ------------------------------------------------------------------ modeles
def gen(model, rng):
    area = SIDE ** 2
    if model == "csr":
        return rng.random((rng.poisson(RHO * area), 2)) * SIDE
    bg = rng.random((rng.poisson(RHO * area), 2)) * SIDE
    if model.startswith("spots"):
        _, ncl, npt, sd = model.split(":")
        ncl, npt, sd = int(ncl), int(npt), float(sd)
        cents = 0.5 + rng.random((ncl, 2)) * (SIDE - 1.0)
        cl = np.concatenate([c + sd * rng.standard_normal((rng.poisson(npt), 2)) for c in cents])
        pts = np.vstack([bg, cl])
        return pts[np.all((pts >= 0) & (pts <= SIDE), axis=1)]
    raise ValueError(model)


def one_rep(args):
    model, seed = args
    rng = np.random.default_rng(seed)
    pts = gen(model, rng)
    rho = len(pts) / SIDE ** 2
    sig_max = 0.12
    sigmas = ms.scale_grid(rho, sig_max, R)
    res = ms.field(pts, rho, sigmas, inside_rect, (0, SIDE, 0, SIDE), R, TAU, spacing=0.5)
    L = geometry(sigmas)
    t_ms = ms.threshold(L)
    maxes = [np.nanmax(np.abs(T)) if len(T) else 0.0 for _, _, T in res]
    m_all = max(maxes)
    out = dict(model=model, max_all=m_all, rej_ms=m_all > t_ms, t_ms=t_ms,
               rej_small=maxes[0] > ec2d_threshold(sigmas[0]),
               rej_large=maxes[-1] > ec2d_threshold(sigmas[-1]),
               rej_L=L_test(pts, rng, np.linspace(0.02, 0.3, 10)),
               rej_q=quadrat_test(pts), nscales=len(sigmas), sig0=sigmas[0], sig1=sigmas[-1],
               argscale=int(np.argmax(maxes)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--null_reps", type=int, default=300)
    ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2027)
    a = ap.parse_args()
    models = [("csr", a.null_reps), ("spots:3:25:0.03", a.reps), ("spots:3:60:0.08", a.reps),
              ("spots:10:15:0.04", a.reps)]
    with Pool(a.procs) as pool:
        for mi, (model, n) in enumerate(models):
            t0 = time.time()
            rows = pool.map(one_rep, [(model, a.seed * 1000 + mi * 100000 + i) for i in range(n)])
            f = lambda k: np.mean([r[k] for r in rows])
            se = lambda p: 1.96 * math.sqrt(p * (1 - p) / n)
            print(f"{model:18s} n={n:4d} | multi-echelle {f('rej_ms'):.3f} (+/-{se(f('rej_ms')):.3f}) "
                  f"| petite echelle {f('rej_small'):.3f} | grande echelle {f('rej_large'):.3f} "
                  f"| L global {f('rej_L'):.3f} | quadrats {f('rej_q'):.3f} "
                  f"| seuil EC {rows[0]['t_ms']:.2f}, {rows[0]['nscales']} echelles "
                  f"[{rows[0]['sig0']:.3f}, {rows[0]['sig1']:.3f}] ({time.time()-t0:.0f}s)", flush=True)
            np.save(f"sim_ms_{model.replace(':','_')}.npy", np.array([r['max_all'] for r in rows]))


if __name__ == "__main__":
    main()
