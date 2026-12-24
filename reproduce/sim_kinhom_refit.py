"""Comparaison plus juste avec la fonction K inhomogene : l'intensite est reajustee sur chaque motif simule
(comme sur les donnees), ce qui rend au test son niveau nominal (Baddeley et al. 2000 ; envelope(..., simulate=)
avec reajustement). Memes motifs que sim_inhom.py (memes graines).
Usage : python3 sim_kinhom_refit.py --reps 60 --null_reps 100 --nsim 19 --procs 4"""
import argparse, time
from multiprocessing import Pool
import numpy as np
import sim_inhom as S


def stat_refit(P, h, pad):
    fn, lam_pts, lam_r, ras = S.fitted_lambda(P, S.W, h, pad)
    return S.Kinhom_mad(P, lam_pts, S.W, RS), fn, float(lam_r.max())


RS = np.linspace(0.01, 0.15, 8)


def one(args):
    model, seed, nsim = args
    rng = np.random.default_rng(seed)
    pts = S.gen(model, rng)
    h, pad = 0.01, 0.02
    obs, fn, lmax = stat_refit(pts, h, pad)
    sims = [stat_refit(S.sim_inhom_poisson(rng, fn, 1.05 * lmax), h, pad)[0] for _ in range(nsim)]
    return obs > max(sims), (1 + sum(s >= obs for s in sims)) / (nsim + 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60); ap.add_argument("--null_reps", type=int, default=100)
    ap.add_argument("--nsim", type=int, default=19); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    models = [("null", a.null_reps), ("spots:3:20:0.015", a.reps), ("spots:3:50:0.05", a.reps), ("spots:12:10:0.02", a.reps)]
    with Pool(a.procs) as p:
        for mi, (m, n) in enumerate(models):
            t0 = time.time()
            rows = p.map(one, [(m, 71000 + mi * 10000 + i, a.nsim) for i in range(n)])
            print(f"{m:18s} n={n:3d} | K inhomogene reajustee ({a.nsim} sim.) rejet {np.mean([r[0] for r in rows]):.3f} "
                  f"| p moyen {np.mean([r[1] for r in rows]):.2f} ({time.time()-t0:.0f}s)", flush=True)
