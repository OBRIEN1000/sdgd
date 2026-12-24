"""Controles finaux de taille avec le maximum affine (peak_refine) :
CSR sur le carre et sur la fenetre en L (champs homogenes), et Poisson inhomogene (champs inhomogenes) ;
ordres 0, 2 et test combine (Bonferroni 2,5 % + 2,5 %).
Usage : python3 size_final.py --reps 400 --procs 4"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
from shapely.geometry import Polygon, box
import ms_edge, sdgd_multiscale as ms, sdgd_count as C, sdgd_inhom as I, sim_inhom as S
from competitors import csr_in
from peak_refine import refined_max

WINS = {"carre": box(0, 0, 1, 1), "L": Polygon([(0, 0), (1.2, 0), (1.2, 0.6), (0.6, 0.6), (0.6, 1.2), (0, 1.2)])}


def one(args):
    cfg, seed = args
    rng = np.random.default_rng(seed)
    if cfg == "inhomogene":
        W = S.W; pts = S.gen("null", rng)
        sig = ms_edge.scale_range(W, len(pts)); h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
        fn, *_ = S.fitted_lambda(pts, W, h, pad)
        res = I.fields_inhom(pts, W, sig, lam_raster=fn, Zfun=fn.Zfun)
    else:
        W = WINS[cfg]; pts = csr_in(W, rng.poisson(3000.0 * W.area), rng)
        rho = len(pts) / W.area; sig = ms_edge.scale_range(W, rho)
        res = C.fields(pts, W, rho, sig)
    L0 = S.thr_from(res, sig, C.CX0, C.CS0, 0, W); L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0, W)
    g0 = max(np.nanmax(np.abs(r[2])) for r in res if len(r[2])); g2 = max(np.nanmax(np.abs(r[3])) for r in res if len(r[3]))
    r0, r2 = refined_max(res, 2), refined_max(res, 3)
    t = lambda L, a: ms.threshold(L, a)
    return (g0 > t(L0, .05), g2 > t(L2, .05), (g0 > t(L0, .025)) or (g2 > t(L2, .025)),
            r0 > t(L0, .05), r2 > t(L2, .05), (r0 > t(L0, .025)) or (r2 > t(L2, .025)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=400); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.procs) as p:
        for ci, cfg in enumerate(["carre", "L", "inhomogene"]):
            t0 = time.time()
            R = np.array(p.map(one, [(cfg, 501000 + ci * 10000 + i) for i in range(a.reps)]), dtype=float)
            m = R.mean(0); se = 1.96 * math.sqrt(0.05 * 0.95 / a.reps)
            print(f"{cfg:10s} n={a.reps} | grille : ordre0 {m[0]:.3f} ordre2 {m[1]:.3f} combine {m[2]:.3f} | "
                  f"max affine : ordre0 {m[3]:.3f} ordre2 {m[4]:.3f} combine {m[5]:.3f} | +/-{se:.3f} a 5 % ({time.time()-t0:.0f}s)", flush=True)
