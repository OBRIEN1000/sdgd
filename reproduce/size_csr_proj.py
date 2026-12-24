"""Sous CSR, l'intensite est elle aussi estimee (rho = n/|W|) : on applique la meme correction de variance
que dans le cas inhomogene, avec le modele constant (intercept seul), via fields_inhom.
Taille avec max affine, carre et fenetre en L. Usage : python3 size_csr_proj.py --reps 300 --procs 4"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
import ms_edge, sdgd_multiscale as ms, sdgd_count as C, sdgd_inhom as I, sim_inhom as S
from competitors import csr_in
from peak_refine import refined_max
from size_final import WINS


def one(args):
    cfg, seed = args
    rng = np.random.default_rng(seed)
    W = WINS[cfg]; pts = csr_in(W, rng.poisson(3000.0 * W.area), rng)
    rho = len(pts) / W.area; sig = ms_edge.scale_range(W, rho)
    cst = lambda X, Y: np.full(np.shape(X), rho)
    Z1 = lambda X, Y: np.ones(np.shape(X) + (1,))
    res = I.fields_inhom(pts, W, sig, lam_raster=cst, Zfun=Z1)
    L0 = S.thr_from(res, sig, C.CX0, C.CS0, 0, W); L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0, W)
    r0, r2 = refined_max(res, 2), refined_max(res, 3)
    t = ms.threshold
    return r0 > t(L0, .05), r2 > t(L2, .05), (r0 > t(L0, .025)) or (r2 > t(L2, .025))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=300); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.procs) as p:
        for ci, cfg in enumerate(["carre", "L"]):
            t0 = time.time()
            R = np.array(p.map(one, [(cfg, 501000 + ci * 10000 + i) for i in range(a.reps)]), dtype=float)
            m = R.mean(0)
            print(f"CSR {cfg:6s} n={a.reps} | intensite constante estimee + correction de variance + max affine : "
                  f"ordre0 {m[0]:.3f} ordre2 {m[1]:.3f} combine {m[2]:.3f} ({time.time()-t0:.0f}s)", flush=True)
