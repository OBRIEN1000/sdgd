"""Le test d'ordre 2 est-il prudent a cause de la grille discrete ?
Sous Poisson inhomogene (modele de sim_inhom), on compare le max |T| sur la grille standard
(pas 0.5 sigma, echelles espacees de log2/4) et sur une grille fine (pas 0.25 sigma, log2/8),
avec le meme seuil EC (qui ne depend que de la plage d'echelles). On mesure aussi la correlation
de T entre voisins de grille, a comparer a la rugosite c_x supposee.
Usage : python3 diag_grid.py --reps 120 --procs 3"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
import ms_edge, sdgd_multiscale as ms, sdgd_count as C, sdgd_inhom as I
import sim_inhom as S


def nbr_corr(G, T, d):
    # correlation entre points de grille distants de d (horizontalement)
    key = {(round(x / d * 2), round(y / d * 2)): t for (x, y), t in zip(G, T)}
    a, b = [], []
    for (i, j), t in key.items():
        u = key.get((i + 2, j))
        if u is not None:
            a.append(t); b.append(u)
    return np.corrcoef(a, b)[0, 1] if len(a) > 50 else np.nan


def one(seed):
    rng = np.random.default_rng(seed)
    pts = S.gen("null", rng)
    rho = len(pts)
    sig = ms_edge.scale_range(S.W, rho)
    sig_f = np.exp(np.linspace(math.log(sig[0]), math.log(sig[-1]), 2 * len(sig) - 1))
    h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
    lam_fn, *_ = S.fitted_lambda(pts, S.W, h, pad)
    out = {}
    for tag, sg, sp in (("std", sig, 0.5), ("fine", sig_f, 0.25)):
        res = I.fields_inhom(pts, S.W, sg, lam_raster=lam_fn, Zfun=lam_fn.Zfun, spacing=sp)
        out[tag + "0"] = max(np.nanmax(np.abs(a)) for _, _, a, _, _ in res)
        out[tag + "2"] = max(np.nanmax(np.abs(b)) for _, _, _, b, _ in res)
        if tag == "std":
            L0 = S.thr_from(res, sig, C.CX0, C.CS0, 0); L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0)
            out["t0"] = ms.threshold(L0, 0.05); out["t2"] = ms.threshold(L2, 0.05)
            s0, G, T0, T2, _ = res[0]
            d = 0.5 * s0
            out["c0"] = nbr_corr(G, T0, d); out["c2"] = nbr_corr(G, T2, d)
            # correlation entre echelles voisines au meme point
            s1, G1, T01, T21, _ = res[1]
            k0 = {(round(x, 9), round(y, 9)): (a, b) for (x, y), a, b in zip(G, T0, T2)}
            pr = [(k0[(round(x, 9), round(y, 9))], (a, b)) for (x, y), a, b in zip(G1, T01, T21)
                  if (round(x, 9), round(y, 9)) in k0]
            if len(pr) > 50:
                A = np.array([[p[0][0], p[1][0], p[0][1], p[1][1]] for p in pr])
                out["s0"] = np.corrcoef(A[:, 0], A[:, 1])[0, 1]; out["s2"] = np.corrcoef(A[:, 2], A[:, 3])[0, 1]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=120); ap.add_argument("--procs", type=int, default=3)
    a = ap.parse_args(); t = time.time()
    with Pool(a.procs) as p:
        rows = p.map(one, range(93000, 93000 + a.reps))
    g = lambda k: np.array([r.get(k, np.nan) for r in rows])
    for o in "02":
        rs = (g("std" + o) > g("t" + o)).mean(); rf = (g("fine" + o) > g("t" + o)).mean()
        print(f"ordre {o}: rejet grille standard {rs:.3f} | grille fine {rf:.3f} | seuil moyen {np.mean(g('t'+o)):.2f} "
              f"| max moyen {np.mean(g('std'+o)):.2f} -> {np.mean(g('fine'+o)):.2f} | corr voisins 0.5 sigma {np.nanmean(g('c'+o)):.3f} "
              f"| corr echelles voisines {np.nanmean(g('s'+o)):.3f}", flush=True)
    print(f"n={a.reps} ({time.time()-t:.0f}s)")
