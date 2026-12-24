"""Taille et puissance du test multi-echelle final (correction des bords + correction d'asymetrie),
compare a : la meme statistique a une seule echelle (plus petite ou plus grande, seuil EC 2D),
le test global de la fonction L (19 simulations, rejet si l'observe depasse les 19, alpha = 5 % exact),
le test des quadrats (8 x 8). Fenetre [0,1]^2, fond CSR ~ 3000 points.
Usage : python3 power_ms_edge.py --reps 100 --null_reps 200 --procs 4"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
from shapely.geometry import Polygon, box

import ms_edge
import sdgd_multiscale as ms
from competitors import L_mad, csr_in, quadrat_test

W = box(0, 0, 1, 1)
RHO = 3000.0


def gen(model, rng, Wg=W):
    if model == "csr":
        return csr_in(Wg, rng.poisson(RHO * Wg.area), rng)
    _, ncl, npt, sd = model.split(":")
    bg = rng.random((rng.poisson(RHO), 2))
    cents = 0.15 + 0.7 * rng.random((int(ncl), 2))
    cl = np.concatenate([c + float(sd) * rng.standard_normal((rng.poisson(int(npt)), 2)) for c in cents])
    P = np.vstack([bg, cl])
    return P[np.all((P >= 0) & (P <= 1), axis=1)]


def one(args):
    model, seed = args
    rng = np.random.default_rng(seed)
    pts = gen(model, rng)
    out = ms_edge.run(pts, W)
    ps = out["per_scale"]; sig = out["sigmas"]
    def single(k):
        s = sig[k]; lam = ms_edge.CX / s ** 2
        area = W.area
        L = [1.0, 0.5 * W.length * math.sqrt(lam), area * lam, 0.0]
        return ps[k]["max_abs"] > ms.threshold(L)
    rs = np.linspace(0.01, 0.2, 15)
    obs = L_mad(pts, W, rs)
    sims = [L_mad(rng.random((len(pts), 2)), W, rs) for _ in range(19)]
    return dict(ms=out["max_abs"] > out["t_star"], small=single(0), large=single(len(sig) - 1),
                L=obs > max(sims), q=quadrat_test(pts, W)[1] < 0.05, nsc=len(sig))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100); ap.add_argument("--null_reps", type=int, default=200)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    models = [("csr", a.null_reps), ("spots:3:20:0.015", a.reps), ("spots:3:50:0.05", a.reps),
              ("spots:12:10:0.02", a.reps), ("spots:1:150:0.08", a.reps)]
    with Pool(a.procs) as p:
        for mi, (m, n) in enumerate(models):
            t0 = time.time()
            rows = p.map(one, [(m, 31000 + mi * 10000 + i) for i in range(n)])
            f = lambda k: np.mean([r[k] for r in rows])
            se = 1.96 * math.sqrt(max(f('ms'), 0.01) * (1 - f('ms')) / n)
            print(f"{m:18s} n={n:3d} | multi-echelle {f('ms'):.3f} (+/-{se:.3f}) | petite echelle {f('small'):.3f} "
                  f"| grande echelle {f('large'):.3f} | L global {f('L'):.3f} | quadrats {f('q'):.3f} "
                  f"| {rows[0]['nsc']} echelles ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
