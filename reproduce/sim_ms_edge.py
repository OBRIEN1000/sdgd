"""Validation du test multi-echelle corrige des bords : CSR sur une fenetre carree et sur un polygone
en L (non convexe). Proportion de motifs ou max|T| depasse le seuil EC (doit etre ~ 5 %).
Usage : python3 sim_ms_edge.py --reps 200 --procs 2"""
import argparse
import math
from multiprocessing import Pool

import numpy as np
from shapely.geometry import Polygon, box

import ms_edge
from competitors import csr_in

WINS = {"carre": box(0, 0, 1, 1),
        "L": Polygon([(0, 0), (1.2, 0), (1.2, 0.6), (0.6, 0.6), (0.6, 1.2), (0, 1.2)])}
RHO = 3000.0


def one(args):
    wname, seed = args
    rng = np.random.default_rng(seed)
    W = WINS[wname]
    pts = csr_in(W, rng.poisson(RHO * W.area), rng)
    out = ms_edge.run(pts, W)
    return out["max_abs"], out["t_star"], out["p_value"], len(out["sigmas"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=200)
    ap.add_argument("--procs", type=int, default=2)
    ap.add_argument("--win", default="all")
    a = ap.parse_args()
    with Pool(a.procs) as pool:
        for wi, w in enumerate(WINS):
            if a.win != "all" and w != a.win:
                continue
            rows = pool.map(one, [(w, 777000 + wi * 10000 + i) for i in range(a.reps)])
            m = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows]); p = np.array([r[2] for r in rows])
            rej = (m > t).mean(); se = 1.96 * math.sqrt(rej * (1 - rej) / len(rows))
            print(f"fenetre {w}: {len(rows)} motifs, {rows[0][3]} echelles, seuil EC moyen {t.mean():.2f}, "
                  f"fausses alertes {rej:.3f} (+/-{se:.3f}), p<0.01 : {(p < 0.01).mean():.3f}", flush=True)


if __name__ == "__main__":
    main()
