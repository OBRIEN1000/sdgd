"""Puissance du test multi-echelle a l'ordre 0 (comptage), a l'ordre 2 (contraste de variance) et du
test combine (Bonferroni, alpha/2 chacun), memes alternatives que power_ms_edge.py.
Usage : python3 power_combo.py --reps 60 --null_reps 150 --procs 4"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
from shapely.geometry import box

import ms_edge
import sdgd_multiscale as ms
import sdgd_count as C
from power_ms_edge import gen

W = box(0, 0, 1, 1)


def thr(areas, sig, cx, cs, alpha):
    a = dict(zip(sig, areas))
    af = lambda s: float(np.interp(math.log(s), np.log(sig), areas))
    L = ms.lkc(af, lambda s: W.length, 4, sig[0], sig[-1], cx, cs, 0.0)
    return ms.threshold(L, alpha)


def one(args):
    model, seed = args
    rng = np.random.default_rng(seed)
    pts = gen(model, rng)
    rho = len(pts) / W.area
    sig = ms_edge.scale_range(W, rho)
    res = C.fields(pts, W, rho, sig)
    areas = [a for *_, a in res]
    m0 = max(np.nanmax(np.abs(T0)) for _, _, T0, _, _ in res)
    m2 = max(np.nanmax(np.abs(T2)) for _, _, _, T2, _ in res)
    t0_05 = thr(areas, sig, C.CX0, C.CS0, 0.05); t2_05 = thr(areas, sig, ms_edge.CX, ms_edge.CS, 0.05)
    t0_025 = thr(areas, sig, C.CX0, C.CS0, 0.025); t2_025 = thr(areas, sig, ms_edge.CX, ms_edge.CS, 0.025)
    return dict(o0=m0 > t0_05, o2=m2 > t2_05, comb=(m0 > t0_025) or (m2 > t2_025))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60); ap.add_argument("--null_reps", type=int, default=150)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    models = [("csr", a.null_reps), ("spots:3:20:0.015", a.reps), ("spots:3:50:0.05", a.reps),
              ("spots:12:10:0.02", a.reps)]
    with Pool(a.procs) as p:
        for mi, (m, n) in enumerate(models):
            t0 = time.time()
            rows = p.map(one, [(m, 31000 + mi * 10000 + i) for i in range(n)])
            f = lambda k: np.mean([r[k] for r in rows])
            print(f"{m:18s} n={n:3d} | ordre 0 (comptage) {f('o0'):.3f} | ordre 2 (contraste) {f('o2'):.3f} "
                  f"| combine {f('comb'):.3f} ({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
