"""Puissance du test SDGD inhomogene avec le maximum affine (peak_refine), memes motifs que sim_inhom.py.
Usage : python3 power_refine.py --reps 60 --procs 4"""
import argparse, time
from multiprocessing import Pool
import numpy as np
import ms_edge, sdgd_multiscale as ms, sdgd_count as C, sdgd_inhom as I, sim_inhom as S
from peak_refine import refined_max


def one(args):
    model, seed = args
    rng = np.random.default_rng(seed); pts = S.gen(model, rng)
    sig = ms_edge.scale_range(S.W, len(pts)); h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
    fn, *_ = S.fitted_lambda(pts, S.W, h, pad)
    res = I.fields_inhom(pts, S.W, sig, lam_raster=fn, Zfun=fn.Zfun)
    L0 = S.thr_from(res, sig, C.CX0, C.CS0, 0); L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0)
    m0, m2 = refined_max(res, 2), refined_max(res, 3)
    return (m0 > ms.threshold(L0, 0.05), m2 > ms.threshold(L2, 0.05),
            m0 > ms.threshold(L0, 0.025) or m2 > ms.threshold(L2, 0.025))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=60); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    models = ["spots:3:20:0.015", "spots:3:50:0.05", "spots:12:10:0.02"]
    with Pool(a.procs) as p:
        for mi, m in enumerate(models, start=1):
            t = time.time()
            R = np.array(p.map(one, [(m, 71000 + mi * 10000 + i) for i in range(a.reps)]), dtype=float)
            print(f"{m:18s} n={a.reps} | ordre0 {R[:,0].mean():.3f} ordre2 {R[:,1].mean():.3f} combine {R[:,2].mean():.3f} ({time.time()-t:.0f}s)", flush=True)
