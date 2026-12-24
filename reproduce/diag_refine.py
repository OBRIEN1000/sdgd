"""Le max affine par paraboles rend-il son niveau au test ? Meme modele nul que diag_grid.py, grille standard.
Usage : python3 diag_refine.py --reps 200 --procs 4"""
import argparse, time
from multiprocessing import Pool
import numpy as np
import ms_edge, sdgd_multiscale as ms, sdgd_count as C, sdgd_inhom as I, sim_inhom as S
from peak_refine import refined_max


def one(seed):
    rng = np.random.default_rng(seed); pts = S.gen("null", rng)
    sig = ms_edge.scale_range(S.W, len(pts)); h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
    fn, *_ = S.fitted_lambda(pts, S.W, h, pad)
    res = I.fields_inhom(pts, S.W, sig, lam_raster=fn, Zfun=fn.Zfun)
    L0 = S.thr_from(res, sig, C.CX0, C.CS0, 0); L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0)
    t0, t2 = ms.threshold(L0, 0.05), ms.threshold(L2, 0.05)
    m0 = max(np.nanmax(np.abs(r[2])) for r in res); m2 = max(np.nanmax(np.abs(r[3])) for r in res)
    return m0 > t0, refined_max(res, 2) > t0, m2 > t2, refined_max(res, 3) > t2, m2, refined_max(res, 3)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=200); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args(); t = time.time()
    with Pool(a.procs) as p:
        R = np.array(p.map(one, range(93000, 93000 + a.reps)), dtype=float)
    print(f"ordre 0 : grille {R[:,0].mean():.3f} | affine {R[:,1].mean():.3f}")
    print(f"ordre 2 : grille {R[:,2].mean():.3f} | affine {R[:,3].mean():.3f} | max moyen {R[:,4].mean():.2f} -> {R[:,5].mean():.2f}")
    print(f"n={a.reps} ({time.time()-t:.0f}s)")
