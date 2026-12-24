"""Diagnostic : ou tombe le maximum de |T| sous CSR (echelle, distance au bord) et queue de T.
Usage : python3 diag_edge.py --reps 100 --nint 40 --nmin 30"""
import argparse, math
from multiprocessing import Pool
import numpy as np
from shapely.geometry import box
import ms_edge, sdgd_edge as E

W = box(0, 0, 1, 1)


def one(args):
    seed, nint, nmin = args
    rng = np.random.default_rng(seed)
    pts = rng.random((rng.poisson(3000), 2))
    rho = len(pts)
    sig = ms_edge.scale_range(W, rho, n_int=nint)
    out = ms_edge.run(pts, W, sigmas=sig, nmin=nmin)
    best = None
    allT_edge, allT_int = [], []
    for k, (s, G, T, a, _) in enumerate(out["res"]):
        d = np.minimum.reduce([G[:, 0], 1 - G[:, 0], G[:, 1], 1 - G[:, 1]])
        ok = np.isfinite(T)
        allT_edge.append(T[ok & (d < 2 * s)]); allT_int.append(T[ok & (d >= 6 * s)])
        if ok.any():
            i = np.nanargmax(np.abs(T))
            if best is None or abs(T[i]) > best[0]:
                best = (abs(T[i]), k, d[i] / s)
    return out["max_abs"], out["t_star"], best[1], best[2], np.concatenate(allT_edge), np.concatenate(allT_int)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=100)
    ap.add_argument("--nint", type=float, default=40)
    ap.add_argument("--nmin", type=float, default=30)
    ap.add_argument("--procs", type=int, default=2)
    a = ap.parse_args()
    with Pool(a.procs) as p:
        rows = p.map(one, [(9000 + i, a.nint, a.nmin) for i in range(a.reps)])
    m = np.array([r[0] for r in rows]); t = np.array([r[1] for r in rows])
    print(f"n_int={a.nint} n_min={a.nmin}: fausses alertes {np.mean(m > t):.3f}, seuil moyen {t.mean():.2f}")
    exc = [r for r in rows if r[0] > r[1]]
    print("depassements : (echelle, distance au bord / sigma)", [(r[2], round(r[3], 2)) for r in exc])
    Te = np.concatenate([r[4] for r in rows]); Ti = np.concatenate([r[5] for r in rows])
    for name, T in (("bord (<2 sigma)", Te), ("interieur (>6 sigma)", Ti)):
        print(f"{name}: n={len(T)} moy={T.mean():+.3f} et={T.std():.3f} asym={((T-T.mean())**3).mean()/T.std()**3:+.2f} "
              f"P(|T|>3)={np.mean(np.abs(T) > 3):.4f} (gauss 0.0027) P(|T|>4)={np.mean(np.abs(T) > 4):.5f} (gauss 0.00006)")


if __name__ == "__main__":
    main()
