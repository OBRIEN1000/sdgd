"""
Taille et puissance sous une hypothese nulle inhomogene (Poisson log-quadratique, ~3000 points, carre unite).
Methodes : SDGD inhomogene (intensite log-quadratique estimee) ordres 0, 2 et combine ; SDGD sous CSR
(pour montrer l'echec) ; fonction K inhomogene globale (bordure, 19 simulations du modele ajuste) ;
quadrats 8 x 8 avec effectifs attendus du modele ajuste.
Usage : python3 sim_inhom.py --reps 60 --null_reps 150 --procs 4
"""
import argparse, math, time
from multiprocessing import Pool

import numpy as np
from scipy import stats
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree
from shapely.geometry import box
import shapely

import ms_edge
import sdgd_multiscale as ms
import sdgd_edge as E
import sdgd_count as C
import sdgd_inhom as I

W = box(0, 0, 1, 1)
NTOT = 3000.0


def eta(x, y):
    return 1.4 * x - 4.0 * (y - 0.5) ** 2


CONST = NTOT / np.mean(np.exp(eta(*np.random.default_rng(0).random((2, 400000)))))


def lam_true(x, y):
    return CONST * np.exp(eta(x, y))


def sim_inhom_poisson(rng, lam_fn, lam_max, Wg=W):
    x0, y0, x1, y1 = Wg.bounds
    n = rng.poisson(lam_max * (x1 - x0) * (y1 - y0))
    P = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
    keep = rng.random(n) < lam_fn(P[:, 0], P[:, 1]) / lam_max
    P = P[keep]
    return P[shapely.contains_xy(Wg, P[:, 0], P[:, 1])]


def gen(model, rng):
    pts = sim_inhom_poisson(rng, lam_true, CONST * math.exp(1.4))
    if model == "null":
        return pts
    _, ncl, npt, sd = model.split(":")
    cents = 0.15 + 0.7 * rng.random((int(ncl), 2))
    cl = np.concatenate([c + float(sd) * rng.standard_normal((rng.poisson(int(npt)), 2)) for c in cents])
    P = np.vstack([pts, cl])
    return P[np.all((P >= 0) & (P <= 1), axis=1)]


def thr_from(res, sig, cx, cs, alpha, Wg=W):
    areas = [a for *_, a in res]
    if len(sig) == 1:
        lam = cx / sig[0] ** 2
        L = [1.0, 0.5 * Wg.length * math.sqrt(lam), areas[0] * lam, 0.0]
    else:
        af = lambda s: float(np.interp(math.log(s), np.log(sig), areas))
        L = ms.lkc(af, lambda s: Wg.length, ms_edge.ncorner_eff(Wg), sig[0], sig[-1], cx, cs, 0.0)
    return L


def fitted_lambda(pts, Wg, h, pad, degree=2, covs=None):
    ras = E.Raster(Wg, h, pad)
    cr = cp = None
    if covs is not None:
        cr = [f(ras.X, ras.Y) for f in covs]; cp = [f(pts[:, 0], pts[:, 1]) for f in covs]
    lam, lam_pts, th = I.fit_loglinear(pts, Wg, ras, degree, cr, cp)
    itp = RegularGridInterpolator((ras.xs, ras.ys), lam, bounds_error=False, fill_value=0.0)
    fn = lambda X, Y: itp(np.stack([np.asarray(X).ravel(), np.asarray(Y).ravel()], -1)).reshape(np.shape(X))
    Zfun = lambda X, Y: I.design(X, Y, Wg.bounds, degree, None if covs is None else [f(X, Y) for f in covs])
    fn.Zfun = Zfun
    return fn, lam_pts, lam, ras


def Kinhom_mad(pts, lam_pts, Wg, rs):
    dist_bd = shapely.distance(Wg.boundary, shapely.points(pts))
    tree = cKDTree(pts)
    M = tree.sparse_distance_matrix(tree, max(rs), output_type="coo_matrix")
    i, j, d = M.row, M.col, M.data
    off = i != j
    i, j, d = i[off], j[off], d[off]
    wgt = 1.0 / (lam_pts[i] * lam_pts[j])
    stat = 0.0
    for r in rs:
        ok = dist_bd > r
        if ok.sum() < 10:
            continue
        sel = ok[i] & (d < r)
        K = wgt[sel].sum() / (1.0 / lam_pts[ok]).sum()
        stat = max(stat, abs(math.sqrt(max(K, 0) / math.pi) - r))
    return stat


def Kinhom_test(pts, lam_pts, lam_fn, lam_max, Wg, rs, rng, nsim=19, p_value=False):
    obs = Kinhom_mad(pts, lam_pts, Wg, rs)
    sims = []
    for _ in range(nsim):
        P = sim_inhom_poisson(rng, lam_fn, lam_max, Wg)
        sims.append(Kinhom_mad(P, lam_fn(P[:, 0], P[:, 1]), Wg, rs))
    if p_value:
        return (1 + sum(s >= obs for s in sims)) / (nsim + 1)
    return obs > max(sims)


def quadrat_inhom(pts, lam, ras, Wg, k=8, npar=6):
    x0, y0, x1, y1 = Wg.bounds
    xe = np.linspace(x0, x1, k + 1); ye = np.linspace(y0, y1, k + 1)
    H, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=[xe, ye])
    ix = np.clip(np.searchsorted(xe, ras.X, side="right") - 1, 0, k - 1)
    iy = np.clip(np.searchsorted(ye, ras.Y, side="right") - 1, 0, k - 1)
    Ecell = np.zeros((k, k)); np.add.at(Ecell, (ix, iy), lam * ras.h ** 2)
    keep = Ecell > 5
    chi = ((H[keep] - Ecell[keep]) ** 2 / Ecell[keep]).sum()
    return stats.chi2.sf(chi, keep.sum() - 1 - npar)


def one(args):
    model, seed = args
    rng = np.random.default_rng(seed)
    pts = gen(model, rng)
    rho = len(pts) / W.area
    sig = ms_edge.scale_range(W, rho)
    h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
    lam_fn, lam_pts, lam_r, ras = fitted_lambda(pts, W, h, pad)
    resI = I.fields_inhom(pts, W, sig, lam_raster=lam_fn, Zfun=lam_fn.Zfun)
    resH = C.fields(pts, W, rho, sig)
    out = {}
    for tag, res in (("inh", resI), ("csr", resH)):
        m0 = max(np.nanmax(np.abs(a)) for _, _, a, _, _ in res)
        m2 = max(np.nanmax(np.abs(b)) for _, _, _, b, _ in res)
        L0 = thr_from(res, sig, C.CX0, C.CS0, 0); L2 = thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0)
        out[tag + "0"] = m0 > ms.threshold(L0, 0.05)
        out[tag + "2"] = m2 > ms.threshold(L2, 0.05)
        out[tag + "c"] = (m0 > ms.threshold(L0, 0.025)) or (m2 > ms.threshold(L2, 0.025))
    rs = np.linspace(0.01, 0.15, 8)
    out["K"] = Kinhom_test(pts, lam_pts, lam_fn, float(lam_r.max()) * 1.05, W, rs, rng)
    out["q"] = quadrat_inhom(pts, lam_r, ras, W) < 0.05
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=60); ap.add_argument("--null_reps", type=int, default=150)
    ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    models = [("null", a.null_reps), ("spots:3:20:0.015", a.reps), ("spots:3:50:0.05", a.reps),
              ("spots:12:10:0.02", a.reps)]
    with Pool(a.procs) as p:
        for mi, (m, n) in enumerate(models):
            t0 = time.time()
            rows = p.map(one, [(m, 71000 + mi * 10000 + i) for i in range(n)])
            f = lambda k: np.mean([r[k] for r in rows])
            print(f"{m:18s} n={n:3d} | INHOMOGENE ordre0 {f('inh0'):.3f} ordre2 {f('inh2'):.3f} combine {f('inhc'):.3f} "
                  f"| CSR ordre0 {f('csr0'):.3f} ordre2 {f('csr2'):.3f} | K inhom {f('K'):.3f} | quadrats inhom {f('q'):.3f} "
                  f"({time.time()-t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
