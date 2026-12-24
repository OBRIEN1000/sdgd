"""Comparaison de SDGD avec (1) le balayage circulaire de Kulldorff (modele de Poisson conditionnel a n,
exces ET deficits, p-valeur par simulation) et (2) la p-valeur des maxima locaux discrets (DLM, Worsley 2005)
appliquee aux champs SDGD sur la grille, au lieu de la caracteristique d'Euler + max affine.
Deux cadres : CSR (motifs CSR, anneaux, filaments) et Poisson inhomogene (tendance log-quadratique estimee,
amas de sim_inhom.py). Usage : python3 scan_compare.py --procs 4"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
from scipy import stats
from scipy.spatial import cKDTree
import ms_edge, sdgd_multiscale as ms, sdgd_count as C, sdgd_inhom as I, sim_inhom as S
import order2_battery as B
from peak_refine import refined_max

W = S.W
GX = np.linspace(0.04, 0.96, 24)
CENT = np.array([(x, y) for x in GX for y in GX])
RADII = np.linspace(0.02, 0.2, 10)
REF = np.random.default_rng(12345).random((12000, 2))          # points de reference pour les aires / masses
REF_TREE = cKDTree(REF)
INS = [np.array(REF_TREE.query_ball_point(CENT, r, return_length=True)) for r in RADII]  # nb de points ref dans chaque cercle
from scipy import sparse
def _member(r):
    L = REF_TREE.query_ball_point(CENT, r)
    rows = np.repeat(np.arange(len(L)), [len(l) for l in L]); cols = np.concatenate([np.asarray(l, int) for l in L])
    return sparse.csr_matrix((np.ones(len(cols)), (rows, cols)), shape=(len(CENT), len(REF)))
MEMB = [_member(r) for r in RADII]


def llr(c, E, n):
    c = np.asarray(c, float); E = np.maximum(np.asarray(E, float), 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(c > 0, c * np.log(c / E), 0.0)
        b = np.where(n - c > 0, (n - c) * np.log((n - c) / (n - E)), 0.0)
    return np.nan_to_num(a + b)


def kulldorff_stat(pts, wref=None):
    """max sur centres x rayons du rapport de vraisemblance (bilateral). wref : poids lambda aux points ref."""
    n = len(pts); tree = cKDTree(pts); best = 0.0
    tot = len(REF) if wref is None else wref.sum()
    for r, ins in zip(RADII, INS):
        c = np.array(tree.query_ball_point(CENT, r, return_length=True))
        if wref is None:
            E = n * ins / tot
        else:
            E = n * (MEMB[list(RADII).index(r)] @ wref) / tot
        best = max(best, float(llr(c, E, n).max()))
    return best


def kulldorff_p(pts, rng, nsim, inhom):
    n = len(pts)
    if not inhom:
        obs = kulldorff_stat(pts)
        sims = [kulldorff_stat(rng.random((n, 2))) for _ in range(nsim)]
    else:
        def fit(P):
            fn, *_ = S.fitted_lambda(P, W, 0.01, 0.02)
            return fn
        fn = fit(pts); obs = kulldorff_stat(pts, fn(REF[:, 0], REF[:, 1]))
        lam_ref = fn(REF[:, 0], REF[:, 1]); lmax = lam_ref.max() * 1.1
        sims = []
        for _ in range(nsim):
            P = S.sim_inhom_poisson(rng, fn, lmax)
            P = P[rng.permutation(len(P))[:n]] if len(P) >= n else P      # n fixe (approx.)
            f2 = fit(P); sims.append(kulldorff_stat(P, f2(REF[:, 0], REF[:, 1])))
    return (1 + sum(s >= obs for s in sims)) / (nsim + 1)


# ---------- DLM (Worsley 2005) pour la grille espace-echelle ----------
ZG = np.linspace(2.0, 8.0, 241)


def _q2(rho1, z):
    """P(deux voisins opposes < z | T = z), voisins a correlation rho1, entre eux rho1^4 (noyau gaussien)."""
    s = math.sqrt(1 - rho1 ** 2); r = (rho1 ** 4 - rho1 ** 2) / (1 - rho1 ** 2)
    a = (z - rho1 * z) / s
    mvn = stats.multivariate_normal([0, 0], [[1, r], [r, 1]])
    return np.array([mvn.cdf([ai, ai]) for ai in a])


def _q1(rho1, z):
    return stats.norm.cdf((z - rho1 * z) / math.sqrt(1 - rho1 ** 2))


def dlm_threshold(res, cx, cs, alpha=0.05):
    sig = np.array([r[0] for r in res]); dens = np.zeros_like(ZG)
    cache = {}
    for k, (s, G, *_ ) in enumerate(res):
        if len(G) < 2:
            continue
        d = np.sort(cKDTree(G).query(G[:50], k=2)[0][:, 1])[len(G[:50]) // 2]
        rx = round(math.exp(-cx * (d / s) ** 2 / 2), 3)
        if rx not in cache:
            cache[rx] = _q2(rx, ZG) ** 2
        qs = np.ones_like(ZG)
        nb = []
        if k > 0: nb.append(math.log(s / sig[k - 1]))
        if k < len(sig) - 1: nb.append(math.log(sig[k + 1] / s))
        if len(nb) == 2:
            rs_ = round(math.exp(-cs * np.mean(nb) ** 2 / 2), 3)
            key = ("s2", rs_)
            if key not in cache: cache[key] = _q2(rs_, ZG)
            qs = cache[key]
        elif len(nb) == 1:
            rs_ = math.exp(-cs * nb[0] ** 2 / 2); qs = _q1(rs_, ZG)
        dens += len(G) * stats.norm.pdf(ZG) * cache[rx] * qs
    tail = 2 * np.concatenate([np.cumsum((dens[::-1][:-1] + dens[::-1][1:]) / 2 * (ZG[1] - ZG[0]))[::-1], [0.0]])
    i = np.searchsorted(-tail, -alpha)
    return float(ZG[min(i, len(ZG) - 1)])


def sdgd(pts, null):
    rho = len(pts); sig = ms_edge.scale_range(W, rho)
    h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
    if null == "csr":
        cst = lambda X, Y: np.full(np.shape(X), float(rho)); Z1 = lambda X, Y: np.ones(np.shape(X) + (1,))
        res = I.fields_inhom(pts, W, sig, lam_raster=cst, Zfun=Z1)
    else:
        fn, *_ = S.fitted_lambda(pts, W, h, pad)
        res = I.fields_inhom(pts, W, sig, lam_raster=fn, Zfun=fn.Zfun)
    L0 = S.thr_from(res, sig, C.CX0, C.CS0, 0); L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0)
    g0 = max(np.nanmax(np.abs(r[2])) for r in res if len(r[2])); g2 = max(np.nanmax(np.abs(r[3])) for r in res if len(r[3]))
    r0, r2 = refined_max(res, 2), refined_max(res, 3)
    d0, d2 = dlm_threshold(res, C.CX0, C.CS0), dlm_threshold(res, ms_edge.CX, ms_edge.CS)
    t = ms.threshold
    return [r0 > t(L0, .05), r2 > t(L2, .05), (r0 > t(L0, .025)) or (r2 > t(L2, .025)), g0 > d0, g2 > d2]


CSR_SCEN = {"CSR (taille)": B.SCEN["csr"],
            "4 anneaux R=0.05": lambda r: B.rearrange(r, B.csr(r), 4, 0.05, "ring"),
            "4 filaments R=0.06": lambda r: B.rearrange(r, B.csr(r), 4, 0.06, "line"),
            "3 amas de 50 pts, sd 0.05": lambda r: S.gen("spots:3:50:0.05", r) if False else
                np.vstack([B.csr(r)] + [c + 0.05 * r.standard_normal((r.poisson(50), 2)) for c in 0.15 + 0.7 * r.random((3, 2))]).clip(0, 1)}
INH_SCEN = {"tendance seule (taille)": "null", "tendance + 3 amas de 20, sd 0.015": "spots:3:20:0.015",
            "tendance + 3 amas de 50, sd 0.05": "spots:3:50:0.05", "tendance + 12 amas de 10, sd 0.02": "spots:12:10:0.02"}


def one(args):
    setting, name, seed, nsim = args
    rng = np.random.default_rng(seed)
    if setting == "csr":
        pts = CSR_SCEN[name](rng); out = sdgd(pts, "csr")
        out.append(kulldorff_p(pts, rng, nsim, False) <= 0.05)
    else:
        pts = S.gen(INH_SCEN[name], rng); out = sdgd(pts, "deg2")
        out.append(kulldorff_p(pts, rng, nsim, True) <= 0.05)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--null_reps", type=int, default=200); ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--setting", default="both")
    a = ap.parse_args()
    jobs = []
    if a.setting in ("both", "csr"):
        jobs += [("csr", n, 99) for n in CSR_SCEN]
    if a.setting in ("both", "inh"):
        jobs += [("inh", n, 49) for n in INH_SCEN]
    with Pool(a.procs) as p:
        for ji, (st, name, nsim) in enumerate(jobs):
            reps = a.null_reps if "taille" in name else a.reps
            t0 = time.time()
            R = np.array(p.map(one, [(st, name, 820000 + ji * 1000 + i, nsim) for i in range(reps)]), dtype=float).mean(0)
            print(f"[{st}] {name:36s} n={reps:3d} | SDGD EC+affine : o0 {R[0]:.3f} o2 {R[1]:.3f} comb {R[2]:.3f} "
                  f"| SDGD DLM : o0 {R[3]:.3f} o2 {R[4]:.3f} | Kulldorff {R[5]:.3f} ({time.time()-t0:.0f}s)", flush=True)
