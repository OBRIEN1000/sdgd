"""
Les cinq applications sous hypothese nulle inhomogene : intensite log-quadratique en coordonnees
(et, pour Barro Colorado, altitude et pente fournies avec le jeu), puis SDGD ordres 0 et 2 inhomogenes,
fonction K inhomogene (99 simulations du modele ajuste) et quadrats inhomogenes.
Usage : python3 -I apply_inhom.py <dossier des .rda> <figure.png>
"""
import json, math, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.interpolate import RegularGridInterpolator

import ms_edge
import sdgd_multiscale as ms
import sdgd_count as C
import sdgd_inhom as I
from peak_refine import refined_max
from apply_real import CASES, window_geom, marks_col
from apply_real2_en import FIG, lk
from load_data import load
from load_data import to_ppp
from sim_inhom import fitted_lambda, Kinhom_test, Kinhom_mad, sim_inhom_poisson, quadrat_inhom



def Kinhom_refit_p(pts, W, covs, rs, rng, nsim=99):
    """K inhomogene, intensite reajustee sur chaque motif simule (comme sur les donnees)."""
    x0, y0, x1, y1 = W.bounds
    hk = min(x1 - x0, y1 - y0) / 100
    def st(P):
        fn, lp, lr, _ = fitted_lambda(P, W, hk, 2 * hk, 2, covs)
        return Kinhom_mad(P, lp, W, rs), fn, float(lr.max())
    obs, fn, lmax = st(pts)
    sims = [st(sim_inhom_poisson(rng, fn, 1.05 * lmax, W))[0] for _ in range(nsim)]
    return (1 + sum(s >= obs for s in sims)) / (nsim + 1)

def im_fn(im):
    v = np.asarray(im["v"], float)
    itp = RegularGridInterpolator((np.asarray(im["xcol"], float), np.asarray(im["yrow"], float)), v.T,
                                  bounds_error=False, fill_value=None)
    return lambda X, Y: itp(np.stack([np.asarray(X).ravel(), np.asarray(Y).ravel()], -1)).reshape(np.shape(X))


def main():
    ddir, figp = sys.argv[1], sys.argv[2]
    cache, out, lines, figdata = {}, [], [], {}
    for key, fname, title, unit, filt in CASES:
        t0 = time.time()
        if fname not in cache:
            cache[fname] = load(f"{ddir}/{fname}.rda", fname)
        conv = cache[fname]
        p = to_ppp(conv[fname])
        pts = np.column_stack([p["x"], p["y"]])
        if filt is not None:
            mk = marks_col(p, None if filt[0] == "_" else filt[0])
            pts = pts[np.asarray(mk) == filt[1]]
        W = window_geom(p)
        rho = len(pts) / W.area
        sig = ms_edge.scale_range(W, rho)
        covs, model = None, "log-quadratique en coordonnees"
        if fname == "bei":
            ex = conv["bei.extra"]
            covs = [im_fn(ex["elev"]), im_fn(ex["grad"])]
            model = "log-quadratique + altitude + pente"
        h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
        lam_fn, lam_pts, lam_r, ras = fitted_lambda(pts, W, h, pad, 2, covs)
        res = I.fields_inhom(pts, W, sig, lam_raster=lam_fn, Zfun=lam_fn.Zfun)
        areas = [a for *_, a in res]
        L0 = lk(W, sig, areas, C.CX0, C.CS0); L2 = lk(W, sig, areas, ms_edge.CX, ms_edge.CS)
        t0s, t2s = ms.threshold(L0), ms.threshold(L2)
        mx0 = [float(np.nanmax(np.abs(a))) if len(a) else 0.0 for _, _, a, _, _ in res]
        mx2 = [float(np.nanmax(np.abs(b))) if len(b) else 0.0 for _, _, _, b, _ in res]
        r0, r2 = refined_max(res, 2), refined_max(res, 3)   # max affine (correction de grille)
        p0 = ms.p_value_max(r0, L0) if r0 > 1.5 else 1.0
        p2 = ms.p_value_max(r2, L2) if r2 > 1.5 else 1.0
        pc = min(1.0, 2 * min(p0, p2))
        k0, k2 = int(np.argmax(mx0)), int(np.argmax(mx2))
        rs = np.linspace(sig[0] / 2, min(W.bounds[2] - W.bounds[0], W.bounds[3] - W.bounds[1]) / 10, 10)
        rng = np.random.default_rng(1)
        Kp = Kinhom_refit_p(pts, W, covs, rs, rng, nsim=99)
        npar = 6 + (len(covs) if covs else 0)
        qp = quadrat_inhom(pts, lam_r, ras, W, npar=npar)
        per = [dict(sigma=float(s), f0pos=float(np.mean(A0 > t0s)), f0neg=float(np.mean(A0 < -t0s)),
                    f2pos=float(np.mean(A2 > t2s)), f2neg=float(np.mean(A2 < -t2s))) for (s, G, A0, A2, _) in res]
        rec = dict(key=key, model=model, n=int(len(pts)), t0=t0s, t2=t2s, max0=max(mx0), max2=max(mx2), rmax0=r0, rmax2=r2,
                   p0=p0, p2=p2, p_comb=pc, best0=float(sig[k0]), best2=float(sig[k2]), Kinhom_p=Kp, quadrat_p=qp,
                   per_scale=per)
        out.append(rec)
        line = (f"{key:22s} n={len(pts):5d} [{model}] | ordre0 max={max(mx0):.2f} affine={r0:.2f} seuil={t0s:.2f} p={p0:.2g} a {sig[k0]:.3g} "
                f"| ordre2 max={max(mx2):.2f} affine={r2:.2f} seuil={t2s:.2f} p={p2:.2g} a {sig[k2]:.3g} | combine p={pc:.2g} "
                f"| K inhom reajustee p={Kp:.2f} | quadrats inhom p={qp:.2g} ({time.time()-t0:.0f}s)")
        print(line, flush=True); lines.append(line)
        for d in per:
            lines.append(f"    sigma={d['sigma']:.3g}: ordre0 + {100*d['f0pos']:.1f} % / - {100*d['f0neg']:.1f} % ; "
                         f"ordre2 + {100*d['f2pos']:.1f} % / - {100*d['f2neg']:.1f} %")
        if key in FIG:
            figdata[key] = (W, pts, res[k0], res[k2], t0s, t2s)
    json.dump(out, open("results_inhom_real_en.json", "w"), indent=1)
    open("results_inhom_real_en.txt", "w").write("\n".join(lines) + "\n")
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
    for j, key in enumerate(FIG):
        W, pts, r0, r2, t0s, t2s = figdata[key]
        for i, (rr, idx, tt, lab) in enumerate(((r0, 2, t0s, "order 0"), (r2, 3, t2s, "order 2"))):
            ax = axes[i, j]; s, G = rr[0], rr[1]; T = rr[idx]
            for g in getattr(W, "geoms", [W]):
                xs, ys = g.exterior.xy; ax.plot(xs, ys, color="0.3", lw=0.8)
            ax.scatter(pts[:, 0], pts[:, 1], s=0.6, color="0.45", lw=0)
            sz = 6 if len(G) < 3000 else 3
            ax.scatter(G[T > tt, 0], G[T > tt, 1], s=sz, color="#c0392b", alpha=0.55, lw=0)
            ax.scatter(G[T < -tt, 0], G[T < -tt, 1], s=sz, color="#2e6fb5", alpha=0.55, lw=0)
            ax.set_title(f"{FIG[key]} : {lab}, inhomogeneous null\nσ = {s:.3g}, threshold {tt:.2f}", fontsize=9)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(figp, dpi=120)
    print("figure", figp)


if __name__ == "__main__":
    main()
