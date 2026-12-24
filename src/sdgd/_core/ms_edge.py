"""
Test multi-echelle corrige des bords : champ T(x, s) sur une fenetre quelconque, seuil par
caracteristique d'Euler (volumes intrinseques de la zone testee x echelles), p-valeur sans simulation.
"""
import math

import numpy as np
from scipy import stats

from . import sdgd_multiscale as ms
from . import sdgd_edge as E

CX, CS = 1.7431, 5.9945   # r = 1/2, noyau gaussien (voir sdgd_multiscale.metric_constants)


def ncorner_eff(W):
    """4 x (somme des angles de rotation exterieurs)/(2 pi) = 4 x (composantes - trous)."""
    geoms = getattr(W, "geoms", [W])
    return 4 * sum(1 - len(g.interiors) for g in geoms)


def scale_range(W, rho, r=0.5, n_int=40.0, frac=10.0, step=math.log(2) / 4):
    sig0 = math.sqrt(n_int / (rho * 4 * math.pi))
    x0, y0, x1, y1 = W.bounds
    sig_max = min(x1 - x0, y1 - y0) / frac
    n = int(math.floor(math.log(sig_max / sig0) / step)) + 1 if sig_max > sig0 else 1
    return sig0 * np.exp(step * np.arange(n))


def run(pts, W, sigmas=None, r=0.5, tau=3.0, nmin=30.0, spacing=0.5, alpha=0.05):
    rho = len(pts) / W.area
    if sigmas is None:
        sigmas = scale_range(W, rho, r)
    res = E.field_edge(pts, W, rho, sigmas, r, tau, nmin, spacing)
    areas = {s: a for s, _, _, a, _ in res}
    area_fn = lambda s: float(np.interp(math.log(s), np.log(sigmas), [areas[v] for v in sigmas]))
    perim_fn = lambda s: W.length
    if len(sigmas) > 1:
        L = ms.lkc(area_fn, perim_fn, ncorner_eff(W), sigmas[0], sigmas[-1], CX, CS, 0.0)
    else:
        s = sigmas[0]; lam = CX / s ** 2
        L = [1.0, 0.5 * W.length * math.sqrt(lam), areas[s] * lam, 0.0]
    t_star = ms.threshold(L, alpha)
    maxes = np.array([np.nanmax(np.abs(T)) if len(T) else 0.0 for _, _, T, _, _ in res])
    mmax = float(maxes.max())
    p = ms.p_value_max(mmax, L) if mmax > 1.5 else 1.0
    per_scale = []
    for (s, G, T, a, _) in res:
        ok = np.isfinite(T)
        per_scale.append(dict(sigma=s, max_abs=float(np.nanmax(np.abs(T))) if ok.any() else 0.0,
                              frac_pos=float((T[ok] > t_star).mean()) if ok.any() else 0.0,
                              frac_neg=float((T[ok] < -t_star).mean()) if ok.any() else 0.0,
                              npts=int(ok.sum())))
    return dict(rho=rho, sigmas=sigmas, L=L, t_star=t_star, max_abs=mmax, p_value=p,
                per_scale=per_scale, res=res)
