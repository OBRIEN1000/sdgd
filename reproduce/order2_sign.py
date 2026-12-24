"""Le signe de T2 distingue-t-il anneaux et filaments ? Aux centres des structures, on lit T2 a l'echelle
la plus proche de R et on compte le signe parmi les valeurs qui depassent le seuil."""
import numpy as np, math
import order2_battery as B, ms_edge, sdgd_inhom as I, sdgd_count as C, sdgd_multiscale as ms, sim_inhom as S
from scipy.spatial import cKDTree

for how, R in (("line", 0.06), ("ring", 0.05), ("squeeze", 0.06)):
    pos = neg = 0; T2c = []
    for seed in range(8):
        rng = np.random.default_rng(700 + seed)
        pts0 = B.csr(rng)
        rng2 = np.random.default_rng(900 + seed)
        cents = 0.15 + 0.7 * rng2.random((10, 2))
        P = pts0.copy()
        # meme operation que rearrange, centres connus
        for c in cents:
            d = P - c; r = np.hypot(d[:, 0], d[:, 1]); m = r < R
            if how == "line":
                th = rng2.uniform(0, math.pi); u = np.array([math.cos(th), math.sin(th)]); P[m] = c + np.outer(d[m] @ u, u)
            elif how == "ring":
                P[m] = c + R * d[m] / np.maximum(r[m], 1e-12)[:, None]
            else:
                P[m] = c + 0.5 * d[m]
        rho = len(P); sig = ms_edge.scale_range(B.W, rho)
        cst = lambda X, Y: np.full(np.shape(X), float(rho)); Z1 = lambda X, Y: np.ones(np.shape(X) + (1,))
        res = I.fields_inhom(P, B.W, sig, lam_raster=cst, Zfun=Z1)
        L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0); t2 = ms.threshold(L2, .05)
        for s, G, T0, T2, _ in res:
            tr = cKDTree(G); dd, ii = tr.query(cents)
            T2c += list(T2[ii]); pos += int((T2[ii] > t2).sum()); neg += int((T2[ii] < -t2).sum())
    T2c = np.array(T2c)
    print(f"{how:8s} T2 aux centres : moyenne {T2c.mean():+.2f}, mediane {np.median(T2c):+.2f} | depassements + {pos} / - {neg}")
