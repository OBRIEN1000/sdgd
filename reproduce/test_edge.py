"""Validation de la correction des bords : CSR sur [0,1]^2, T aux points proches et loin du bord."""
import sys, math, time
import numpy as np
from shapely.geometry import box
import sdgd_edge as E
rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
W = box(0, 0, 1, 1)
rho = 3000.0
sig = 0.035
res_edge, res_int = [], []
t0 = time.time()
for rep in range(int(sys.argv[2]) if len(sys.argv) > 2 else 40):
    pts = rng.random((rng.poisson(rho), 2))
    out = E.field_edge(pts, W, len(pts), [sig], spacing=1.0)
    s, G, T, a, _ = out[0]
    dist = np.minimum.reduce([G[:, 0], 1 - G[:, 0], G[:, 1], 1 - G[:, 1]])
    res_edge.append(T[dist < 6 * sig]); res_int.append(T[dist >= 6 * sig])
for name, R in (("pres du bord (< 3 sigma_L)", res_edge), ("interieur", res_int)):
    T = np.concatenate(R); T = T[np.isfinite(T)]
    rej = (np.abs(T) > 1.96).mean()
    print(f"{name}: n={len(T)} moyenne={T.mean():+.3f} ecart-type={T.std():.3f} rejet5%={rej:.3f}")
print(f"{time.time()-t0:.0f}s")
