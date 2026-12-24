import numpy as np, sys
import sim_inhom as S, sdgd_inhom as I, ms_edge
from shapely.geometry import box
W = box(0,0,1,1)
rng = np.random.default_rng(5)
acc = {"vrai": ([],[]), "ajuste": ([],[])}
for rep in range(int(sys.argv[1])):
    pts = S.gen("null", rng)
    rho = len(pts); sig = ms_edge.scale_range(W, rho)
    h = 0.25*sig[0]; pad = 3*sig[-1]/0.5 + 2*h
    fn, lp, lr, ras = S.fitted_lambda(pts, W, h, pad)
    for tag, f, z in (("vrai", S.lam_true, None), ("ajuste", fn, fn.Zfun)):
        res = I.fields_inhom(pts, W, sig[:3], lam_raster=f, Zfun=z)
        for s, G, T0, T2, a in res:
            acc[tag][0].append(T0); acc[tag][1].append(T2)
for tag, (a0, a2) in acc.items():
    a0 = np.concatenate(a0); a2 = np.concatenate(a2)
    print(tag, "T0 moy %.3f et %.3f | T2 moy %.3f et %.3f | n %d" % (a0.mean(), a0.std(), np.nanmean(a2), np.nanstd(a2), len(a0)))
