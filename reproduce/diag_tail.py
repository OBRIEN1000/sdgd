"""Queue ponctuelle de T2 (apres correction d'asymetrie) sous Poisson inhomogene : P(|T|>t) observe vs 2 Phi(-t)."""
import numpy as np, math
from multiprocessing import Pool
from scipy.stats import norm
import ms_edge, sdgd_inhom as I, sim_inhom as S

def one(seed):
    rng = np.random.default_rng(seed); pts = S.gen("null", rng)
    sig = ms_edge.scale_range(S.W, len(pts)); h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
    fn, *_ = S.fitted_lambda(pts, S.W, h, pad)
    res = I.fields_inhom(pts, S.W, sig, lam_raster=fn, Zfun=fn.Zfun)
    return np.concatenate([r[3] for r in res]), np.concatenate([r[2] for r in res])

if __name__ == "__main__":
    with Pool(4) as p: rows = p.map(one, range(95000, 95060))
    T2 = np.concatenate([r[0] for r in rows]); T0 = np.concatenate([r[1] for r in rows])
    for name, T in (("T2", T2), ("T0", T0)):
        print(name, f"n={len(T)} moy={T.mean():+.3f} et={T.std():.3f} asym={((T-T.mean())**3).mean()/T.std()**3:+.3f}")
        for t in (2.0, 2.5, 3.0, 3.5):
            print(f"   P(T>{t}) = {(T>t).mean():.5f}  P(T<-{t}) = {(T<-t).mean():.5f}  gauss = {norm.sf(t):.5f}")
