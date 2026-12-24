"""Ou l'ordre 2 voit-il ce que l'ordre 0 ne voit pas ? Batterie de scenarios, ~3000 points, carre unite.
Methodes : ordres 0 et 2 avec max affine, sous l'hypothese nulle indiquee (CSR = intensite constante,
deg1/deg2 = log-polynome ajuste), seuil EC 5 % chacun.
Usage : python3 order2_battery.py --reps 60 --procs 4"""
import argparse, math, time
from multiprocessing import Pool
import numpy as np
import ms_edge, sdgd_multiscale as ms, sdgd_count as C, sdgd_inhom as I, sim_inhom as S
from peak_refine import refined_max

W = S.W; N = 3000


def csr(rng, n=N):
    return rng.random((rng.poisson(n), 2))


def inhom(rng, eta):
    g = np.random.default_rng(0).random((200000, 2)); c = N / np.mean(np.exp(eta(g[:, 0], g[:, 1])))
    lam = lambda x, y: c * np.exp(eta(x, y)); lmax = c * np.exp(eta(g[:, 0], g[:, 1])).max() * 1.1
    return S.sim_inhom_poisson(rng, lam, lmax)


def rearrange(rng, pts, k, R, how):
    cents = 0.15 + 0.7 * rng.random((k, 2))
    P = pts.copy()
    for c in cents:
        d = P - c; r = np.hypot(d[:, 0], d[:, 1]); m = r < R
        if m.sum() < 3:
            continue
        if how == "line":          # projection sur un diametre d'orientation aleatoire (meme nombre)
            th = rng.uniform(0, math.pi); u = np.array([math.cos(th), math.sin(th)])
            P[m] = c + np.outer(d[m] @ u, u)
        elif how == "ring":        # deplacement sur le cercle de rayon R (meme nombre)
            P[m] = c + R * d[m] / np.maximum(r[m], 1e-12)[:, None]
        elif how == "regular":     # meme nombre, positions regulieres (spirale de Fermat)
            n = m.sum(); i = np.arange(n) + 0.5
            rr = R * np.sqrt(i / n); ang = i * math.pi * (3 - math.sqrt(5)) + rng.uniform(0, 6.3)
            P[m] = c + np.column_stack([rr * np.cos(ang), rr * np.sin(ang)])
        elif how == "squeeze":     # compression x2 vers le centre (meme nombre, plus dense au centre)
            P[m] = c + 0.5 * d[m]
    return P


SCEN = {
    "csr": lambda r: csr(r),
    "filaments 10 x R=0.06": lambda r: rearrange(r, csr(r), 10, 0.06, "line"),
    "anneaux 10 x R=0.05": lambda r: rearrange(r, csr(r), 10, 0.05, "ring"),
    "regulier 10 x R=0.07": lambda r: rearrange(r, csr(r), 10, 0.07, "regular"),
    "compression 10 x R=0.06": lambda r: rearrange(r, csr(r), 10, 0.06, "squeeze"),
    "micro-amas 300 x 10 sd=0.006": lambda r: np.clip(np.repeat(r.random((300, 2)), 10, 0) + 0.006 * r.standard_normal((3000, 2)), 0, 1),
    "gradient exp(2.5x)": lambda r: inhom(r, lambda x, y: 2.5 * x),
    "marche 2.5 tanh(6(x-1/2))": lambda r: inhom(r, lambda x, y: 2.5 * np.tanh(6 * (x - 0.5))),
}


def run(pts, null):
    rho = len(pts); sig = ms_edge.scale_range(W, rho)
    h = 0.25 * sig[0]; pad = 3.0 * sig[-1] / 0.5 + 2 * h
    if null == "csr":
        cst = lambda X, Y: np.full(np.shape(X), float(rho)); Z1 = lambda X, Y: np.ones(np.shape(X) + (1,))
        res = I.fields_inhom(pts, W, sig, lam_raster=cst, Zfun=Z1)
    else:
        fn, *_ = S.fitted_lambda(pts, W, h, pad, degree=int(null[-1]))
        res = I.fields_inhom(pts, W, sig, lam_raster=fn, Zfun=fn.Zfun)
    L0 = S.thr_from(res, sig, C.CX0, C.CS0, 0); L2 = S.thr_from(res, sig, ms_edge.CX, ms_edge.CS, 0)
    return refined_max(res, 2) > ms.threshold(L0, .05), refined_max(res, 3) > ms.threshold(L2, .05)


def one(args):
    name, seed = args
    rng = np.random.default_rng(seed); pts = SCEN[name](rng)
    out = []
    for null in ("csr", "deg1", "deg2"):
        out += list(run(pts, null))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=60); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    with Pool(a.procs) as p:
        for si, name in enumerate(SCEN):
            if a.only and a.only not in name:
                continue
            t0 = time.time()
            R = np.array(p.map(one, [(name, 610000 + si * 1000 + i) for i in range(a.reps)]), dtype=float).mean(0)
            print(f"{name:30s} n={a.reps} | CSR : o0 {R[0]:.2f} o2 {R[1]:.2f} | log-lin : o0 {R[2]:.2f} o2 {R[3]:.2f} "
                  f"| log-quad : o0 {R[4]:.2f} o2 {R[5]:.2f} ({time.time()-t0:.0f}s)", flush=True)
