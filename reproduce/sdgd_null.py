"""
Loi nulle de la statistique de contraste SDGD sous CSR (Poisson homogene).

Statistique : Z(x) = 1/2 * log( V_L(x) / V_S(x) ),  M = tanh(Z),
V_sigma(x) = trace de la covariance locale ponderee par un noyau gaussien
(tronque a tau*sigma), centree sur la moyenne locale mu_sigma(x).

Resultat (methode delta + formule de Campbell, exacte pour Poisson) :
  T(x) = ( Z(x) - Z0 - beta ) / s_Z  ->  N(0,1)   quand rho*sigma_S^d -> inf
  Z0   = log(sigma_L / sigma_S)
  beta = (b_L - b_S)/2      (biais de second ordre)
  s_Z^2 = (v_L + v_S - 2 c_SL)/4
Pour le noyau gaussien non tronque :
  v_sigma = kappa / N_sigma,  kappa = (d+2)/(4d),  N_sigma = rho (4 pi sigma^2)^{d/2}
  corr(log V_S, log V_L) = (2r/(1+r^2))^{d/2+2},  r = sigma_S/sigma_L
  b_sigma = -kappa/(2 N_sigma)   (version centree sur mu)
Ce script calcule ces constantes numeriquement pour le noyau tronque
et les verifie par Monte Carlo.

Usage : python3 sdgd_null.py [--reps 400] [--seed 1]
"""
import argparse
import math
import time

import numpy as np
from scipy import integrate, special, stats
from scipy.spatial import cKDTree


# ---------------------------------------------------------------- constantes
def sphere_area(d):
    return 2 * math.pi ** (d / 2) / special.gamma(d / 2)


def kernel_moments(sigma, d, tau):
    """m0 = int w, m2 = int w|u|^2 / m0 pour w(u)=exp(-|u|^2/2s^2) 1{|u|<=tau s}."""
    S = sphere_area(d)
    R = tau * sigma
    w = lambda t: math.exp(-t * t / (2 * sigma * sigma))
    m0 = S * integrate.quad(lambda t: w(t) * t ** (d - 1), 0, R)[0]
    m2 = S * integrate.quad(lambda t: w(t) * t ** (d + 1), 0, R)[0] / m0
    return m0, m2


def null_constants(sig_s, sig_l, d, tau, rho, centered=True):
    """Variance, covariance et biais (methode delta) de log V_S, log V_L sous CSR."""
    S = sphere_area(d)
    mom = {s: kernel_moments(s, d, tau) for s in (sig_s, sig_l)}

    def w(t, s):
        return math.exp(-t * t / (2 * s * s)) if t <= tau * s else 0.0

    def h(t, s):  # fonction d'influence de log V_s
        m0, m2 = mom[s]
        return w(t, s) * (t * t / m2 - 1.0) / m0

    def radial(f, R):
        return S * integrate.quad(lambda t: f(t) * t ** (d - 1), 0, R, limit=200)[0]

    v = {s: radial(lambda t: h(t, s) ** 2, tau * s) / rho for s in (sig_s, sig_l)}
    c = radial(lambda t: h(t, sig_s) * h(t, sig_l), tau * sig_s) / rho

    b = {}
    for s in (sig_s, sig_l):
        m0, m2 = mom[s]
        I0 = radial(lambda t: w(t, s) ** 2, tau * s)
        I2 = radial(lambda t: w(t, s) ** 2 * t ** 2, tau * s)
        I4 = radial(lambda t: w(t, s) ** 2 * t ** 4, tau * s)
        bias = (-0.5 * I4 / (m0 * m2) ** 2 + 0.5 * I0 / m0 ** 2) / rho
        if centered:
            bias -= I2 / (m0 ** 2 * m2) / rho
        b[s] = bias
    z0 = 0.5 * math.log(mom[sig_l][1] / mom[sig_s][1])
    beta = 0.5 * (b[sig_l] - b[sig_s])
    sZ = 0.5 * math.sqrt(v[sig_l] + v[sig_s] - 2 * c)
    corr = c / math.sqrt(v[sig_s] * v[sig_l])
    return dict(z0=z0, beta=beta, sZ=sZ, corr=corr, vS=v[sig_s], vL=v[sig_l])


def closed_form(sig_s, sig_l, d, rho):
    """Formules fermees (noyau non tronque)."""
    kappa = (d + 2) / (4 * d)
    NS = rho * (4 * math.pi * sig_s ** 2) ** (d / 2)
    NL = rho * (4 * math.pi * sig_l ** 2) ** (d / 2)
    r = sig_s / sig_l
    corr = (2 * r / (1 + r * r)) ** (d / 2 + 2)
    sZ = 0.5 * math.sqrt(kappa * (1 / NS + 1 / NL - 2 * corr / math.sqrt(NS * NL)))
    beta = 0.5 * (-kappa / (2 * NL) + kappa / (2 * NS))
    return dict(sZ=sZ, corr=corr, beta=beta, NS=NS, NL=NL)


# ---------------------------------------------------------------- statistique
def local_logV(points, tree, x, sigma, tau, centered=True, exclude=None):
    """log V_sigma(x) pour chaque ligne de x ; exclude[i] = indice du point a retirer."""
    out = np.empty(len(x))
    idx_lists = tree.query_ball_point(x, r=tau * sigma)
    for i, idx in enumerate(idx_lists):
        idx = np.asarray(idx, dtype=int)
        if exclude is not None:
            idx = idx[idx != exclude[i]]
        u = points[idx] - x[i]
        r2 = np.einsum("ij,ij->i", u, u)
        w = np.exp(-r2 / (2 * sigma * sigma))
        B = w.sum()
        A = (w * r2).sum()
        V = A / B
        if centered:
            D = (w[:, None] * u).sum(0) / B
            V -= D @ D
        out[i] = math.log(V)
    return out


def simulate(d, rho, sig_s, sig_l, tau, reps, n_eval, mode, centered, rng):
    """mode: 'fixed' (points fixes), 'self' (aux points, self inclus), 'loo' (aux points, self retire)."""
    buf = tau * sig_l
    T_all = []
    K = null_constants(sig_s, sig_l, d, tau, rho, centered)
    for _ in range(reps):
        n = rng.poisson(rho)
        pts = rng.random((n, d))
        tree = cKDTree(pts)
        rho_hat = n  # fenetre unite
        Kh = null_constants(sig_s, sig_l, d, tau, rho_hat, centered) if abs(rho_hat - rho) > 0 else K
        if mode == "fixed":
            x = buf + (1 - 2 * buf) * rng.random((n_eval, d))
            excl = None
        else:
            inside = np.where(np.all((pts > buf) & (pts < 1 - buf), axis=1))[0]
            pick = rng.choice(inside, size=min(n_eval, len(inside)), replace=False)
            x = pts[pick]
            excl = pick if mode == "loo" else None
        lS = local_logV(pts, tree, x, sig_s, tau, centered, excl)
        lL = local_logV(pts, tree, x, sig_l, tau, centered, excl)
        Z = 0.5 * (lL - lS)
        T_all.append((Z - Kh["z0"] - Kh["beta"]) / Kh["sZ"])
    return np.concatenate(T_all), K


def summarize(T):
    p = 2 * stats.norm.sf(np.abs(T))
    rej = (p < 0.05).mean()
    se = math.sqrt(rej * (1 - rej) / len(T))
    return dict(mean=T.mean(), sd=T.std(ddof=1), skew=stats.skew(T),
                rej=rej, rej_lo=rej - 1.96 * se, rej_hi=rej + 1.96 * se)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=400)
    ap.add_argument("--n_eval", type=int, default=25)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    tau = 3.0

    print("== Constantes : formule fermee (non tronque) vs numerique (tau=3) ==")
    for d, ss, sl, rho in [(2, 0.03, 0.09, 10 ** 3.5), (3, 0.04, 0.12, 20000)]:
        cf = closed_form(ss, sl, d, rho)
        nc = null_constants(ss, sl, d, tau, rho)
        nc_inf = null_constants(ss, sl, d, 50.0, rho)
        print(f"d={d} rho={rho:.0f} N_S={cf['NS']:.1f}: corr ferme={cf['corr']:.4f} "
              f"num(tau=50)={nc_inf['corr']:.4f} num(tau=3)={nc['corr']:.4f} | "
              f"sZ ferme={cf['sZ']:.4f} num50={nc_inf['sZ']:.4f} num3={nc['sZ']:.4f} | "
              f"beta ferme={cf['beta']:.5f} num50={nc_inf['beta']:.5f} num3={nc['beta']:.5f}")

    print("\n== Monte Carlo sous CSR : T doit etre ~ N(0,1), rejet ~ 0.05 ==")
    configs = [
        (2, 0.03, 0.09, 10 ** 3.5),
        (2, 0.03, 0.09, 10 ** 3.9),
        (2, 0.03, 0.09, 1000.0),
        (3, 0.04, 0.12, 20000.0),
    ]
    for d, ss, sl, rho in configs:
        for mode, centered in [("fixed", True), ("loo", True), ("self", True), ("fixed", False)]:
            reps = args.reps if d == 2 else max(args.reps // 4, 50)
            t0 = time.time()
            T, K = simulate(d, rho, ss, sl, tau, reps, args.n_eval, mode, centered, rng)
            s = summarize(T)
            print(f"d={d} rho={rho:6.0f} mode={mode:5s} centre={str(centered):5s} "
                  f"n={len(T):5d} moy={s['mean']:+.3f} et={s['sd']:.3f} asym={s['skew']:+.2f} "
                  f"rejet5%={s['rej']:.3f} [{s['rej_lo']:.3f},{s['rej_hi']:.3f}] ({time.time()-t0:.0f}s)")


if __name__ == "__main__":
    main()
