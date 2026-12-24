"""
Version corrigee des bords du test SDGD multi-echelle, pour une fenetre W quelconque (polygone).

Pour chaque echelle sigma et chaque position x, la valeur attendue sous CSR, la variance de log V_sigma(x)
et la covariance entre les deux echelles sont calculees exactement (formule de Campbell) en restreignant le
noyau a W : toutes ces quantites sont des correlations du masque 1_W avec des noyaux polynomiaux x gaussiens,
calculees par FFT sur une grille fine. Aucune simulation n'est utilisee.

    V(x)   = m2(x) - |m1(x)|^2                         (trace de la covariance locale attendue)
    h_x(u) = w(u) 1_W(x+u) (|u - m1(x)|^2 - V(x)) / (rho m0(x) V(x))
    Var log V_sigma(x)       = rho * int h_x^2
    Cov(log V_S, log V_L)(x) = rho * int h_{x,S} h_{x,L}
    biais b_sigma(x) ~= -kappa / (2 N_eff(x)),  N_eff(x) = rho m0(x)^2 / int w^2 1_W(x+.)
"""
import math

import numpy as np
from scipy import signal
from scipy.spatial import cKDTree
import shapely

from .sdgd_multiscale import logV_at

D = 2
KAPPA = (D + 2) / (4 * D)


class Raster:
    def __init__(self, W, h, pad):
        x0, y0, x1, y1 = W.bounds
        self.h = h
        self.xs = np.arange(x0 - pad, x1 + pad + h / 2, h)
        self.ys = np.arange(y0 - pad, y1 + pad + h / 2, h)
        X, Y = np.meshgrid(self.xs, self.ys, indexing="ij")
        self.X, self.Y = X, Y
        self.mask = shapely.contains_xy(W, X, Y).astype(float)


def _kernels(sig, h, tau, other=None):
    """Grille locale u et poids w (tronques a tau*sigma) ; si other, produit w_sig * w_other."""
    R = tau * sig
    n = int(math.ceil(R / h))
    a = np.arange(-n, n + 1) * h
    U1, U2 = np.meshgrid(a, a, indexing="ij")
    r2 = U1 ** 2 + U2 ** 2
    w = np.exp(-r2 / (2 * sig * sig)) * (r2 <= R * R)
    return U1, U2, r2, w


def _corr(mask, K, h):
    return signal.fftconvolve(mask, K[::-1, ::-1], mode="same") * h * h


def scale_moments(ras, sig, tau):
    """m0, m1 (2), m2 et les 9 moments de w^2 sur le masque, pour l'echelle sig."""
    U1, U2, r2, w = _kernels(sig, ras.h, tau)
    M = ras.mask
    m0 = _corr(M, w, ras.h)
    with np.errstate(invalid="ignore", divide="ignore"):
        m1x = _corr(M, w * U1, ras.h) / m0
        m1y = _corr(M, w * U2, ras.h) / m0
        m2 = _corr(M, w * r2, ras.h) / m0
    w2 = w * w
    E = {k: _corr(M, w2 * f, ras.h) for k, f in {
        "1": 1.0, "x": U1, "y": U2, "xx": U1 * U1, "yy": U2 * U2, "xy": U1 * U2,
        "rx": r2 * U1, "ry": r2 * U2, "rr": r2 * r2}.items()}
    with np.errstate(invalid="ignore"):
        V = m2 - m1x ** 2 - m1y ** 2
    return dict(m0=m0, m1x=m1x, m1y=m1y, m2=m2, V=V, E=E)


def cross_moments(ras, sigS, sigL, tau):
    U1, U2, r2, wS = _kernels(sigS, ras.h, tau)
    nL = int(math.ceil(tau * sigS / ras.h))
    wL = np.exp(-r2 / (2 * sigL * sigL))  # sur le support de wS (plus petit)
    p = wS * wL
    M = ras.mask
    return {k: _corr(M, p * f, ras.h) for k, f in {
        "1": 1.0, "x": U1, "y": U2, "xx": U1 * U1, "yy": U2 * U2, "xy": U1 * U2,
        "rx": r2 * U1, "ry": r2 * U2, "rr": r2 * r2}.items()}


def _quad(E, a, c, b, e):
    """int p(u) (|u|^2 - 2 a.u + c)(|u|^2 - 2 b.u + e) avec les moments E de p."""
    ax, ay = a; bx, by = b
    return (E["rr"] - 2 * ((ax + bx) * E["rx"] + (ay + by) * E["ry"])
            + 4 * (ax * bx * E["xx"] + (ax * by + ay * bx) * E["xy"] + ay * by * E["yy"])
            + (c + e) * (E["xx"] + E["yy"]) - 2 * ((c * bx + e * ax) * E["x"] + (c * by + e * ay) * E["y"])
            + c * e * E["1"])


def null_maps(ras, sigS, sigL, tau, rho):
    S = scale_moments(ras, sigS, tau)
    L = scale_moments(ras, sigL, tau)
    C = cross_moments(ras, sigS, sigL, tau)

    def var(Q):
        aS = (Q["m1x"], Q["m1y"]); cS = Q["m1x"] ** 2 + Q["m1y"] ** 2 - Q["V"]
        return _quad(Q["E"], aS, cS, aS, cS) / (rho * Q["m0"] ** 2 * Q["V"] ** 2)

    with np.errstate(invalid="ignore", divide="ignore"):
        vS, vL = var(S), var(L)
        aS = (S["m1x"], S["m1y"]); cS = S["m1x"] ** 2 + S["m1y"] ** 2 - S["V"]
        aL = (L["m1x"], L["m1y"]); cL = L["m1x"] ** 2 + L["m1y"] ** 2 - L["V"]
        cov = _quad(C, aS, cS, aL, cL) / (rho * S["m0"] * L["m0"] * S["V"] * L["V"])
        NS = rho * S["m0"] ** 2 / S["E"]["1"]
        NL = rho * L["m0"] ** 2 / L["E"]["1"]
        z0 = 0.5 * np.log(L["V"] / S["V"])
        beta = 0.5 * (-KAPPA / (2 * NL) + KAPPA / (2 * NS))
        sZ = 0.5 * np.sqrt(vL + vS - 2 * cov)
    return dict(z0=z0, beta=beta, sZ=sZ, NS=NS)


# Correction de second ordre (tabulee une fois sous CSR, r = 1/2, tau = 3 ; voir skew_table.py) :
# Var T ~ 1 + VAR_A / N_S et asymetrie ~ SKEW_C / sqrt(N_S).
VAR_A, SKEW_C = 1.525, 0.807  # analytiques (order2_constants.py, tau = 3) ; anciennes valeurs simulees 1.8, 0.88


def skew_correct(T, NS):
    """Cornish-Fisher a un terme, rendu monotone au-dela de 1.5/gamma (pente 1/2)."""
    T = T / np.sqrt(1 + VAR_A / NS)
    g = SKEW_C / np.sqrt(NS)
    tc = 1.5 / g
    f = lambda t: t - g / 6 * (t * t - 1)
    out = f(T)
    hi = T > tc
    out = np.where(hi, f(tc) + 0.5 * (T - tc), out)
    lo = T < -tc
    out = np.where(lo, f(-tc) + (1 + g * tc / 3) * (T + tc), out)
    return out


def field_edge(pts, W, rho, sigmas, r=0.5, tau=3.0, nmin=30.0, spacing=0.5, h_frac=0.25):
    """T(x, s) corrige des bords sur toute la fenetre (la ou N_eff,S(x) >= nmin)."""
    tree = cKDTree(pts)
    h = h_frac * sigmas[0]
    ras = Raster(W, h, pad=tau * sigmas[-1] / r + 2 * h)
    out = []
    for sig in sigmas:
        nm = null_maps(ras, sig, sig / r, tau, rho)
        step = max(1, int(round(spacing * sig / h)))
        sl = (slice(0, None, step), slice(0, None, step))
        Xg, Yg = ras.X[sl].ravel(), ras.Y[sl].ravel()
        keep = (ras.mask[sl].ravel() > 0) & (nm["NS"][sl].ravel() >= nmin)
        G = np.column_stack([Xg[keep], Yg[keep]])
        if len(G) == 0:
            out.append((sig, G, np.empty(0), 0.0, 0.0)); continue
        z0 = nm["z0"][sl].ravel()[keep]; beta = nm["beta"][sl].ravel()[keep]; sZ = nm["sZ"][sl].ravel()[keep]
        lS = logV_at(pts, tree, G, sig, tau)
        lL = logV_at(pts, tree, G, sig / r, tau)
        T = (0.5 * (lL - lS) - z0 - beta) / sZ
        NSx = nm["NS"][sl].ravel()[keep]
        T = skew_correct(T, NSx)
        # aire et perimetre de la zone testee a cette echelle (pour les volumes intrinseques)
        region_area = keep.sum() * (step * h) ** 2
        out.append((sig, G, T, region_area, None))
    return out
