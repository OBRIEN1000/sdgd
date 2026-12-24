"""
Hypothese nulle inhomogene pour le cadre SDGD multi-echelle (ordres 0 et 2).

Sous un Poisson inhomogene d'intensite lambda, la formule de Campbell reste exacte :
    E sum f(u_j) = int f(u) lambda(x+u) du,   Cov(sum f, sum g) = int f g lambda(x+u) du.
Il suffit donc de remplacer, dans la correction exacte des bords, l'indicatrice 1_W par
Lambda(y) = lambda(y) 1_W(y) et rho par 1 : memes convolutions FFT, meme code.

L'intensite est estimee par un modele log-lineaire (polynome de degre 2 en coordonnees, et/ou covariables
raster), ajuste par maximum de vraisemblance de Poisson avec quadrature sur la grille. Avec p parametres,
l'erreur d'estimation est d'ordre n^{-1/2}, negligeable devant les fluctuations locales d'ordre N^{-1/2}
quand N << n ; la taille est verifiee par simulation (sim_inhom.py).
"""
import math

import numpy as np
from scipy import optimize
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import cKDTree

from . import sdgd_edge as E
from . import sdgd_count as C
from .sdgd_multiscale import logV_at


def design(X, Y, bounds, degree=2, covs=None):
    x0, y0, x1, y1 = bounds
    u = (X - (x0 + x1) / 2) / ((x1 - x0) / 2)
    v = (Y - (y0 + y1) / 2) / ((y1 - y0) / 2)
    cols = [np.ones_like(u)]
    if degree >= 1:
        cols += [u, v]
    if degree >= 2:
        cols += [u * u, u * v, v * v]
    if covs is not None:
        cols += list(covs)
    return np.stack(cols, axis=-1)


def fit_loglinear(pts, W, ras, degree=2, cov_rasters=None, cov_at_pts=None):
    """MLE de Poisson ; renvoie lambda sur la grille (0 hors W) et aux points, et theta."""
    Zg = design(ras.X, ras.Y, W.bounds, degree, cov_rasters)
    Zp = design(pts[:, 0], pts[:, 1], W.bounds, degree, cov_at_pts)
    m = ras.mask > 0
    Zg_in = Zg[m]
    cell = ras.h ** 2
    sd = Zg_in.std(0); sd[0] = 1.0; sd[sd == 0] = 1.0
    mu = Zg_in.mean(0); mu[0] = 0.0
    A = (Zg_in - mu) / sd; P = (Zp - mu) / sd

    def nll(th):
        eta = A @ th
        return -(P @ th).sum() + cell * np.exp(eta).sum()

    def grad(th):
        return -P.sum(0) + cell * (A * np.exp(A @ th)[:, None]).sum(0)

    def hess(th):
        w = cell * np.exp(A @ th)
        return (A * w[:, None]).T @ A

    th0 = np.zeros(A.shape[1]); th0[0] = math.log(len(pts) / (m.sum() * cell))
    r = optimize.minimize(nll, th0, jac=grad, hess=hess, method="trust-exact")
    lam = np.zeros_like(ras.mask)
    lam[m] = np.exp(A @ r.x)
    return lam, np.exp(P @ r.x), r.x


def fields_inhom(pts, W, sigmas, lam_raster=None, degree=2, cov_rasters=None, cov_at_pts=None,
                 r=0.5, tau=3.0, nmin=30.0, spacing=0.5, h_frac=0.25, Zfun=None):
    """Champs T0 (ordre 0) et T2 (ordre 2) sous Poisson inhomogene d'intensite estimee."""
    tree = cKDTree(pts)
    h = h_frac * sigmas[0]
    ras = E.Raster(W, h, pad=tau * sigmas[-1] / r + 2 * h)
    if lam_raster is None:
        if cov_rasters is not None:
            cov_rasters = [f(ras.X, ras.Y) for f in cov_rasters]
            cov_at_pts = [f(pts[:, 0], pts[:, 1]) for f in cov_at_pts]
        lam, lam_pts, th = fit_loglinear(pts, W, ras, degree, cov_rasters, cov_at_pts)
    else:
        lam = lam_raster(ras.X, ras.Y) * ras.mask
    mask_true = ras.mask.copy()
    Zg = None
    if Zfun is not None:   # correction de l'effet d'estimation (projection sur l'espace du modele)
        Zg = Zfun(ras.X, ras.Y)                         # (nx, ny, p)
        Zg = Zg * (mask_true > 0)[..., None]
        Imat = np.einsum("ijk,ijl,ij->kl", Zg, Zg, lam) * h * h
        Iinv = np.linalg.inv(Imat)
    ras.mask = lam                          # Lambda = lambda * 1_W ; rho = 1 partout
    out = []
    for sig in sigmas:
        nm = E.null_maps(ras, sig, sig / r, tau, 1.0)
        U1, U2, r2, w = E._kernels(sig, h, tau)
        m0 = E._corr(lam, w, h); e2 = E._corr(lam, w * w, h); e3 = E._corr(lam, w ** 3, h)
        step = max(1, int(round(spacing * sig / h)))
        sl = (slice(0, None, step), slice(0, None, step))
        keep = (mask_true[sl].ravel() > 0) & (nm["NS"][sl].ravel() >= nmin)
        G = np.column_stack([ras.X[sl].ravel()[keep], ras.Y[sl].ravel()[keep]])
        if len(G) == 0:
            out.append((sig, G, np.empty(0), np.empty(0), 0.0)); continue
        g = lambda a: a[sl].ravel()[keep]
        B = C.B_at(pts, tree, G, sig, tau)
        var0 = g(e2)
        if Zg is not None:
            bvec = np.stack([g(E._corr(lam * Zg[..., k], w, h)) for k in range(Zg.shape[-1])], -1)
            var0 = var0 - np.einsum("nk,kl,nl->n", bvec, Iinv, bvec)
            var0 = np.maximum(var0, 0.25 * g(e2))
        T0 = C.cf((B - g(m0)) / np.sqrt(var0), g(e3) / var0 ** 1.5)
        lS = logV_at(pts, tree, G, sig, tau); lL = logV_at(pts, tree, G, sig / r, tau)
        T2 = (0.5 * (lL - lS) - g(nm["z0"]) - g(nm["beta"])) / g(nm["sZ"])
        T2 = E.skew_correct(T2, g(nm["NS"]))
        out.append((sig, G, T0, T2, keep.sum() * (step * h) ** 2))
    return out
