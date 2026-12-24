"""Moment d'ordre 0 du champ : comptage local pondere B_sigma(x) = sum_j w_j, corrige des bords.
Sous CSR : E B = rho m0(x), Var B = rho int w^2 1_W, troisieme cumulant = rho int w^3 1_W (exacts, Campbell).
T0 = (B - rho m0) / sqrt(rho int w^2 1_W), corrige par Cornish-Fisher avec l'asymetrie exacte.
Metrique en espace-echelle (noyau gaussien) : c_x = 1/2, c_s = d/2 = 1.
Le meme script calcule aussi T (ordre 2) sur la meme grille, pour le test combine."""
import math

import numpy as np
from scipy.spatial import cKDTree

from . import sdgd_edge as E
from .sdgd_multiscale import logV_at

CX0, CS0 = 0.5, 1.0


def B_at(pts, tree, x, sigma, tau=3.0):
    out = np.empty(len(x))
    for i, idx in enumerate(tree.query_ball_point(x, r=tau * sigma)):
        u = pts[idx] - x[i]
        out[i] = np.exp(-np.einsum("ij,ij->i", u, u) / (2 * sigma * sigma)).sum()
    return out


def cf(T, g):
    tc = 1.5 / np.maximum(g, 1e-9)
    f = lambda t: t - g / 6 * (t * t - 1)
    out = f(T)
    out = np.where(T > tc, f(tc) + 0.5 * (T - tc), out)
    out = np.where(T < -tc, f(-tc) + (1 + g * tc / 3) * (T + tc), out)
    return out


def fields(pts, W, rho, sigmas, r=0.5, tau=3.0, nmin=30.0, spacing=0.5, h_frac=0.25):
    tree = cKDTree(pts)
    h = h_frac * sigmas[0]
    ras = E.Raster(W, h, pad=tau * sigmas[-1] / r + 2 * h)
    out = []
    for sig in sigmas:
        nm = E.null_maps(ras, sig, sig / r, tau, rho)
        U1, U2, r2, w = E._kernels(sig, h, tau)
        m0 = E._corr(ras.mask, w, h); e2 = E._corr(ras.mask, w * w, h); e3 = E._corr(ras.mask, w ** 3, h)
        step = max(1, int(round(spacing * sig / h)))
        sl = (slice(0, None, step), slice(0, None, step))
        keep = (ras.mask[sl].ravel() > 0) & (nm["NS"][sl].ravel() >= nmin)
        G = np.column_stack([ras.X[sl].ravel()[keep], ras.Y[sl].ravel()[keep]])
        if len(G) == 0:
            out.append((sig, G, np.empty(0), np.empty(0), 0.0)); continue
        g = lambda a: a[sl].ravel()[keep]
        B = B_at(pts, tree, G, sig, tau)
        T0 = (B - rho * g(m0)) / np.sqrt(rho * g(e2))
        gam0 = rho * g(e3) / (rho * g(e2)) ** 1.5
        T0 = cf(T0, gam0)
        lS = logV_at(pts, tree, G, sig, tau); lL = logV_at(pts, tree, G, sig / r, tau)
        T2 = (0.5 * (lL - lS) - g(nm["z0"]) - g(nm["beta"])) / g(nm["sZ"])
        T2 = E.skew_correct(T2, g(nm["NS"]))
        out.append((sig, G, T0, T2, keep.sum() * (step * h) ** 2))
    return out
