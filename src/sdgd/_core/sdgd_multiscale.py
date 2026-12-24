"""
Test multi-echelle SDGD : controle du maximum de |T(x, s)| sur la position x et l'echelle s = log(sigma_S),
avec sigma_L = sigma_S / r (r = 1/2 par defaut).

Calibration sans simulation : formule cinematique gaussienne (caracteristique d'Euler) sur la variete
M = {(x, s) : x dans W erode de tau*sigma_L(s)}, munie de la metrique Var(grad T) :
    g = diag( c_x / sigma^2 , c_x / sigma^2 , c_s )           (invariance d'echelle sous CSR)
c_x et c_s se calculent une fois pour toutes par la formule de Campbell (integrales sur le noyau),
independamment de l'intensite et de la fenetre.

    P( max |T| > t ) ~= 2 * sum_j L_j(M) rho_j(t)
avec rho_0 = 1 - Phi(t), rho_1 = e^{-t^2/2}/(2 pi), rho_2 = t e^{-t^2/2}/(2 pi)^{3/2},
     rho_3 = (t^2 - 1) e^{-t^2/2}/(2 pi)^2   (champ gaussien de variance 1).
Les L_j (volumes intrinseques) sont calcules ci-dessous ; L_1 neglige la courbure (terme d'ordre inferieur).
"""
import math

import numpy as np
from scipy import optimize, stats
from scipy.spatial import cKDTree

from .sdgd_null import null_constants

D = 2


# ------------------------------------------------------------------ constantes de metrique
def _ghat(X, Y, sig_s, r, tau=50.0):
    """Fonction d'influence normalisee de Z (noyau quasi non tronque), sur une grille."""
    R2 = X ** 2 + Y ** 2
    out = 0.0
    for sig, sgn in ((sig_s, -1.0), (sig_s / r, 1.0)):
        w = np.exp(-R2 / (2 * sig * sig)) * (R2 <= (tau * sig) ** 2)
        m0 = (2 * math.pi * sig * sig)
        m2 = 2 * sig * sig
        out = out + sgn * 0.5 * w * (R2 / m2 - 1.0) / m0
    return out


def metric_constants(r=0.5, h=0.01, eps=0.01):
    """c_x et c_s par integration numerique (sigma_S = 1)."""
    L = 4.0 / r * 3.0
    ax = np.arange(-L, L + h / 2, h)
    X, Y = np.meshgrid(ax, ax, indexing="ij")
    g0 = _ghat(X, Y, 1.0, r)
    nrm = math.sqrt((g0 ** 2).sum() * h * h)
    g0 = g0 / nrm
    gx = np.gradient(g0, h, axis=0)
    cx = (gx ** 2).sum() * h * h

    def gn(sig):
        g = _ghat(X, Y, sig, r)
        return g / math.sqrt((g ** 2).sum() * h * h)
    gs = (gn(math.exp(eps)) - gn(math.exp(-eps))) / (2 * eps)
    cs = (gs ** 2).sum() * h * h
    return cx, cs


# ------------------------------------------------------------------ geometrie de la recherche
def rho_ec(t):
    e = math.exp(-t * t / 2)
    return [stats.norm.sf(t), e / (2 * math.pi), t * e / (2 * math.pi) ** 1.5,
            (t * t - 1) * e / (2 * math.pi) ** 2]


# Constantes de bord exactes (CSR, bord rectiligne, noyau non tronque ; edge_metric2.py) :
# l3, l2 : longueurs (en sigma) retirees au volume et aux faces d'echelle ; a2, a1 : facteurs d'aire laterale
# et de longueur des aretes de bord ; rc : correlation entre derivee normale et derivee d'echelle au bord ;
# asc : facteur de longueur dans la direction d'echelle au bord.
# Les termes de bord de L1 (angle diedre rc = -0.662 / -0.522, longueurs a1 = 1 / 1.184, asc = 1 / 1.039 et
# courbure de la metrique dans la bande) ne sont pas retenus : leur calcul complet reste a faire et leur effet
# est inferieur a 3 % de E chi a t = 1 et negligeable aux seuils utiles (ec_edge_check.py).
EDGE = {0: dict(l3=0.551, l2=0.323, a2=1.000, a1=1.0, rc=0.0, asc=1.0),
        2: dict(l3=0.496, l2=0.332, a2=1.231, a1=1.0, rc=0.0, asc=1.0)}
EDGE_EXACT = True


def lkc(area_fn, perim_fn, ncorner, sig0, sig1, cx, cs, k, n=400, curvature=True, edge=None):
    """Volumes intrinseques de M ; area_fn(sigma), perim_fn(sigma) : fenetre erodee de k*sigma.
    La metrique c_x|dx|^2/sigma^2 + c_s ds^2 est hyperbolique (courbure -1/c_s) : avec curvature=True,
    L1 recoit les termes de courbure : faces d'echelle horospheriques, courbure scalaire interieure,
    faces laterales inclinees si k > 0, angles diedres des aretes. Avec edge (ou EDGE_EXACT et k = 0),
    la metrique exacte pres du bord (bande d'environ 3 sigma) est prise en compte par les constantes EDGE."""
    s = np.linspace(math.log(sig0), math.log(sig1), n)
    sig = np.exp(s)
    A = np.array([area_fn(v) for v in sig]); P = np.array([perim_fn(v) for v in sig])
    if not curvature:
        L3 = np.trapezoid(A * cx / sig ** 2 * math.sqrt(cs), s)
        side = np.trapezoid(P * math.sqrt(cx) / sig * math.sqrt(cx * k * k + cs), s)
        L2 = 0.5 * (A[0] * cx / sig0 ** 2 + A[-1] * cx / sig1 ** 2 + side)
        L1 = 0.25 * (P[0] * math.sqrt(cx) / sig0 + P[-1] * math.sqrt(cx) / sig1
                     + ncorner * math.sqrt(2 * cx * k * k + cs) * (s[-1] - s[0]))
        return [1.0, L1, L2, L3]
    if edge is None and EDGE_EXACT and k == 0:
        edge = EDGE[0] if abs(cx - 0.5) < 1e-6 else (EDGE[2] if abs(cx - 1.7431) < 1e-3 else None)
    e = edge or dict(l3=0.0, l2=0.0, a2=1.0, a1=1.0, rc=0.0, asc=1.0)
    L3 = cx * math.sqrt(cs) * (np.trapezoid(A / sig ** 2, s) - e["l3"] * np.trapezoid(P / sig, s))
    side = e["a2"] * np.trapezoid(P * math.sqrt(cx) / sig * math.sqrt(cx * k * k + cs), s)
    L2 = 0.5 * (cx * (A[0] - e["l2"] * P[0] * sig0) / sig0 ** 2 + cx * (A[-1] - e["l2"] * P[-1] * sig1) / sig1 ** 2 + side)
    a = math.sqrt(cs / cx); th = math.atan(k / a)
    thb = math.acos(e["rc"]) if edge else math.pi / 2 + th
    rims = e["a1"] * (thb * P[0] * math.sqrt(cx) / sig0 + (math.pi - thb) * P[-1] * math.sqrt(cx) / sig1) / (2 * math.pi)
    corners = e["asc"] * ncorner * 0.25 * math.sqrt(2 * cx * k * k + cs) * (s[-1] - s[0])
    faces = cx * (A[0] / sig0 ** 2 - A[-1] / sig1 ** 2) / (math.pi * math.sqrt(cs))
    lateral = -k * cx / (math.pi * math.sqrt(cs)) * np.trapezoid(P / sig, s)
    interior = -3.0 / (2 * math.pi * cs) * L3
    return [1.0, rims + corners + faces + lateral + interior, L2, L3]


def p_value_max(t, L):
    return min(1.0, 2 * sum(Lj * rj for Lj, rj in zip(L, rho_ec(t))))


def threshold(L, alpha=0.05):
    return optimize.brentq(lambda t: p_value_max(t, L) - alpha, 1.5, 10)


# ------------------------------------------------------------------ champ T(x, s)
def logV_at(pts, tree, x, sigma, tau=3.0, exclude=None):
    out = np.empty(len(x))
    for i, idx in enumerate(tree.query_ball_point(x, r=tau * sigma)):
        idx = np.asarray(idx, dtype=int)
        if exclude is not None:
            idx = idx[idx != exclude[i]]
        u = pts[idx] - x[i]
        r2 = np.einsum("ij,ij->i", u, u)
        w = np.exp(-r2 / (2 * sigma * sigma))
        B = w.sum()
        if B <= 0 or len(idx) < 3:
            out[i] = np.nan; continue
        Dv = (w[:, None] * u).sum(0) / B
        out[i] = math.log((w * r2).sum() / B - Dv @ Dv)
    return out


def scale_grid(rho, sig_max, r=0.5, nmin=30.0, step=math.log(2) / 4):
    sig0 = math.sqrt(nmin / (rho * 4 * math.pi))
    n = int(math.floor(math.log(sig_max / sig0) / step)) + 1
    return sig0 * np.exp(step * np.arange(max(n, 1)))


def field(pts, rho, sigmas, inside_fn, bbox, r=0.5, tau=3.0, spacing=0.5):
    """Retourne, pour chaque echelle, la grille de points et T sur cette grille."""
    tree = cKDTree(pts)
    res = []
    for sig in sigmas:
        K = null_constants(sig, sig / r, D, tau, rho)
        m = tau * sig / r
        hx = spacing * sig
        gx = np.arange(bbox[0] + m, bbox[1] - m + 1e-12, hx)
        gy = np.arange(bbox[2] + m, bbox[3] - m + 1e-12, hx)
        if len(gx) == 0 or len(gy) == 0:
            res.append((sig, np.empty((0, 2)), np.empty(0))); continue
        G = np.array(np.meshgrid(gx, gy, indexing="ij")).reshape(2, -1).T
        G = G[inside_fn(G, m)]
        if len(G) == 0:
            res.append((sig, G, np.empty(0))); continue
        lS = logV_at(pts, tree, G, sig, tau)
        lL = logV_at(pts, tree, G, sig / r, tau)
        T = (0.5 * (lL - lS) - K["z0"] - K["beta"]) / K["sZ"]
        res.append((sig, G, T))
    return res
