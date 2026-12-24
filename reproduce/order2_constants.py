"""Constantes de taille finie de l'ordre 2, par la methode delta au second ordre (sans simulation).
Var(Z) = g'Gg + sum g_i H_jk K_ijk + 1/2 tr(H G H G) + sum g_i G3_jkl G_ij G_kl + O(rho^-3)
k3(Z)  = sum g_i g_j g_k K_ijk + 3 sum g_i g_j H_kl G_ik G_jl + O(rho^-3)
ou G = Cov(S), K = 3e cumulant de S (Campbell), S = (B, Dx, Dy, A) aux echelles sigma et sigma/r.
On en deduit Var(T2) = 1 + a/N_S et asym(T2) = b/sqrt(N_S) (CSR, interieur)."""
import math, sys
import numpy as np
import sympy as sp


def constants(r=0.5, tau=3.0, h=0.02):
    sS, sL = 1.0, 1.0 / r
    R = tau * sL + 0.5 if np.isfinite(tau) else 8 * sL
    ax = np.arange(-R, R + h / 2, h)
    X, Y = np.meshgrid(ax, ax, indexing="ij"); X = X.ravel(); Y = Y.ravel(); R2 = X * X + Y * Y
    F = []
    for s in (sS, sL):
        w = np.exp(-R2 / (2 * s * s)) * ((R2 <= (tau * s) ** 2) if np.isfinite(tau) else 1.0)
        F += [w, w * X, w * Y, w * R2]
    F = np.array(F)
    mu = F.sum(1) * h * h
    G = (F @ F.T) * h * h
    K = np.einsum("in,jn,kn->ijk", F, F, F, optimize=True) * h * h
    # g symbolique
    v = sp.symbols("B1 X1 Y1 A1 B2 X2 Y2 A2")
    V1 = v[3] / v[0] - (v[1] ** 2 + v[2] ** 2) / v[0] ** 2
    V2 = v[7] / v[4] - (v[5] ** 2 + v[6] ** 2) / v[4] ** 2
    Z = sp.Rational(1, 2) * sp.log(V2) - sp.Rational(1, 2) * sp.log(V1)
    sub = dict(zip(v, mu))
    g = np.array([float(sp.diff(Z, a).subs(sub)) for a in v])
    H = np.array([[float(sp.diff(Z, a, b).subs(sub)) for b in v] for a in v])
    T3 = np.zeros((8, 8, 8))
    for i in range(8):
        for j in range(i, 8):
            dij = sp.diff(Z, v[i], v[j])
            for k in range(j, 8):
                val = float(sp.diff(dij, v[k]).subs(sub))
                for p in {(i, j, k), (i, k, j), (j, i, k), (j, k, i), (k, i, j), (k, j, i)}:
                    T3[p] = val
    L0 = g @ G @ g
    t1 = np.einsum("i,jk,ijk->", g, H, K)
    t2 = 0.5 * np.trace(H @ G @ H @ G)
    t3 = np.einsum("i,jkl,ij,kl->", g, T3, G, G)
    k3 = np.einsum("i,j,k,ijk->", g, g, g, K) + 3 * np.einsum("i,j,kl,ik,jl->", g, g, H, G, G)
    wS = F[0]; NS = (wS.sum() * h * h) ** 2 / ((wS ** 2).sum() * h * h)
    a = NS * (t1 + t2 + t3) / L0
    b = math.sqrt(NS) * k3 / L0 ** 1.5
    # verification des formes fermees au premier ordre (non tronque)
    kappa = 0.5; rho_sl = (2 * r / (1 + r * r)) ** 3
    NL = NS / r ** 2
    sZ2_closed = kappa / 4 * (1 / NS + 1 / NL - 2 * rho_sl / math.sqrt(NS * NL))
    return dict(NS=NS, sZ2=L0, sZ2_closed=sZ2_closed, a=a, b=b, parts=(t1 * NS / L0, t2 * NS / L0, t3 * NS / L0))


if __name__ == "__main__":
    for tau in (3.0, float("inf")):
        c = constants(tau=tau)
        print(f"tau={tau}: N_S={c['NS']:.3f} s_Z^2*N_S={c['sZ2']*c['NS']:.4f} (forme fermee non tronquee {c['sZ2_closed']*c['NS']:.4f}) "
              f"| a={c['a']:.3f} (termes {', '.join(f'{p:.3f}' for p in c['parts'])}) | b={c['b']:.3f}", flush=True)
