"""Verification par simulation des constantes analytiques a et b (order2_constants.py) :
Var(T2) = 1 + a/N_S et asym(T2) = b/sqrt(N_S), en un point interieur sous CSR, tau = 3, r = 1/2."""
import math, numpy as np
from scipy import stats
import order2_constants as OC

c = OC.constants(tau=3.0)
# recalcul de mu, Gamma par unite d'intensite et des derivees (reutilise la fonction interne)
import sympy as sp

def moments(tau=3.0, r=0.5, h=0.02):
    sS, sL = 1.0, 1.0 / r
    R = tau * sL + 0.5
    ax = np.arange(-R, R + h / 2, h)
    X, Y = np.meshgrid(ax, ax, indexing="ij"); X = X.ravel(); Y = Y.ravel(); R2 = X * X + Y * Y
    F = []
    for s in (sS, sL):
        w = np.exp(-R2 / (2 * s * s)) * (R2 <= (tau * s) ** 2)
        F += [w, w * X, w * Y, w * R2]
    F = np.array(F)
    return F.sum(1) * h * h, (F @ F.T) * h * h

mu1, G1 = moments()
v = sp.symbols("B1 X1 Y1 A1 B2 X2 Y2 A2")
V1 = v[3] / v[0] - (v[1] ** 2 + v[2] ** 2) / v[0] ** 2
V2 = v[7] / v[4] - (v[5] ** 2 + v[6] ** 2) / v[4] ** 2
Zs = sp.Rational(1, 2) * sp.log(V2) - sp.Rational(1, 2) * sp.log(V1)
gfun = sp.lambdify(v, [sp.diff(Zs, a) for a in v]); Hfun = sp.lambdify(v, [[sp.diff(Zs, a, b) for b in v] for a in v])
Zfun = sp.lambdify(v, Zs)
NS1 = c["NS"]  # N_S a rho = 1

rng = np.random.default_rng(2024)
print(f"analytique : a = {c['a']:.3f}, b = {c['b']:.3f}")
for NS in (30, 60, 120, 240, 480):
    rho = NS / NS1
    mu = rho * mu1; G = rho * G1
    g = np.array(gfun(*mu)); H = np.array(Hfun(*mu))
    Z0 = Zfun(*mu); beta = 0.5 * np.trace(H @ G); sZ = math.sqrt(g @ G @ g)
    T = []
    nrep = 40000; R6 = 6.0; area = math.pi * R6 * R6
    for _ in range(nrep // 2000):
        n = rng.poisson(rho * area, 2000)
        for k in n:
            rr = R6 * np.sqrt(rng.random(k)); th = 2 * math.pi * rng.random(k)
            x = rr * np.cos(th); y = rr * np.sin(th); r2 = rr * rr
            vals = []
            for s in (1.0, 2.0):
                w = np.exp(-r2 / (2 * s * s)) * (r2 <= (3 * s) ** 2)
                B = w.sum(); Dx = (w * x).sum(); Dy = (w * y).sum(); A = (w * r2).sum()
                vals.append((B, Dx, Dy, A))
            (B1, X1, Y1, A1), (B2, X2, Y2, A2) = vals
            Vs = A1 / B1 - (X1 * X1 + Y1 * Y1) / B1 ** 2; Vl = A2 / B2 - (X2 * X2 + Y2 * Y2) / B2 ** 2
            T.append((0.5 * math.log(Vl / Vs) - Z0 - beta) / sZ)
    T = np.array(T)
    var = T.var(); sk = stats.skew(T)
    print(f"N_S={NS:4d} : moyenne {T.mean():+.4f} | Var {var:.4f} -> a_hat = {(var-1)*NS:.2f} (analytique {c['a']:.2f}) "
          f"| asym {sk:+.4f} -> b_hat = {sk*math.sqrt(NS):.2f} (analytique {c['b']:.2f})", flush=True)
