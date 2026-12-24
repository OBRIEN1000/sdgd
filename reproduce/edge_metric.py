"""Metrique induite exacte pres d'un bord rectiligne (CSR, d = 2, tau = 3), ordre 0 et ordre 2.
Le champ normalise T_v = sum_j psi_v(x_j) - E a variance 1 en tout v = (x1, x2, s) ; sa metrique est
Lambda = int grad_v psi grad_v psi^T Lambda(u) du (Campbell), calculee par differences finies en v.
On compare sqrt(det Lambda) a sa valeur interieure c_x sqrt(c_s)/sigma^2 en fonction de la distance au bord,
et on en deduit les longueurs exces l3 (pour L3) et l2 (pour la face laterale de L2)."""
import math, numpy as np, sympy as sp

h = 0.04; TAU = 6.0; R = TAU * 2.0 + 0.3  # noyau pratiquement non tronque : la troncature a 3 sigma rend le champ non derivable
ax = np.arange(-R, R + h / 2, h)
U1, U2 = np.meshgrid(ax, ax, indexing="ij")

v = sp.symbols("B1 X1 Y1 A1 B2 X2 Y2 A2")
V1 = v[3] / v[0] - (v[1] ** 2 + v[2] ** 2) / v[0] ** 2
V2 = v[7] / v[4] - (v[5] ** 2 + v[6] ** 2) / v[4] ** 2
Zs = sp.Rational(1, 2) * sp.log(V2) - sp.Rational(1, 2) * sp.log(V1)
gfun = sp.lambdify(v, [sp.diff(Zs, a) for a in v])

def feats(x1, x2, s):
    """8 fonctions noyau evaluees en u - x (x = (x1, x2)), sigma = e^s (echelles sigma et 2 sigma)."""
    sig = math.exp(s); out = []
    du1 = U1 - x1; du2 = U2 - x2; r2 = du1 ** 2 + du2 ** 2
    for sc in (sig, 2 * sig):
        w = np.exp(-r2 / (2 * sc * sc)) * (r2 <= (TAU * sc) ** 2)
        out += [w, w * du1, w * du2, w * r2]
    return out

def psi(order, x1, x2, s, mask):
    F = feats(x1, x2, s)
    if order == 0:
        w = F[0]; return w / math.sqrt((w * w * mask).sum() * h * h)
    mu = [(f * mask).sum() * h * h for f in F]
    g = np.array(gfun(*mu))
    lin = sum(gk * f for gk, f in zip(g, F))
    lin = lin - 0.0  # centrage sans effet sur la metrique
    sZ = math.sqrt((lin * lin * mask).sum() * h * h)
    return lin / sZ

def metric(order, delta, eps=0.02):
    """Point a distance delta du bord u1 = delta (fenetre u1 < delta), sigma = 1."""
    mask = (U1 < delta).astype(float)
    p0 = psi(order, 0.0, 0.0, 0.0, mask)
    grads = []
    for dv in ((eps, 0, 0), (0, eps, 0), (0, 0, eps)):
        pp = psi(order, *dv, mask); pm = psi(order, *[-a for a in dv], mask)
        grads.append((pp - pm) / (2 * eps))
    L = np.array([[(gi * gj * mask).sum() * h * h for gj in grads] for gi in grads])
    return L

if __name__ == "__main__":
    for order, (cx, cs) in ((0, (0.5, 1.0)), (2, (1.7431, 5.9945))):
        L_in = metric(order, 50.0)
        ref = math.sqrt(np.linalg.det(L_in))
        print(f"ordre {order}: interieur diag = {np.diag(L_in).round(4)} (theorie {cx}, {cx}, {cs}), sqrt det = {ref:.4f} (theorie {cx*math.sqrt(cs):.4f})", flush=True)
        ds = np.arange(0.0, 7.01, 0.25); rat = []
        for d in ds:
            L = metric(order, d)
            rat.append(math.sqrt(max(np.linalg.det(L), 0)) / ref)
            if abs(d - round(d)) < 1e-9:
                print(f"   distance {d:.0f} sigma : diag/interieur = {(np.diag(L)/np.diag(L_in)).round(3)}, sqrt det / interieur = {rat[-1]:.3f}", flush=True)
        rat = np.array(rat)
        l3 = np.trapezoid(rat - 1, ds)
        # face laterale : element d'aire sqrt(Lambda_22 Lambda_ss - Lambda_2s^2) au bord
        L0 = metric(order, 0.0)
        face = math.sqrt(L0[1, 1] * L0[2, 2] - L0[1, 2] ** 2) / math.sqrt(L_in[1, 1] * L_in[2, 2])
        print(f"   excès l3 = {l3:+.3f} sigma (L3 change de c_x sqrt(c_s) l3 int P/sigma ds) ; aire laterale au bord x {face:.3f}", flush=True)
