"""Verification de la formule de la caracteristique d'Euler sur l'espace position x echelle.
Champ gaussien limite exact : bruit blanc lisse (ordre 0 : noyau gaussien ; ordre 2 : noyau d'influence
phi_{sigma/r} - phi_sigma), normalise a variance 1, sur une grille fine. On compare la moyenne de la
caracteristique d'Euler des ensembles d'excursion (complexe cubique, sommets) aux formules
L1 sans courbure (premier jet de l'article) et L1 avec les termes de courbure hyperbolique."""
import math, sys, numpy as np
from scipy.stats import norm

def kernel_hat(n, sigma, order, r=0.5, d=2):
    f = np.fft.fftfreq(n) * 2 * math.pi
    KX, KY = np.meshgrid(f, f, indexing="ij"); k2 = KX ** 2 + KY ** 2
    def g(s):  # TF de w_s(u) = exp(-|u|^2/2s^2)
        return 2 * math.pi * s * s * np.exp(-s * s * k2 / 2)
    def phi(s):  # TF de w_s(u)(|u|^2 - d s^2)/(d s^2 * 2 pi s^2)  (|u|^2 w <-> -Laplacien en frequence)
        G = g(s)
        u2w = G * (2 * s * s - s ** 4 * k2)  # TF de |u|^2 w_s : s^2 (2 s^2 - s^4 k^2)... calcule ci-dessous
        u2w = 2 * math.pi * s * s * np.exp(-s * s * k2 / 2) * (d * s * s - s ** 4 * k2)
        return (u2w - d * s * s * G) / (d * s * s * 2 * math.pi * s * s)
    if order == 0:
        return g(sigma)
    return phi(sigma / r) - phi(sigma)

def euler_char(B):
    """Caracteristique d'Euler (complexe cubique des sommets) d'un tableau booleen 3D."""
    B = B.astype(np.int8)
    V = B.sum()
    E = (B[1:] & B[:-1]).sum() + (B[:, 1:] & B[:, :-1]).sum() + (B[:, :, 1:] & B[:, :, :-1]).sum()
    def sq(a, ax1, ax2):
        s1 = [slice(None)] * 3; s2 = [slice(None)] * 3
        def sl(i, j):
            idx = [slice(None)] * 3
            idx[ax1] = slice(1, None) if i else slice(None, -1)
            idx[ax2] = slice(1, None) if j else slice(None, -1)
            return a[tuple(idx)]
        return (sl(0, 0) & sl(0, 1) & sl(1, 0) & sl(1, 1)).sum()
    F = sq(B, 0, 1) + sq(B, 0, 2) + sq(B, 1, 2)
    C = B[:-1, :-1, :-1]
    for i in (0, 1):
        for j in (0, 1):
            for k in (0, 1):
                C = C & B[i:B.shape[0] - 1 + i, j:B.shape[1] - 1 + j, k:B.shape[2] - 1 + k]
    return int(V) - int(E) + int(F) - int(C.sum())

def rho_ec(t):
    e = math.exp(-t * t / 2)
    return [norm.sf(t), e / (2 * math.pi), t * e / (2 * math.pi) ** 1.5, (t * t - 1) * e / (2 * math.pi) ** 2]

def lkc_box(A, P, s0, s1, cx, cs, curv):
    sig0, sig1 = math.exp(s0), math.exp(s1)
    L3 = cx * math.sqrt(cs) * A * 0.5 * (sig0 ** -2 - sig1 ** -2)
    L2 = 0.5 * (cx * A / sig0 ** 2 + cx * A / sig1 ** 2 + math.sqrt(cx * cs) * P * 0.5 * 2 * (s1 - s0) / 1.0 * 0 + math.sqrt(cx * cs) * P * (1 / sig0 - 1 / sig1))
    L1 = 0.25 * math.sqrt(cx) * P * (1 / sig0 + 1 / sig1) + math.sqrt(cs) * (s1 - s0)
    if curv:
        L1 += cx * A * (sig0 ** -2 - sig1 ** -2) / (math.pi * math.sqrt(cs)) - 3 / (2 * math.pi * cs) * L3
    return [1.0, L1, L2, L3]

if __name__ == "__main__":
    order = int(sys.argv[1]); nrep = int(sys.argv[2])
    n = 512
    if order == 0:
        cx, cs = 0.5, 1.0; sig0, sig1, nsc = 4.0, 16.0, 33; margin = 3 * 16
    else:
        cx, cs = 1.7431, 5.9945; sig0, sig1, nsc = 4.0, 10.0, 41; margin = 3 * 20
    sigs = np.exp(np.linspace(math.log(sig0), math.log(sig1), nsc))
    K = [kernel_hat(n, s, order) for s in sigs]
    norms = [math.sqrt((np.abs(k) ** 2).sum() / n / n) for k in K]
    rng = np.random.default_rng(7 + order)
    ts = [1.0, 2.0, 3.0, 3.5]
    sl = slice(margin, n - margin)
    side = n - 2 * margin
    A, P = (side - 1) ** 2, 4 * (side - 1)
    ecs = {t: [] for t in ts}
    for rep in range(nrep):
        Wn = np.fft.fft2(rng.standard_normal((n, n)))
        F = np.empty((side, side, nsc), dtype=np.float32)
        for i, (k, nm) in enumerate(zip(K, norms)):
            F[:, :, i] = np.real(np.fft.ifft2(Wn * k))[sl, sl] / nm
        for t in ts:
            ecs[t].append(euler_char(F >= t))
        if rep == 0:
            print(f"ordre {order}: variance du champ (controle) {F.var():.3f}", flush=True)
    s0, s1 = math.log(sig0), math.log(sig1)
    for curv in (False, True):
        L = lkc_box(A, P, s0, s1, cx, cs, curv)
        print(f"  L = {[round(x, 1) for x in L]} ({'avec' if curv else 'sans'} courbure)")
    print(f"ordre {order}, {nrep} champs, fenetre {side}x{side} pixels, sigma {sig0}-{sig1}")
    for t in ts:
        m = np.mean(ecs[t]); se = np.std(ecs[t]) / math.sqrt(nrep)
        ex = [sum(a * b for a, b in zip(lkc_box(A, P, s0, s1, cx, cs, c), rho_ec(t))) for c in (False, True)]
        print(f"  t={t}: E chi observe {m:8.2f} +/- {se:5.2f} | formule sans courbure {ex[0]:8.2f} | avec courbure {ex[1]:8.2f}", flush=True)
