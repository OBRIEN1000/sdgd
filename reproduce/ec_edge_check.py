"""Verification des volumes intrinseques exacts avec bord : champ gaussien limite d'un processus de Poisson
restreint a une fenetre carree W (bruit blanc nul hors de W), normalise exactement en chaque point
(ordre 0 : variance de Campbell ; ordre 2 : champ linearise de la methode delta, normalise par s_Z(x)),
evalue jusqu'au bord de W. On compare E chi(excursion) aux volumes intrinseques avec et sans constantes de bord."""
import math, sys, numpy as np
import sympy as sp
import ec_curvature_check as E
import sdgd_multiscale as ms

def fhat_list(n, sig, r=0.5):
    """TF des 8 noyaux f_k(u) (w, w u1, w u2, w |u|^2 aux echelles sig, sig/r), noyaux centres en 0."""
    ax = np.fft.fftfreq(n) * n
    X, Y = np.meshgrid(ax, ax, indexing="ij"); R2 = X * X + Y * Y
    out = []
    for s in (sig, sig / r):
        w = np.exp(-R2 / (2 * s * s))
        for f in (w, w * X, w * Y, w * R2):
            out.append(np.fft.fft2(f))
    return out

def corr(a_hat, b_hat):  # (f star b)(x) = sum_u f(u - x) b(u) : correlation
    return np.real(np.fft.ifft2(np.conj(a_hat) * b_hat))

if __name__ == "__main__":
    order = int(sys.argv[1]); nrep = int(sys.argv[2]); n = 512; side = 384; m0 = (n - side) // 2
    mask = np.zeros((n, n)); mask[m0:m0 + side, m0:m0 + side] = 1.0
    Mh = np.fft.fft2(mask)
    if order == 0:
        cx, cs = 0.5, 1.0; sig0, sig1, nsc = 4.0, 16.0, 33
    else:
        cx, cs = 1.7431, 5.9945; sig0, sig1, nsc = 4.0, 10.0, 31
    sigs = np.exp(np.linspace(math.log(sig0), math.log(sig1), nsc))
    sl = slice(m0, m0 + side)
    v = sp.symbols("B1 X1 Y1 A1 B2 X2 Y2 A2")
    V1 = v[3] / v[0] - (v[1] ** 2 + v[2] ** 2) / v[0] ** 2
    V2 = v[7] / v[4] - (v[5] ** 2 + v[6] ** 2) / v[4] ** 2
    gfun = sp.lambdify(v, [sp.diff(sp.Rational(1, 2) * (sp.log(V2) - sp.log(V1)), a) for a in v])
    pre = []
    for s in sigs:
        F = fhat_list(n, s)
        if order == 0:
            nrm = np.sqrt(corr(np.fft.fft2(np.real(np.fft.ifft2(F[0])) ** 2), Mh))[sl, sl]
            pre.append((F[:1], [np.ones_like(nrm)], nrm))
        else:
            fr = [np.real(np.fft.ifft2(f)) for f in F]
            mu = [corr(f, Mh)[sl, sl] for f in F]
            g = np.array(gfun(*mu))  # 8 x side x side
            G = np.zeros((side, side))
            for i in range(8):
                for j in range(i, 8):
                    cij = corr(np.fft.fft2(fr[i] * fr[j]), Mh)[sl, sl]
                    G += (2 if i != j else 1) * g[i] * g[j] * cij
            pre.append((F, list(g), np.sqrt(G)))
    rng = np.random.default_rng(11 + order)
    ts = [1.0, 2.0, 3.0, 3.5]; ecs = {t: [] for t in ts}
    for rep in range(nrep):
        Wn = np.fft.fft2(rng.standard_normal((n, n)) * mask)
        Fd = np.empty((side, side, nsc), dtype=np.float32)
        for i, (Fk, gk, nrm) in enumerate(pre):
            acc = np.zeros((side, side))
            for f, gg in zip(Fk, gk):
                acc += gg * corr(f, Wn)[sl, sl]
            Fd[:, :, i] = acc / nrm
        if rep == 0:
            print(f"ordre {order}: variance (controle) {Fd.var():.3f} ; au bord {Fd[0].var():.3f}", flush=True)
        for t in ts:
            ecs[t].append(E.euler_char(Fd >= t))
    A, P = (side - 1) ** 2, 4 * (side - 1)
    Ls = {}
    for lab, ed in (("interieure seule", False), ("bord exact", True)):
        ms.EDGE_EXACT = ed
        Ls[lab] = ms.lkc(lambda s: A, lambda s: P, 4, sig0, sig1, cx, cs, 0.0)
        print(f"  L ({lab}) = {[round(x, 1) for x in Ls[lab]]}")
    print(f"ordre {order}, {nrep} champs, fenetre {side}x{side}, sigma {sig0}-{sig1}")
    for t in ts:
        mobs = np.mean(ecs[t]); se = np.std(ecs[t]) / math.sqrt(nrep)
        ex = {k: sum(a * b for a, b in zip(L, E.rho_ec(t))) for k, L in Ls.items()}
        print(f"  t={t}: observe {mobs:8.2f} +/- {se:5.2f} | " + " | ".join(f"{k} {x:8.2f}" for k, x in ex.items()), flush=True)
