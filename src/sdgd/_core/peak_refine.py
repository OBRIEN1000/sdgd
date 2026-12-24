"""Correction de la grille discrete : on affine le maximum de |T| par une parabole dans chaque direction
(x, y, log-echelle) autour des meilleurs maxima de grille. Le max continu du champ depasse le max sur grille ;
pour un champ lisse T(u) ~ T* - 1/2 (u-u*)' H (u-u*), le sommet d'une parabole a 3 points
(a, b, c) espaces de d vaut b + (a - c)^2 / (8 (2b - a - c))."""
import numpy as np
from scipy.spatial import cKDTree


def _vertex(a, b, c):
    den = 2 * b - a - c
    if not np.isfinite(a + b + c) or den <= 1e-9:
        return 0.0
    return min((a - c) ** 2 / (8 * den), 0.5 * den)   # gain borne : le sommet reste entre les points


def refined_max(res, idx, top=20):
    """res : sortie de fields_inhom / C.fields ; idx 2 (ordre 0) ou 3 (ordre 2). Renvoie max |T| affine."""
    trees = [cKDTree(r[1]) if len(r[1]) else None for r in res]
    cands = []
    for k, r in enumerate(res):
        T = np.abs(r[idx])
        if len(T) == 0:
            continue
        for j in np.argsort(T)[-top:]:
            cands.append((T[j], k, j))
    cands.sort(reverse=True)
    best = cands[0][0] if cands else 0.0
    for v, k, j in cands[:top]:
        sig, G = res[k][0], res[k][1]
        T = res[k][idx]; s = np.sign(T[j]); x = G[j]
        d = np.min(np.linalg.norm(G - x, axis=1)[np.linalg.norm(G - x, axis=1) > 0])
        gain = 0.0
        for e in (np.array([d, 0.0]), np.array([0.0, d])):
            dd, ii = trees[k].query([x - e, x + e])
            if max(dd) > 0.1 * d:
                continue
            gain += _vertex(s * T[ii[0]], v, s * T[ii[1]])
        if 0 < k < len(res) - 1 and trees[k - 1] is not None and trees[k + 1] is not None:
            dm, im = trees[k - 1].query(x); dp, ip = trees[k + 1].query(x)
            if dm < 0.3 * d and dp < 0.3 * d:
                gain += _vertex(s * res[k - 1][idx][im], v, s * res[k + 1][idx][ip])
        best = max(best, v + gain)
    return best
