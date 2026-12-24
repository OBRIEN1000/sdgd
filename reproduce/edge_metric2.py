"""Constantes de bord exactes (CSR, demi-plan, noyau non tronque) : l3 (volume), l2 (faces d'echelle),
a2 (face laterale), a1 (longueur des aretes de bord), pour l'ordre 0 et l'ordre 2."""
import math, numpy as np, json
import edge_metric as E
res = {}
for order in (0, 2):
    Lin = E.metric(order, 50.0)
    ds = np.arange(0.0, 8.01, 0.2); r3 = []; r2 = []
    for d in ds:
        L = E.metric(order, d)
        r3.append(math.sqrt(max(np.linalg.det(L), 0) / np.linalg.det(Lin)))
        r2.append(math.sqrt(max(L[0, 0] * L[1, 1] - L[0, 1] ** 2, 0) / (Lin[0, 0] * Lin[1, 1])))
    L0 = E.metric(order, 0.0)
    out = dict(l3=float(-np.trapezoid(np.array(r3) - 1, ds)), l2=float(-np.trapezoid(np.array(r2) - 1, ds)),
               a2=math.sqrt((L0[1, 1] * L0[2, 2] - L0[1, 2] ** 2) / (Lin[1, 1] * Lin[2, 2])),
               a1=math.sqrt(L0[1, 1] / Lin[1, 1]), cross_1s_at_edge=float(L0[0, 2] / math.sqrt(L0[0, 0] * L0[2, 2])))
    res[order] = out
    print(f"ordre {order}: " + ", ".join(f"{k} = {v:.3f}" for k, v in out.items()), flush=True)
json.dump(res, open("edge_constants.json", "w"), indent=1)
