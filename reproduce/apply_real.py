"""
Application du test multi-echelle SDGD (corrige des bords) et de deux concurrents a cinq jeux de donnees
publics du package R spatstat.data (version 3.1-9, licence GPL >= 2), lus sans R.
Usage : python3 -I apply_real.py <dossier des .rda>   (sorties : results_real.txt, results_real.json)
"""
import json
import math
import sys
import time
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])

import numpy as np
from shapely.geometry import Polygon, box
from shapely.ops import unary_union

import ms_edge
from competitors import L_test, quadrat_test
from load_data import load, to_ppp


def window_geom(p):
    if p["wtype"] == "rectangle":
        return box(p["xrange"][0], p["yrange"][0], p["xrange"][1], p["yrange"][1])
    polys = [Polygon(c).buffer(0) for c in p["polys"]]
    ccw = [Polygon(c).exterior.is_ccw for c in p["polys"]]
    g = unary_union([pl for pl, o in zip(polys, ccw) if o])
    for pl, o in zip(polys, ccw):
        if not o:
            g = g.difference(pl)
    return g


def marks_col(p, col=None):
    m = p["marks"]
    if m is None:
        return None
    if col is not None:
        return np.asarray(m[col])
    return np.asarray(m)


CASES = [
    # (cle, fichier, titre, unite, filtre de marques)
    ("bei", "bei", "Foret tropicale de Barro Colorado : Beilschmiedia pendula", "m", None),
    ("lansing_all", "lansing", "Foret de Lansing Woods : tous les arbres", "x 924 pieds", None),
    ("lansing_hickory", "lansing", "Lansing Woods : caryers (hickory)", "x 924 pieds", ("_", 2)),
    ("lansing_maple", "lansing", "Lansing Woods : erables (maple)", "x 924 pieds", ("_", 3)),
    ("clmfires_all", "clmfires", "Feux de forets de Castille-La Manche 1998-2007 : tous", "km", None),
    ("clmfires_lightning", "clmfires", "Castille-La Manche : feux dus a la foudre", "km", ("cause", 1)),
    ("clmfires_intentional", "clmfires", "Castille-La Manche : feux intentionnels", "km", ("cause", 3)),
    ("nbfires", "nbfires", "Feux de forets du Nouveau-Brunswick 1987-2003", "km", None),
    ("mucosa_all", "mucosa", "Muqueuse gastrique : toutes les cellules", "unite d'image", None),
]


def main():
    ddir = sys.argv[1]
    cache = {}
    out_json = []
    lines = []
    for key, fname, title, unit, filt in CASES:
        t0 = time.time()
        if fname not in cache:
            cache[fname] = to_ppp(load(f"{ddir}/{fname}.rda", fname)[fname])
        p = cache[fname]
        pts = np.column_stack([p["x"], p["y"]])
        if filt is not None:
            col, val = filt
            mk = marks_col(p, None if col == "_" else col)
            pts = pts[np.asarray(mk) == val]
        W = window_geom(p)
        inside = np.array([True] * len(pts))
        res = ms_edge.run(pts, W)
        sig = res["sigmas"]
        rs = np.linspace(sig[0] / 2, min(W.bounds[2] - W.bounds[0], W.bounds[3] - W.bounds[1]) / 5, 15)
        Lobs, Lp = L_test(pts, W, rs, nsim=99, seed=1)
        qchi, qp = quadrat_test(pts, W)
        best = max(res["per_scale"], key=lambda d: d["max_abs"])
        rec = dict(key=key, title=title, unit=unit, n=int(len(pts)), area=W.area, rho=res["rho"],
                   sigma_min=float(sig[0]), sigma_max=float(sig[-1]), nscales=int(len(sig)),
                   t_star=res["t_star"], max_abs=res["max_abs"], p_ms=res["p_value"],
                   best_sigma=best["sigma"], L_p=Lp, quadrat_p=qp,
                   per_scale=[{k: (float(v) if not isinstance(v, int) else v) for k, v in d.items()} for d in res["per_scale"]])
        out_json.append(rec)
        line = (f"{key:22s} n={len(pts):5d} echelles {sig[0]:.3g}-{sig[-1]:.3g} {unit} ({len(sig)}) | "
                f"max|T|={res['max_abs']:.2f} seuil={res['t_star']:.2f} p_EC={res['p_value']:.2g} "
                f"echelle du max={best['sigma']:.3g} | L global p={Lp:.2f} | quadrats p={qp:.2g} ({time.time()-t0:.0f}s)")
        print(line, flush=True)
        lines.append(line)
        for d in res["per_scale"]:
            l2 = (f"    sigma={d['sigma']:.3g}: max|T|={d['max_abs']:.2f}, zone T>seuil {100*d['frac_pos']:.1f} %, "
                  f"T<-seuil {100*d['frac_neg']:.1f} %, points testes {d['npts']}")
            print(l2, flush=True); lines.append(l2)
    with open("results_real.json", "w") as f:
        json.dump(out_json, f, indent=1)
    with open("results_real.txt", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
