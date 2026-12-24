"""Figure : pour chaque jeu de donnees, les points et les zones ou |T| depasse le seuil EC
a l'echelle du maximum (rouge : concentration, T > seuil ; bleu : T < -seuil).
Usage : python3 -I figures_real.py <dossier des .rda> <sortie.png>"""
import sys
import warnings

warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ms_edge
from apply_real import window_geom, marks_col
from load_data import load, to_ppp

PANELS = [("bei", None, "a. Barro Colorado (Beilschmiedia)"),
          ("lansing", ("_", 3), "b. Lansing Woods (érables)"),
          ("clmfires", None, "c. Feux, Castille-La Manche"),
          ("nbfires", None, "d. Feux, Nouveau-Brunswick"),
          ("mucosa", None, "e. Muqueuse gastrique")]


def main():
    ddir, outp = sys.argv[1], sys.argv[2]
    fig, axes = plt.subplots(1, 5, figsize=(20, 4.6))
    for ax, (fname, filt, title) in zip(axes, PANELS):
        p = to_ppp(load(f"{ddir}/{fname}.rda", fname)[fname])
        pts = np.column_stack([p["x"], p["y"]])
        if filt:
            mk = marks_col(p, None if filt[0] == "_" else filt[0])
            pts = pts[np.asarray(mk) == filt[1]]
        W = window_geom(p)
        res = ms_edge.run(pts, W)
        t = res["t_star"]
        k = int(np.argmax([d["max_abs"] for d in res["per_scale"]]))
        sig, G, T, _, _ = res["res"][k]
        for g in getattr(W, "geoms", [W]):
            xs, ys = g.exterior.xy
            ax.plot(xs, ys, color="0.3", lw=0.8)
        ax.scatter(pts[:, 0], pts[:, 1], s=0.6, color="0.45", lw=0)
        ok = np.isfinite(T)
        pos = ok & (T > t); neg = ok & (T < -t)
        sz = 6 if len(G) < 3000 else 3
        ax.scatter(G[pos, 0], G[pos, 1], s=sz, color="#c0392b", alpha=0.55, lw=0)
        ax.scatter(G[neg, 0], G[neg, 1], s=sz, color="#2e6fb5", alpha=0.55, lw=0)
        ax.set_title(f"{title}\nσ = {sig:.3g}, max|T| = {res['max_abs']:.1f}, seuil {t:.2f}", fontsize=9)
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(outp, dpi=130)
    print("ok", outp)


if __name__ == "__main__":
    main()
