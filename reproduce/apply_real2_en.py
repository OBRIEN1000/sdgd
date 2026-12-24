"""Version finale des applications : champ d'ordre 0 (comptage local) et d'ordre 2 (contraste de variance),
corriges des bords et de l'asymetrie, seuils par caracteristique d'Euler, test combine (Bonferroni).
Reprend les p-valeurs des concurrents (fonction L, quadrats) de results_real.json (memes donnees, meme graine).
Usage : python3 -I apply_real2.py <dossier des .rda> <figure.png>"""
import json, math, sys, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import ms_edge
import sdgd_multiscale as ms
import sdgd_count as C
from apply_real import CASES, window_geom, marks_col
from load_data import load, to_ppp

FIG = {"bei": "a. Barro Colorado (Beilschmiedia)", "lansing_maple": "b. Lansing Woods (maples)",
       "clmfires_all": "c. Fires, Castilla-La Mancha", "nbfires": "d. Fires, New Brunswick",
       "mucosa_all": "e. Gastric mucosa"}


def lk(W, sig, areas, cx, cs):
    if len(sig) == 1:
        lam = cx / sig[0] ** 2
        return [1.0, 0.5 * W.length * math.sqrt(lam), areas[0] * lam, 0.0]
    af = lambda s: float(np.interp(math.log(s), np.log(sig), areas))
    return ms.lkc(af, lambda s: W.length, ms_edge.ncorner_eff(W), sig[0], sig[-1], cx, cs, 0.0)


def main():
    ddir, figp = sys.argv[1], sys.argv[2]
    old = {r["key"]: r for r in json.load(open("results_real.json"))}
    cache, out, lines, figdata = {}, [], [], {}
    for key, fname, title, unit, filt in CASES:
        t0 = time.time()
        if fname not in cache:
            cache[fname] = to_ppp(load(f"{ddir}/{fname}.rda", fname)[fname])
        p = cache[fname]
        pts = np.column_stack([p["x"], p["y"]])
        if filt is not None:
            mk = marks_col(p, None if filt[0] == "_" else filt[0])
            pts = pts[np.asarray(mk) == filt[1]]
        W = window_geom(p)
        rho = len(pts) / W.area
        sig = ms_edge.scale_range(W, rho)
        res = C.fields(pts, W, rho, sig)
        areas = [a for *_, a in res]
        L0 = lk(W, sig, areas, C.CX0, C.CS0); L2 = lk(W, sig, areas, ms_edge.CX, ms_edge.CS)
        t0s = ms.threshold(L0); t2s = ms.threshold(L2)
        mx0 = [float(np.nanmax(np.abs(a))) for _, _, a, _, _ in res]
        mx2 = [float(np.nanmax(np.abs(b))) for _, _, _, b, _ in res]
        p0 = ms.p_value_max(max(mx0), L0) if max(mx0) > 1.5 else 1.0
        p2 = ms.p_value_max(max(mx2), L2) if max(mx2) > 1.5 else 1.0
        pc = min(1.0, 2 * min(p0, p2))
        k0 = int(np.argmax(mx0)); k2 = int(np.argmax(mx2))
        per = []
        for (s, G, A0, A2, _) in res:
            per.append(dict(sigma=float(s), f0pos=float(np.mean(A0 > t0s)), f0neg=float(np.mean(A0 < -t0s)),
                            f2pos=float(np.mean(A2 > t2s)), f2neg=float(np.mean(A2 < -t2s))))
        rec = dict(key=key, title=title, unit=unit, n=int(len(pts)), sig_min=float(sig[0]), sig_max=float(sig[-1]),
                   nsc=len(sig), t0=t0s, t2=t2s, max0=max(mx0), max2=max(mx2), p0=p0, p2=p2, p_comb=pc,
                   best0=float(sig[k0]), best2=float(sig[k2]), L_p=old[key]["L_p"], quadrat_p=old[key]["quadrat_p"],
                   per_scale=per)
        out.append(rec)
        line = (f"{key:22s} n={len(pts):5d} sigma {sig[0]:.3g}-{sig[-1]:.3g} ({len(sig)}) | ordre0 max={max(mx0):.2f} "
                f"seuil={t0s:.2f} p={p0:.2g} a sigma={sig[k0]:.3g} | ordre2 max={max(mx2):.2f} seuil={t2s:.2f} "
                f"p={p2:.2g} a sigma={sig[k2]:.3g} | combine p={pc:.2g} | L p={rec['L_p']:.2f} quadrats p={rec['quadrat_p']:.2g} "
                f"({time.time()-t0:.0f}s)")
        print(line, flush=True); lines.append(line)
        for d in per:
            l2 = (f"    sigma={d['sigma']:.3g}: ordre0 + {100*d['f0pos']:.1f} % / - {100*d['f0neg']:.1f} % ; "
                  f"ordre2 + {100*d['f2pos']:.1f} % / - {100*d['f2neg']:.1f} %")
            lines.append(l2)
        if key in FIG:
            figdata[key] = (W, pts, res[k0], res[k2], t0s, t2s)
    json.dump(out, open("results_real2_en.json", "w"), indent=1)
    open("results_real2_en.txt", "w").write("\n".join(lines) + "\n")
    fig, axes = plt.subplots(2, 5, figsize=(20, 8.4))
    for j, key in enumerate(FIG):
        W, pts, r0, r2, t0s, t2s = figdata[key]
        for i, (rr, idx, tt, lab) in enumerate(((r0, 2, t0s, "order 0"), (r2, 3, t2s, "order 2"))):
            ax = axes[i, j]
            s, G = rr[0], rr[1]; T = rr[idx]
            for g in getattr(W, "geoms", [W]):
                xs, ys = g.exterior.xy; ax.plot(xs, ys, color="0.3", lw=0.8)
            ax.scatter(pts[:, 0], pts[:, 1], s=0.6, color="0.45", lw=0)
            sz = 6 if len(G) < 3000 else 3
            ax.scatter(G[T > tt, 0], G[T > tt, 1], s=sz, color="#c0392b", alpha=0.55, lw=0)
            ax.scatter(G[T < -tt, 0], G[T < -tt, 1], s=sz, color="#2e6fb5", alpha=0.55, lw=0)
            ax.set_title(f"{FIG[key]} : {lab}\nσ = {s:.3g}, threshold {tt:.2f}", fontsize=9)
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout(); fig.savefig(figp, dpi=120)
    print("figure", figp)


if __name__ == "__main__":
    main()
