"""Filaments et anneaux (meme nombre de points) : L global (enveloppe, 39 simulations) et quadrats 8 x 8,
a comparer aux ordres 0 et 2 de order2_battery.py (memes motifs : memes graines).
On ajoute des versions plus faibles (4 structures au lieu de 10). Usage : python3 order2_vs_global.py --reps 40"""
import argparse, time
from multiprocessing import Pool
import numpy as np
import order2_battery as B
from competitors import L_test, quadrat_test

EXTRA = {"filaments 4 x R=0.06": lambda r: B.rearrange(r, B.csr(r), 4, 0.06, "line"),
         "anneaux 4 x R=0.05": lambda r: B.rearrange(r, B.csr(r), 4, 0.05, "ring")}
ALL = dict(B.SCEN); ALL.update(EXTRA)
NAMES = ["filaments 10 x R=0.06", "anneaux 10 x R=0.05", "filaments 4 x R=0.06", "anneaux 4 x R=0.05"]


def one(args):
    name, seed, full = args
    rng = np.random.default_rng(seed); pts = ALL[name](rng)
    rs = np.linspace(0.01, 0.12, 12)
    _, pL = L_test(pts, B.W, rs, nsim=39, seed=seed)
    pq = quadrat_test(pts, B.W)
    pq = pq[1] if isinstance(pq, tuple) else pq
    out = [pL <= 0.05, pq < 0.05]
    if full:
        o = B.run(pts, "csr"); out += list(o)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--reps", type=int, default=40); ap.add_argument("--procs", type=int, default=4)
    a = ap.parse_args()
    with Pool(a.procs) as p:
        for name in NAMES:
            si = list(ALL).index(name); full = name in EXTRA; t0 = time.time()
            R = np.array(p.map(one, [(name, 610000 + si * 1000 + i, full) for i in range(a.reps)]), dtype=float).mean(0)
            extra = f" | SDGD CSR o0 {R[2]:.2f} o2 {R[3]:.2f}" if full else ""
            print(f"{name:24s} n={a.reps} | L global {R[0]:.2f} | quadrats {R[1]:.2f}{extra} ({time.time()-t0:.0f}s)", flush=True)
