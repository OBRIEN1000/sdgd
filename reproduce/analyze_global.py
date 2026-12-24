import glob, math
import numpy as np
from scipy import optimize
from sdgd_global import ec_two_sided
fs = sorted(glob.glob("global_seed*.npz"))
M = np.concatenate([np.load(f)["maxes"] for f in fs])
D = np.concatenate([np.load(f)["diffs"] for f in fs])
side = float(np.load(fs[0])["side"])
l2 = D.var(ddof=1)
A, P = side**2, 4*side
t05 = optimize.brentq(lambda t: ec_two_sided(t, A, P, l2) - 0.05, 2, 8)
print(f"motifs={len(M)} cote={side:.2f} lambda2={l2:.0f} (sd(dT/dx)={math.sqrt(l2):.1f}, longueur de correlation ~ {1/math.sqrt(l2):.4f})")
print(f"seuil EC bilateral 5% : t={t05:.3f}")
for t in [t05, 3.5, 4.0]:
    emp = (M > t).mean(); se = math.sqrt(emp*(1-emp)/len(M))
    print(f"t={t:.2f}  EC predit={ec_two_sided(t,A,P,l2):.3f}  observe={emp:.3f} +/- {1.96*se:.3f}")
print("Bonferroni naif sur la grille donnerait t =", round(float(__import__('scipy').stats.norm.isf(0.025/ (int(round(side/0.0075))+1)**2)),3))
