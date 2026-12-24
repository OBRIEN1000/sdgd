# Reproducing the results of SDGD II

These are the research scripts, kept as they were run. They import the research versions of the
modules (`sdgd_edge.py`, `sdgd_count.py`, `sdgd_multiscale.py`, …) from this directory, not the
installed package; the package in `src/sdgd/_core` contains copies of the same modules. Run each
script from this directory. Most scripts print their results; the files in `results/` are those
outputs. Seeds are fixed in the scripts.

```bash
pip install numpy scipy shapely sympy rdata matplotlib
cd reproduce
python3 size_final.py --reps 300 --procs 4 > results/results_size_theory_complete.txt
```

## Data

The real data sets (bei, lansing, clmfires, nbfires, mucosa) come from the R package
**spatstat.data** (version 3.1-9, CRAN; Baddeley, Turner and Rubak). They are not redistributed
here. Download the source archive of spatstat.data from CRAN, extract it, and pass its `data/`
directory to the application scripts:

```bash
python3 -I apply_inhom.py /path/to/spatstat.data/data fig_inhom_v2.png
```

The `.rda` files are read with the Python package `rdata`.

## Scripts and outputs

| Paper | Script | Output in `results/` |
|---|---|---|
| Th. 1, Cor. 1, §5.2 (sampling law, 0.070 of the first paper) | `sdgd_null.py` | `results_main.txt` |
| §5.2 (finite-size table, superseded by Prop. 12) | `skew_table.py` | — |
| Prop. 12 (order-2 finite-size constants) | `order2_constants.py`, `order2_constants_mc.py` | `results_order2_constants.txt` |
| Th. 2, §5.3 (Euler characteristic, single window) | `sdgd_global.py`, `analyze_global.py` | `results_global.txt` |
| Prop. 9, §5.9 (curvature terms of L1) | `ec_curvature_check.py 0 80`, `ec_curvature_check.py 2 80` | `results_ec_curv0.txt`, `results_ec_curv2.txt` |
| Prop. 10, §5.9 (exact edge metric) | `edge_metric.py`, `edge_metric2.py`; `ec_edge_check.py 0 80`, `ec_edge_check.py 2 60` | `edge_constants.json`, `results_ec_edge0.txt`, `results_ec_edge2.txt` |
| §5.4 (size, step by step) | `sim_multiscale.py`, `sim_ms_edge.py`, `size_csr_proj.py`, `size_final.py` | `results_multiscale.txt`, `results_ms_edge*.txt`, `results_size_csr_proj.txt`, `results_size_final.txt`, `results_size_theory_complete.txt` |
| §5.5 (power, CSR background) | `sdgd_power.py`, `power_ms_edge.py`, `power_combo.py`, `power_refine.py` | `results_power*.txt` |
| §5.6 (inhomogeneous background) | `sim_inhom.py`, `sim_kinhom_refit.py` | `results_inhom_sim.txt`, `results_kinhom_refit.txt` |
| §5.7 (what order 2 sees; scan statistics) | `order2_battery.py`, `order2_vs_global.py`, `order2_sign.py`, `scan_compare.py` | `results_order2_*.txt`, `results_scan_compare.txt` |
| §5.8 (diagnostics) | `diag_edge.py`, `diag_grid.py`, `diag_tail.py`, `diag_refine.py`, `diag_inhom.py`, `test_edge.py` | `results_grid.txt`, `results_refine.txt` |
| §6.2 (applications, CSR null) | `apply_real.py`, `apply_real2.py`, `figures_real.py` | `results_real*.txt/json`, `fig_applications_v2.png` |
| §8.2 of the LaTeX version (applications under CSR, complete theory, English figure) | `apply_real2_en.py` | `results_real2_en.txt/json` |
| §6.3 (applications, inhomogeneous null) | `apply_inhom.py` | `results_inhom_real_v2.txt/json`, `fig_inhom_v2.png` |
| §8.3 of the LaTeX version (applications under the inhomogeneous null, complete theory, English figure) | `apply_inhom_en.py` | `results_inhom_real_en.txt/json` |

Competing methods (L function, quadrats, inhomogeneous K, Kulldorff scan, Worsley's discrete
local maxima) are in `competitors.py` and `scan_compare.py`. Comments and outputs of the research
scripts are in French.
