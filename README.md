# sdgd — simulation-free multi-scale local inference for spatial point patterns

`sdgd` locates and characterises local departures from a Poisson null hypothesis in a planar
point pattern, simultaneously over positions and scales, without Monte Carlo simulation.

It is the reference implementation of

> M. Kabanga Ntolo and H. Mwanza Lubukayi, *SDGD II: simulation-free multi-scale local inference
> for point patterns* (2026), a sequel to
> H. Mwanza Lubukayi and M. Kabanga Ntolo, *Locally calibrated and mesh-free inference for spatial
> point distributions: closed-form null, contamination law, and detectability threshold*,
> [arXiv:2609.16497](https://arxiv.org/abs/2609.16497).

## Method in brief

Two local fields are computed with a Gaussian kernel at every position x and scale σ of a
range of scales:

* **order 0**, a weighted count, which detects local excesses and deficits of points;
* **order 2**, the log-ratio of the local dispersions at scales σ and 2σ, which detects
  rearrangements that leave the count unchanged (rings, filaments, compression). Its sign
  separates concentrations (T > 0) from hollows (T < 0).

Their null moments are exact Campbell integrals over the observation window, so edges need no
buffer. Under an inhomogeneous null the log-linear intensity is fitted by maximum likelihood and
the effect of the fit is removed by projection. The family-wise error over all positions and
scales is controlled by the expected Euler characteristic of the excursion sets, with the exact
intrinsic volumes of the position × log-scale space (a hyperbolic space), and the grid maximum
is refined parabolically. Finite-size corrections (Cornish–Fisher) are analytic.

## Installation

```bash
pip install sdgd
```

The package is on the Python Package Index: <https://pypi.org/project/sdgd/>. For the development
version, use `pip install git+https://github.com/OBRIEN1000/sdgd.git`.

Requirements: Python ≥ 3.10, NumPy, SciPy, Shapely ≥ 2.0.

## Usage

```python
import numpy as np
import sdgd

# a pattern in the unit square: homogeneous background plus one small cluster
rng = np.random.default_rng(1)
background = sdgd.simulate_poisson((0, 0, 1, 1), 1500, rng=rng)
cluster = np.clip(rng.normal([0.3, 0.7], 0.02, size=(120, 2)), 0, 1)
points = np.vstack([background, cluster])

res = sdgd.sdgd_test(points, window=(0, 0, 1, 1))        # null = complete spatial randomness
print(res.summary())
print(res.p_value)                                      # order0, order2, combined
hits = res.exceedances(order=0)                         # where and at which scale, at level 5 %

# inhomogeneous Poisson null with a quadratic trend in the coordinates
res_inh = sdgd.sdgd_test(points, window=(0, 0, 1, 1), null="inhom", degree=2)
```

The window can be a Shapely polygon (holes and several components are allowed), a bounding box
`(xmin, ymin, xmax, ymax)` or an `(n, 2)` array of vertices. Extra covariates of the null
intensity are passed as functions `f(x, y)` through `covariates=`.

### Output

`sdgd_test` returns an `SDGDResult` with

| attribute | content |
|---|---|
| `p_value` | family-wise p-values for order 0, order 2 and their Bonferroni combination |
| `max_stat`, `threshold` | maximum of \|T\| over positions and scales, and the simultaneous threshold at `alpha` |
| `lkc` | intrinsic volumes L0…L3 of the parameter space for each order |
| `sigmas`, `fields` | scales tested; for each scale the evaluation grid and the fields T0, T2 |
| `exceedances(order, alpha)` | grid points where \|T\| exceeds the threshold, with sign |

## Scope and limitations

* Two-dimensional patterns; scale ratio r = 1/2 (the metric constants are tabulated for it).
* Poisson null hypotheses only (homogeneous or log-linear inhomogeneous). Aggregated nulls
  (Cox, Neyman–Scott) are not covered.
* At least about 50 points in the window; the smallest scale holds about 40 effective points.
* Under complete spatial randomness the order-0 test is slightly conservative (about 3 % for a
  nominal 5 % in our simulations).

## Reproducing the paper

The directory [`reproduce/`](reproduce/) contains every script and result file behind the tables
and figures of the paper; see [`reproduce/README.md`](reproduce/README.md).

## Tests

```bash
pip install ".[test]"
pytest
```

## Citation

See [`CITATION.cff`](CITATION.cff).

## Licence

MIT (see [`LICENSE`](LICENSE)).
