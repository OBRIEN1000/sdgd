"""SDGD: simulation-free multi-scale local inference for spatial point patterns.

Reference implementation of
  M. Kabanga Ntolo and H. Mwanza Lubukayi, "SDGD II: simulation-free multi-scale local inference
  for point patterns" (working paper, 2026), a sequel to arXiv:2609.16497.

>>> import sdgd
>>> pts = sdgd.simulate_poisson((0, 0, 1, 1), 1000, rng=1)
>>> res = sdgd.sdgd_test(pts, window=(0, 0, 1, 1))
>>> print(res.summary())
"""
from .api import SDGDResult, metric_constants, scale_range, sdgd_test, simulate_poisson

test = sdgd_test  # short alias: sdgd.test(points, window)
__version__ = "0.1.0"
__all__ = ["sdgd_test", "test", "SDGDResult", "simulate_poisson", "scale_range", "metric_constants", "__version__"]
