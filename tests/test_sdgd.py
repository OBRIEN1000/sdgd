import math

import numpy as np
import pytest

import sdgd
from sdgd._core import sdgd_multiscale as ms


def test_version():
    assert sdgd.__version__ == "0.1.0"


def test_metric_constants():
    assert sdgd.metric_constants(0) == (0.5, 1.0)
    cx, cs = sdgd.metric_constants(2)
    assert abs(cx - 1.7431) < 1e-4 and abs(cs - 5.9945) < 1e-4


def test_ec_densities_and_threshold():
    r = ms.rho_ec(0.0)
    assert abs(r[0] - 0.5) < 1e-12
    L = [1.0, 10.0, 100.0, 300.0]
    t = ms.threshold(L, 0.05)
    assert 3.0 < t < 6.0
    assert abs(ms.p_value_max(t, L) - 0.05) < 1e-8


def test_csr_runs_and_is_not_significant():
    pts = sdgd.simulate_poisson((0, 0, 1, 1), 1500, rng=3)
    res = sdgd.sdgd_test(pts, window=(0, 0, 1, 1))
    assert set(res.p_value) == {"order0", "order2", "combined"}
    assert all(0.0 <= p <= 1.0 for p in res.p_value.values())
    assert len(res.sigmas) >= 1 and len(res.fields) == len(res.sigmas)
    assert res.p_value["combined"] > 0.01
    assert "order 0" in res.summary()


def test_detects_a_strong_cluster():
    rng = np.random.default_rng(5)
    bg = sdgd.simulate_poisson((0, 0, 1, 1), 1500, rng=rng)
    cl = np.clip(rng.normal([0.5, 0.5], 0.02, size=(150, 2)), 0, 1)
    res = sdgd.sdgd_test(np.vstack([bg, cl]), window=(0, 0, 1, 1))
    assert res.p_value["order0"] < 1e-3
    exc = res.exceedances(0)
    assert exc and max(e["T"] for e in exc) > 0
    best = max(exc, key=lambda e: e["T"])
    assert math.hypot(best["x"] - 0.5, best["y"] - 0.5) < 0.1


def test_inhomogeneous_null_absorbs_a_trend():
    lam = lambda x, y: 600 * np.exp(1.5 * x)
    lam.max = 600 * math.exp(1.5)
    pts = sdgd.simulate_poisson((0, 0, 1, 1), lam, rng=11)
    res = sdgd.sdgd_test(pts, window=(0, 0, 1, 1), null="inhom", degree=1)
    assert res.theta is not None
    assert res.p_value["combined"] > 0.01


def test_input_checks():
    with pytest.raises(ValueError):
        sdgd.sdgd_test(np.zeros((10, 3)))
    with pytest.raises(ValueError):
        sdgd.sdgd_test(np.random.default_rng(0).random((20, 2)), window=(0, 0, 1, 1))
