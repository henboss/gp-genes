import numpy as np
from scipy.linalg import expm

from gpreg import loop

TIMES = np.arange(0.0, 24.25, 0.25)
TRUTH = np.array([0.3, 0.03, 0.2, 10.0, 0.3, 0.4, 0.05, 3.5, 1.8, 1.8])  # offset, noise, drift x2, loop x6


def test_loop_covariance():
    a, l, gamma, k, D, delta = 1.0, 0.8, 0.6, 1.2, 0.9, 1.5
    A = loop.loop_matrix(gamma, k, D, delta)
    s = np.arange(0, 30, 0.1)
    phi = np.array([expm(A * v)[0, 0] for v in s]) * 0.1
    phi[0] /= 2
    direct = lambda lag: phi @ np.exp(-((lag - s[:, None] + s[None, :]) / l) ** 2) @ phi
    lags = np.array([0.0, 1.0, 2.5, 6.0])
    assert np.allclose(loop.loop(lags, a, l, gamma, k, D, delta), [direct(v) / direct(0) for v in lags], atol=5e-3)


def test_unstable_loop():
    assert loop.loop(TIMES, 1.0, 0.5, 0.1, 50.0, 0.5, 0.5) is None


def test_covariances_valid():
    for name, (_, starts, _, _) in loop.SIGNALS.items():
        cov = loop.trace_cov(TIMES, name, np.array((0.3, 0.05, 0.2, 8.0) + tuple(starts[0])))
        assert np.linalg.eigvalsh(cov).min() > 0, name


def test_fit_and_forecast():
    rng = np.random.default_rng(0)
    R = rng.multivariate_normal(np.zeros(len(TIMES)), loop.trace_cov(TIMES, "loop", TRUTH), size=150)
    f = loop.fit(TIMES, R[:100], "loop")
    assert abs(loop.period(f) - loop.period(loop.Fit("loop", TRUTH, True))) < 0.4
    mean, _ = loop.forecast(TIMES, f, R[100:, :25])
    assert np.mean((R[100:, 25:33] - mean[:, :8]) ** 2) < 0.6 * np.mean(R[100:, 25:33] ** 2)
