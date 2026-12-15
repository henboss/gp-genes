import numpy as np
from scipy.integrate import dblquad, quad

from gpreg.star import Model, belief_propagation, exact, k_xh, k_xx, simulate

T = np.array([0.5, 3.0, 7.0])


def test_covariances():
    l, S, D, S2, D2 = 1.7, 0.8, 0.6, 1.3, 1.1
    for i, t in enumerate(T):
        for j, s in enumerate(T):
            direct = S * quad(lambda u: np.exp(-D * (t - u) - ((u - s) / l) ** 2), 0, t)[0]
            assert np.isclose(k_xh(T, T, l, S, D)[i, j], direct, atol=1e-7)
            direct = S * S2 * dblquad(lambda v, u: np.exp(-D * (t - u) - D2 * (s - v) - ((u - v) / l) ** 2),
                                      0, t, 0, s, epsabs=1e-10)[0]
            assert np.isclose(k_xx(T, T, l, S, D, S2, D2)[i, j], direct, atol=1e-7)


def test_fast_decay():
    assert np.isfinite(k_xx(T, T, 5.0, 1.0, 30.0, 1.0, 40.0)).all()


def test_bp_matches_exact():
    rng = np.random.default_rng(0)
    m = Model(l=2.0, sigma=0.1, S=np.array([1.0, 0.5, 1.4]), D=np.array([0.8, 0.3, 1.2]))
    times, grid = np.linspace(0, 12, 7), np.linspace(0, 12, 49)
    _, y = simulate(m, times, grid, rng)
    bp, ex = belief_propagation(m, times, y, grid), exact(m, times, y, grid)
    assert np.abs(bp[0] - ex[0]).max() < 1e-4
    assert np.abs(bp[1] - ex[1]).max() < 1e-4


def test_posterior_covers_truth():
    rng = np.random.default_rng(1)
    m = Model(l=2.0, sigma=0.05, S=np.ones(8), D=np.linspace(0.3, 1.5, 8))
    times, grid = np.linspace(0, 12, 13), np.linspace(0, 12, 49)
    h, y = simulate(m, times, grid, rng)
    mean, cov = belief_propagation(m, times, y, grid)
    assert np.mean(np.abs(mean - h) < 3 * np.sqrt(np.diag(cov)) + 1e-3) > 0.95
