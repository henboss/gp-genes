"""Part A. Inferring a hidden regulator from its target genes by belief propagation.

    m = Model(l=2.0, sigma=0.1, S=np.array([1.0, 0.5]), D=np.array([0.8, 0.3]))
    h, y = simulate(m, times, grid, rng)  # y: genes x times
    mean, cov = belief_propagation(m, times, y, grid)  # posterior of h on the grid, O(K T^3)
    mean, cov = exact(m, times, y, grid)  # the same without approximation, O(K^3 T^3)

The regulator's activity h(t) is a Gaussian process with covariance exp(-(t - t')^2 / l^2). Gene i
responds through dx_i/dt = S_i h - D_i x_i, so x_i(t) = S_i * integral_0^t exp(-D_i (t - u)) h(u) du.
(x_i is measured from the gene's resting level.) We observe y_i = x_i + noise and never observe h.
x_i is linear in h, so everything is jointly Gaussian, and the covariances have closed forms
(Lawrence, Sanguinetti and Rattray, 2007).
"""
from dataclasses import dataclass

import numpy as np
from scipy.special import erfcx

JITTER = 1e-6  # added to the diagonal of the grid covariance, which is close to singular


@dataclass
class Model:
    l: float  # length-scale of h
    sigma: float  # observation noise standard deviation
    S: np.ndarray  # sensitivity of each gene to h
    D: np.ndarray  # decay rate of each gene


# covariances

def k_hh(t, s, l):
    """cov(h(t), h(s))."""
    return np.exp(-((t[:, None] - s[None, :]) / l) ** 2)


def _exp_erfc(z, c):
    """exp(c) * erfc(z), computed through erfcx(z) = exp(z^2) erfc(z) so that large exponents cancel first."""
    z, c = np.broadcast_arrays(z, c)
    scaled = np.exp(c - z ** 2) * erfcx(np.abs(z))
    return np.where(z >= 0, scaled, 2 * np.exp(np.where(z >= 0, 0.0, c)) - scaled)


def k_xh(t, s, l, S, D):
    """cov(x(t), h(s)) = (sqrt(pi) l S / 2) exp(g^2 - D(t-s)) [erf((t-s)/l - g) + erf(s/l + g)],  g = D l / 2."""
    t, s, g = t[:, None], s[None, :], D * l / 2
    c = g ** 2 - D * (t - s)
    return 0.5 * np.sqrt(np.pi) * l * S * (_exp_erfc(g - (t - s) / l, c) - _exp_erfc(g + s / l, c))


def _half(t, s, l, D_t, D_s):
    g = D_s * l / 2
    c1, c2 = g ** 2 - D_s * (s - t), g ** 2 - D_s * s - D_t * t
    return (_exp_erfc(g - (s - t) / l, c1) - _exp_erfc(g + t / l, c1)
            - _exp_erfc(g - s / l, c2) + _exp_erfc(g, c2)) / (D_t + D_s)


def k_xx(t, s, l, S_j, D_j, S_k, D_k):
    """cov(x_j(t), x_k(s)): the double integral of the two decay terms against k_hh."""
    t, s = t[:, None], s[None, :]
    return 0.5 * np.sqrt(np.pi) * l * S_j * S_k * (_half(t, s, l, D_j, D_k) + _half(s, t, l, D_k, D_j))


def genes_cov(m, times):
    """Covariance of all genes at `times`, stacked gene by gene, without noise."""
    K = range(len(m.S))
    return np.block([[k_xx(times, times, m.l, m.S[j], m.D[j], m.S[k], m.D[k]) for k in K] for j in K])


def genes_grid_cov(m, times, grid):
    """Covariance between all genes (rows) and h on the grid (columns)."""
    return np.vstack([k_xh(times, grid, m.l, S, D) for S, D in zip(m.S, m.D)])


# inference

def exact(m, times, y, grid):
    """Posterior of h(grid) with all genes modelled jointly: one solve of size genes x times."""
    K_y = genes_cov(m, times) + m.sigma ** 2 * np.eye(y.size)
    k_yh = genes_grid_cov(m, times, grid)
    solved = np.linalg.solve(K_y, k_yh)
    return solved.T @ y.ravel(), k_hh(grid, grid, m.l) - k_yh.T @ solved


def belief_propagation(m, times, y, grid):
    """Posterior of h(grid) by message passing on the star graph: h is the parent of every gene.

    Write u = h(grid). Given u, gene i is Gaussian with mean L u and covariance R, where
        L = k_xh K_hh^-1,    R = k_xx - L k_hx + sigma^2 I.
    The one approximation is to treat the genes as independent given u. Gene i then sends h the message
        exp(-u' P_i u / 2 + u' s_i),    P_i = L' R^-1 L,    s_i = L' R^-1 y_i,
    which needs only its own data. h multiplies the messages into its prior:
        posterior precision = K_hh^-1 + sum_i P_i,    posterior mean = covariance * sum_i s_i.
    """
    K_hh = k_hh(grid, grid, m.l) + JITTER * np.eye(len(grid))
    P, s = np.zeros_like(K_hh), np.zeros(len(grid))
    for S, D, y_i in zip(m.S, m.D, y):  # one message per gene; order is irrelevant
        k_ih = k_xh(times, grid, m.l, S, D)
        L = np.linalg.solve(K_hh, k_ih.T).T
        R = k_xx(times, times, m.l, S, D, S, D) - L @ k_ih.T + m.sigma ** 2 * np.eye(len(times))
        R_inv_L = np.linalg.solve(R, L)
        P += L.T @ R_inv_L
        s += R_inv_L.T @ y_i
    cov = K_hh @ np.linalg.solve(K_hh + K_hh @ P @ K_hh, K_hh)  # (K_hh^-1 + P)^-1 without inverting K_hh
    return cov @ s, cov


def simulate(m, times, grid, rng):
    """Draw h on the grid and noisy gene expression at `times` from the model. Returns (h, y)."""
    k_yh = genes_grid_cov(m, times, grid)
    cov = np.block([[k_hh(grid, grid, m.l), k_yh.T], [k_yh, genes_cov(m, times)]])
    draw = np.linalg.cholesky(cov + JITTER * np.eye(len(cov))) @ rng.standard_normal(len(cov))
    y = draw[len(grid):].reshape(len(m.S), len(times))
    return draw[:len(grid)], y + m.sigma * rng.standard_normal(y.shape)
