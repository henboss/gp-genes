"""Part B. The p53-Mdm2 feedback loop as a covariance model for p53 pulses in single cells.

    f = fit(times, R, "loop")  # R: cells x times, log p53 minus the average trajectory
    mean, cov = forecast(times, f, R_new[:, :25])  # the rest of each new trace, given its first 25 points
    period(f)  # hours between pulses implied by the fitted loop

p53 (h) switches on the Mdm2 gene (mRNA y), and Mdm2 protein (m) destroys p53. With a random drive u(t):

    dh/dt = u - gamma h - k m,      dy/dt = h - D y,      dm/dt = delta (y - m).

u is a Gaussian process with covariance exp(-(t - t')^2 / l^2), and only h is observed. The system is
linear, so h is a Gaussian process too. Once it has run for a long time its covariance depends only on
the time lag: it is the autocorrelation of the impulse response of h, convolved with the covariance of u.

A cell's trace is modelled as: constant offset + signal + slow drift + white noise. The four models
differ only in the signal: "smooth" (no dynamics), "periodic", "decay" (the loop with k = 0), "loop".
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cho_factor, cho_solve, expm
from scipy.optimize import minimize

STEP, MEMORY = 0.05, 60.0  # hours: grid for the impulse response, and how much of it is kept


# signal covariances, as functions of the time lag; `a` is the signal's standard deviation

def smooth(lags, a, l):
    return a ** 2 * np.exp(-(lags / l) ** 2)


def periodic(lags, a, l, period, w):
    return a ** 2 * np.exp(-(lags / l) ** 2 - 2 * np.sin(np.pi * lags / period) ** 2 / w ** 2)


def loop_matrix(gamma, k, D, delta):
    """A in d(h, y, m)/dt = A (h, y, m) + (u, 0, 0)."""
    return np.array([[-gamma, 0.0, -k], [1.0, -D, 0.0], [0.0, delta, -delta]])


def loop(lags, a, l, gamma, k, D, delta):
    A = loop_matrix(gamma, k, D, delta)
    if np.linalg.eigvals(A).real.max() > -4 / MEMORY:  # the response must die out within MEMORY
        return None
    step, state = expm(A * STEP), np.array([1.0, 0.0, 0.0])
    phi = np.empty(int(MEMORY / STEP) + 1)  # response of h to a unit impulse in u
    for n in range(len(phi)):
        phi[n], state = state[0], step @ state
    phi[0] /= 2  # trapezoid rule: the response jumps at lag 0
    auto = np.correlate(phi, phi, mode="full")  # autocorrelation, lags -MEMORY..MEMORY
    reach = np.arange(-int(5 * l / STEP) - 1, int(5 * l / STEP) + 2) * STEP
    c = np.convolve(auto, np.exp(-(reach / l) ** 2), mode="same")[len(phi) - 1:]
    return a ** 2 * c[np.rint(lags / STEP).astype(int)] / c[0]


def decay(lags, a, l, gamma):
    return loop(lags, a, l, gamma, 0.0, 1.0, 1.0)


# name: (covariance, starting points, lower bounds, upper bounds)
SIGNALS = {
    "smooth": (smooth, [(0.3, 1.0), (0.3, 3.0)], (0.01, 0.2), (5, 50)),
    "periodic": (periodic, [(0.3, 5, 4, 1), (0.3, 5, 5.5, 1), (0.3, 10, 7, 1)], (0.01, 0.5, 2, 0.1), (5, 200, 12, 10)),
    "decay": (decay, [(0.3, 0.5, 1.0), (0.3, 1.0, 0.3)], (0.01, 0.2, 0.02), (5, 10, 20)),
    "loop": (loop, [(0.3, 0.5, 0.5, 1.0, 0.7, 1.4), (0.3, 0.5, 0.3, 3.0, 1.0, 1.0), (0.3, 1.0, 1.0, 0.3, 0.5, 2.0)],
             (0.01, 0.2, 0.02, 0.01, 0.1, 0.1), (5, 10, 20, 50, 20, 20)),
}


# the model of a whole trace

@dataclass
class Fit:
    name: str  # which signal
    theta: np.ndarray  # offset sd, noise sd, [drift sd, drift length-scale,] then the signal's parameters
    drift: bool


def trace_cov(times, name, theta, drift=True):
    """Covariance matrix of one cell's trace, or None if the parameters give an unstable loop."""
    lags = np.abs(times[:, None] - times[None, :])
    signal = SIGNALS[name][0](lags, *theta[4 if drift else 2:])
    if signal is None:
        return None
    slow = smooth(lags, theta[2], theta[3]) if drift else 0.0
    return theta[0] ** 2 + signal + slow + theta[1] ** 2 * np.eye(len(times))


def log_likelihood(times, R, name, theta, drift=True):
    """Total log density of the traces R (cells x times)."""
    cov = trace_cov(times, name, theta, drift)
    if cov is None:
        return -1e10
    chol = cho_factor(cov, lower=True)
    half_log_det = np.log(np.diag(chol[0])).sum()
    return -0.5 * np.sum(R.T * cho_solve(chol, R.T)) - len(R) * (half_log_det + 0.5 * R.shape[1] * np.log(2 * np.pi))


def fit(times, R, name, drift=True, min_drift=4.0):
    """Maximum likelihood over the log parameters, by L-BFGS from several starting points."""
    _, starts, lower, upper = SIGNALS[name]
    # offset sd and noise sd come first, then the drift sd and length-scale
    first, lo, hi = (0.4, 0.05), (0.01, 0.005), (5, 2)
    if drift:
        first, lo, hi = first + (0.2, 2 * min_drift), lo + (0.01, min_drift), hi + (5, 100)
    bounds = list(zip(np.log(lo + lower), np.log(hi + upper)))

    def objective(x):
        return -log_likelihood(times, R, name, np.exp(x), drift)

    runs = [minimize(objective, np.log(first + start), method="L-BFGS-B", bounds=bounds) for start in starts]
    best = min(runs, key=lambda r: r.fun)
    return Fit(name, np.exp(best.x), drift)


def forecast(times, f, early):
    """Mean (cells x later times) and covariance of the rest of each trace, given its first points `early`."""
    n = early.shape[1]
    cov = trace_cov(times, f.name, f.theta, f.drift)
    gain = np.linalg.solve(cov[:n, :n], cov[:n, n:]).T
    return early @ gain.T, cov[n:, n:] - gain @ cov[:n, n:]


def period(f):
    """Hours between pulses for a fitted loop: 2 pi over the imaginary part of the oscillating eigenvalues."""
    frequency = np.abs(np.linalg.eigvals(loop_matrix(*f.theta[-4:])).imag).max()
    return 2 * np.pi / frequency if frequency > 1e-9 else np.inf
