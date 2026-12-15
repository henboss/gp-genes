"""Part B demo on real data: forecasting p53 pulses in single cells, with and without the feedback loop.

    python demo_b.py  # prints the scores, writes figures/forecast.png
    python demo_b.py --min-drift 12  # robustness: force the drift term to be slower (hours)
    python demo_b.py --no-drift  # robustness: no drift term in any model

Data: nuclear p53 every 15 minutes for 24 hours after irradiation, five experiments (Konrath et al.,
2020; see the README for the download). Each experiment is held out in turn. The models are fitted to
the cells of the other four; for each held-out cell the first hours are observed and the rest forecast.
The score is the log predictive density of the cell's whole future, per time point.
"""
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import numpy as np
from scipy.stats import multivariate_normal

from gpreg import loop

DATA = Path(__file__).parent / "data" / "p53_single_cell"
MODELS = {"smooth": "no dynamics", "decay": "driven decay, no loop", "periodic": "generic periodic", "loop": "Mdm2 loop"}
OBSERVED = (6.0, 12.0)  # hours of each held-out trace that are observed
HORIZONS = ((0, 1), (1, 2), (2, 4), (4, 8), (8, 12))  # hours ahead, for the error plot


def load():
    """times, and one array of log traces (cells x times) per experiment."""
    experiments = []
    for path in sorted(DATA.glob("IR+DMSO_re*.csv")):
        table = np.genfromtxt(path, delimiter=",", skip_header=1)
        times, levels = table[:, 0], table[:, 1:].T
        same = np.diff(levels, axis=1) == 0
        stuck = (same[:, 1:] & same[:, :-1]).any(axis=1)  # one value held for three frames: tracking lost
        experiments.append(np.log(levels[~stuck]))
    return times, experiments


def run(job):
    """Fit one model without one experiment, then forecast every cell of that experiment."""
    held_out, name, drift, min_drift = job
    times, experiments = load()
    train = np.vstack([e for i, e in enumerate(experiments) if i != held_out])
    average = train.mean(axis=0)
    f = loop.fit(times, train - average, name, drift, min_drift)
    test = experiments[held_out] - average
    out = {"name": name, "held_out": held_out, "fit": f, "average": average}
    for hours in OBSERVED:
        n = np.searchsorted(times, hours) + 1
        mean, cov = loop.forecast(times, f, test[:, :n])
        error, ahead = test[:, n:] - mean, times[n:] - hours
        out[hours] = {"score": multivariate_normal.logpdf(error, cov=cov) / len(ahead),  # one per cell
                      "squared_error": [(error[:, (ahead > a) & (ahead <= b)] ** 2).mean(axis=1) for a, b in HORIZONS]}
    return out


def figure(results, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colours = dict(zip(MODELS, ("#8a8a8a", "#4c78a8", "#59a14f", "#d1603d")))
    pooled = lambda name, hours, key: np.concatenate([r[hours][key] for r in results if r["name"] == name])
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), gridspec_kw={"width_ratios": [1.5, 1, 1]})

    times, experiments = load()
    held_out, cell, n = 2, 7, np.searchsorted(times, 6.0) + 1
    ax = axes[0]
    ax.plot(times, experiments[held_out][cell], color="black", lw=1.2, label="one held-out cell")
    for name in ("smooth", "loop"):
        r = next(r for r in results if r["name"] == name and r["held_out"] == held_out)
        mean, cov = loop.forecast(times, r["fit"], (experiments[held_out][cell] - r["average"])[None, :n])
        centre, sd = mean[0] + r["average"][n:], np.sqrt(np.diag(cov))
        ax.plot(times[n:], centre, color=colours[name], lw=2, label=f"forecast: {MODELS[name]}")
        ax.fill_between(times[n:], centre - sd, centre + sd, color=colours[name], alpha=0.15, lw=0)
    ax.axvline(6.0, color="black", lw=0.8, ls=":")
    ax.set(xlabel="hours after irradiation", ylabel="log nuclear p53", title="Forecast from the first 6 hours (band: +/- 1 sd)")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[1]
    for name, label in MODELS.items():
        rmse = [np.sqrt(np.concatenate([r[6.0]["squared_error"][i] for r in results if r["name"] == name]).mean())
                for i in range(len(HORIZONS))]
        ax.plot([f"{a}-{b}" for a, b in HORIZONS], rmse, marker="o", color=colours[name], lw=2, label=label)
    ax.set(xlabel="hours ahead", ylabel="root mean squared error (log units)", title="Forecast error, first 6 hours observed")
    ax.legend(frameon=False, fontsize=8)

    ax = axes[2]
    for i, (name, label) in enumerate(MODELS.items()):
        for x, hours in enumerate(OBSERVED):
            score = pooled(name, hours, "score").mean()
            ax.plot(x + (i - 1.5) * 0.15, score, "o", ms=9, color=colours[name], label=label if x == 0 else None)
            ax.annotate(f"{score:.3f}", (x + (i - 1.5) * 0.15, score), textcoords="offset points", xytext=(0, 9), ha="center", fontsize=7)
    ax.set_xticks(range(len(OBSERVED)), [f"first {h:g} hours observed" for h in OBSERVED])
    ax.set(xlim=(-0.5, 1.5), ylabel="log predictive density per time point", title="Forecast score (higher is better)")
    ax.legend(frameon=False, fontsize=8, loc="lower right")

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-drift", action="store_true")
    parser.add_argument("--min-drift", type=float, default=4.0, help="lower bound on the drift length-scale, hours")
    args = parser.parse_args()

    jobs = [(held_out, name, not args.no_drift, args.min_drift) for held_out in range(5) for name in MODELS]
    with ProcessPoolExecutor() as pool:
        results = list(pool.map(run, jobs))

    pooled = lambda name, hours: np.concatenate([r[hours]["score"] for r in results if r["name"] == name])
    print(f"{sum(len(r[6.0]['score']) for r in results if r['name'] == 'loop')} cells")
    for hours in OBSERVED:
        print(f"\nfirst {hours:g} hours observed          score   by held-out experiment           loop better for")
        for name, label in MODELS.items():
            by_experiment = " ".join(f"{r[hours]['score'].mean():.3f}" for r in results if r["name"] == name)
            share = "" if name == "loop" else f"{np.mean(pooled('loop', hours) > pooled(name, hours)):.0%} of cells"
            print(f"  {label:24s} {pooled(name, hours).mean():9.3f}   {by_experiment}    {share}")
    print("\nloop period by fold, hours:", " ".join(f"{loop.period(r['fit']):.2f}" for r in results if r["name"] == "loop"))
    if not args.no_drift:
        print("drift length-scale by fold, loop model:", " ".join(f"{r['fit'].theta[3]:.1f}" for r in results if r["name"] == "loop"))
    if not args.no_drift and args.min_drift == 4.0:
        figure(results, "figures/forecast.png")


if __name__ == "__main__":
    main()
