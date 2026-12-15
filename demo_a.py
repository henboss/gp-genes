"""Part A demo on simulated data: belief propagation recovers a hidden regulator, matches the exact
posterior, and is much cheaper as genes are added.

    python demo_a.py  # writes figures/toy.png
"""
import os
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # one thread, so the timings compare like with like

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from gpreg.star import Model, belief_propagation, exact, simulate

rng = np.random.default_rng(1)


def random_model(n_genes):
    return Model(l=2.0, sigma=0.1, S=rng.uniform(0.3, 1.5, n_genes), D=rng.uniform(0.3, 1.5, n_genes))


def seconds(method, *args):
    start = time.perf_counter()
    method(*args)
    return time.perf_counter() - start


fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))

# 1. Five genes, thirteen noisy observations each. Infer the regulator that drove them.
m, times, grid = random_model(5), np.linspace(0, 12, 13), np.linspace(0, 12, 61)
h, y = simulate(m, times, grid, rng)
mean, cov = belief_propagation(m, times, y, grid)
sd = np.sqrt(np.diag(cov))
ax = axes[0]
ax.fill_between(grid, mean - 2 * sd, mean + 2 * sd, color="#4c78a8", alpha=0.25, lw=0, label="belief propagation, +/- 2 sd")
ax.plot(grid, mean, color="#4c78a8", lw=2)
ax.plot(grid, exact(m, times, y, grid)[0], color="black", lw=1, ls="--", label="exact posterior mean")
ax.plot(grid, h, color="#d1603d", lw=2, label="true hidden activity")
ax.set(xlabel="hours", ylabel="regulator activity h", title="Hidden regulator inferred from 5 genes")
ax.legend(frameon=False, fontsize=8)

# 2. The approximation vanishes once the grid is finer than the length-scale of h.
sizes = (4, 7, 13, 25, 49, 97)
gaps = []
for n in sizes:
    g = np.linspace(0, 12, n)
    gaps.append(np.abs(belief_propagation(m, times, y, g)[0] - exact(m, times, y, g)[0]).max())
ax = axes[1]
ax.loglog(sizes, gaps, marker="o", color="#4c78a8", lw=2)
ax.set(xlabel="grid points for h", ylabel="largest gap between the two posterior means", title="Accuracy against the exact posterior")

# 3. Cost as the number of genes grows (20 observations per gene, 60 grid points).
counts, times, grid = (5, 10, 20, 40, 80, 160), np.linspace(0, 12, 20), np.linspace(0, 12, 60)
cost = {belief_propagation: [], exact: []}
for n_genes in counts:
    m = random_model(n_genes)
    _, y = simulate(m, times, grid, rng)
    for method in cost:
        cost[method].append(min(seconds(method, m, times, y, grid) for _ in range(3)))
ax = axes[2]
ax.loglog(counts, cost[belief_propagation], marker="o", color="#4c78a8", lw=2, label="belief propagation")
ax.loglog(counts, cost[exact], marker="o", color="black", lw=2, label="exact")
ax.set(xlabel="genes", ylabel="seconds", title="Cost of inference")
ax.legend(frameon=False, fontsize=8)

for ax in axes:
    ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/toy.png", dpi=150)
print("grid points:", sizes, "\nlargest gap:", [f"{g:.1e}" for g in gaps])
print("genes:", counts)
for method, label in ((belief_propagation, "belief propagation"), (exact, "exact")):
    print(f"seconds, {label}:", [round(v, 3) for v in cost[method]])
