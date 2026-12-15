# Gaussian process models of gene regulation

This repo is a Python implementation of the model framework proposed in chapter 6 of my 2012 PhD thesis.
It also contains an application of the model to a feedback loop graph structure which is an extension of
the simpler test case covered in the thesis. I made extensive use of AI in the construction of this
repo.

The basic idea is that a gene responds to its regulating protein through a linear differential equation,
and whatever is not observed is given a Gaussian process prior. Everything then stays Gaussian, so the
inference step is linear algebra.

- **Part A** is the thesis method: inferring a hidden regulator from its target
  genes by belief propagation. It is shown on simulated data.
- **Part B** adds the feedback loop the thesis left as future work, and tests it on real single-cell
  data against models without the loop.

The thesis is *Sparse nonlinear methods for predicting structured data* (Imperial College London, 2012,
[link](https://spiral.imperial.ac.uk/handle/10044/1/9548)). The original MATLAB code no longer exists;
this is a new implementation in Python. The mathematics is in
[`docs/derivations.pdf`](docs/derivations.pdf).

## Part A: belief propagation for a hidden regulator

A regulator with activity h(t) switches on K genes. Gene i follows

    dx_i/dt = S_i h(t) - D_i x_i(t)

and we observe each x_i at T time points with noise. We never observe h. Put a Gaussian process prior
on h, and the task is to compute its posterior.

The standard solution (Lawrence, Sanguinetti and Rattray, 2007) treats all genes jointly, which means
solving a system of size KT: cost O(K³T³). The thesis treats the system as a graph with h as the parent
of every gene. Represent h by its values on a time grid. Each gene sends h one message, computed from
its own data alone, and h multiplies the messages into its prior. The cost is O(KT³), and the messages
can be computed in parallel.

The only approximation is to treat the genes as independent given h on the grid. It disappears as the
grid gets finer.

The regulator's activity h(t) can be any smooth function of time; it is the gene's response to h that
is linear, and that is what keeps the posterior Gaussian. Saturating or repressive responses are
outside this code.

![toy demo](figures/toy.png)

- **Left:** five simulated genes, thirteen observations each. Belief propagation recovers the hidden
  activity and coincides with the exact posterior.
- **Middle:** the gap to the exact posterior mean falls below 10⁻⁵ once the grid has about 25 points.
- **Right:** with 160 genes, belief propagation takes 0.07 s against 6 s for the exact method.

Code: [`gpreg/star.py`](gpreg/star.py), about 110 lines. Demo: `python demo_a.py`.

For this graph the method is equivalent to a known sparse Gaussian process approximation (PITC, with
one block per gene and the grid as inducing points).

## Part B: adding the p53-Mdm2 feedback loop

After DNA damage the protein p53 rises and falls in pulses. The cause is a feedback loop: p53 switches
on the Mdm2 gene, and Mdm2 protein destroys p53 (Lahav et al., 2004). Part A cannot express this,
because there the regulator is a free function with no dynamics of its own.

Here p53 (h) is one state of a small system, with Mdm2 mRNA (y) and protein (m) hidden and a random
drive u(t) given the Gaussian process prior:

    dh/dt = u - γ h - k m        dy/dt = h - D y        dm/dt = δ (y - m)

The system is still linear, so p53 is still a Gaussian process, now with a covariance that oscillates.
Inference stays exact. Belief propagation is not needed and is not used in this part.

**Test.** Nuclear p53 was imaged in single cells every 15 minutes for 24 hours after irradiation
(Konrath et al., 2020; five experiments, 2,022 cells). Each experiment is held out in turn. Models are
fitted to the other four. For each held-out cell, the first 6 or 12 hours are observed and the rest is
forecast. Every model has the same offset, drift and noise terms, and they differ only in the signal:

| Signal model | Score, 6 h observed | Score, 12 h observed |
|---|---|---|
| No dynamics (the prior used in part A) | 1.496 | 1.549 |
| Driven decay (the loop with k = 0) | 1.513 | 1.569 |
| Generic periodic kernel | 1.546 | 1.596 |
| **Mdm2 loop** | **1.570** | **1.618** |

The score is the log predictive density of a cell's whole future, per time point. Higher is better.

![forecast](figures/forecast.png)

- The loop model has the best score in all five held-out experiments.
- It finds a pulse period of 4.3 to 4.4 hours in every fold. The periodic kernel finds 4.2 hours.
- Its point forecasts are better only up to about 2 hours ahead (middle panel). The advantage is in
  the predictive distribution as a whole.

Code: [`gpreg/loop.py`](gpreg/loop.py), about 120 lines. Demo: `python demo_b.py`.

**How much to read into it.** The gain over a model with no dynamics is robust: 0.06 to 0.07 in every
variant I tried. The gain over a generic periodic kernel is small and depends on the drift term:

| Drift term | Mdm2 loop | Periodic kernel |
|---|---|---|
| Length-scale at least 4 hours (the table above) | 1.570 | 1.546 |
| At least 8 hours (`--min-drift 8`) | 1.562 | 1.546 |
| At least 12 hours (`--min-drift 12`) | 1.554 | 1.546 |
| No drift term (`--no-drift`) | 1.513 | 1.538 |

The drift term is there because a cell's fluorescence level wanders over 24 hours for reasons unrelated
to pulsing (cell growth, the cell cycle, reporter expression), which is why oscillating single-cell
traces are usually detrended before analysis. In the loop model it settles at a length-scale of about 4
hours, so it is absorbing more than slow drift. The fair summary is that a three-equation mechanistic
model matches or slightly beats a generic periodic kernel. The model is also linear, while real p53
pulses come from a nonlinear oscillator, so the fitted rates should not be read as measurements of the
biology.

## Running it

```
pip install numpy scipy matplotlib pytest
pytest                  # 8 tests, a few seconds
python demo_a.py        # figures/toy.png
python demo_b.py        # figures/forecast.png, under a minute
```

`demo_b.py` needs the data. Download `SingleCellTrajectories.zip` from
[doi:10.25534/tudatalib-187](https://doi.org/10.25534/tudatalib-187) (CC BY 4.0) and extract it into
`data/p53_single_cell/`. Only the five `IR+DMSO_referenceData` and `IR+DMSO_replicateData` files are
used.

## References

- H. Morris. Sparse nonlinear methods for predicting structured data. PhD thesis, Imperial College London, 2012.
- N. Lawrence, G. Sanguinetti, M. Rattray. Modelling transcriptional regulation using Gaussian processes. *NIPS* 19, 2007.
- G. Lahav et al. Dynamics of the p53-Mdm2 feedback loop in individual cells. *Nature Genetics* 36, 2004.
- F. Konrath, A. Mittermeier, E. Cristiano, J. Wolf, A. Loewer. A systematic approach to decipher crosstalk in the p53 signaling pathway using single cell dynamics. *PLoS Computational Biology* 16(6), 2020, [doi:10.1371/journal.pcbi.1007901](https://doi.org/10.1371/journal.pcbi.1007901). Data: [doi:10.25534/tudatalib-187](https://doi.org/10.25534/tudatalib-187).
