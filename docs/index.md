# Dense-Evolution-Discovery

This repository holds measured, reproducible work in numerical computing and quantum simulation, one page per topic, each with the script that produced its numbers. The newest pages are numerics: the Gauss hypergeometric function 2F1 where SciPy returns nan or wrong digits, the Padua points for interpolation and cubature in two variables, Bode diagrams from a table, and float32 sums and variance. Next to them are the Dense-Armor experiments on robot safety monitoring and the experiments run on **Dense Evolution**, a *Statevector* quantum simulator with 64-bit double precision (`complex128`) and JAX XLA compilation: Transverse Field Ising Model (TFIM), tight-binding fermions, semiconductor thermodynamics and quantum error mitigation. The older experiments ran on Dense Evolution v8.1.61.

Archived on Zenodo — see [CITATION.cff](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/CITATION.cff) in the repository root, or cite directly via the concept DOI [10.5281/zenodo.21855620](https://doi.org/10.5281/zenodo.21855620).

**New here?** Start with the Latest Results below. The 25 earlier experiments, the repository layout and the output datasets are on the page [Legacy experiments](legacy_experiments.md); every claim there links to the exact script that produced it, so you can run it yourself.

---

## Sections

The newest work has its own dedicated page per topic (see the sidebar); everything older lives inline further down this page, one numbered experiment at a time.

- **[Repository](repository_architecture.md)** — what every script and test file does.
- **[Map of the pages](map.md)** — an interactive map of every page of this site: filter by title, section or first line, click a page to read its first line.
- **Numerics** — [hyp2f1 with large parameters](hyp2f1_large_parameters.md) · [hyp2f1 for Re(z) < 0](hyp2f1_ariadne.md) · [hyp2f1 for abs(z) >= 1.1](hyp2f1_ariadne_387.md) · [hyp2f1 near the unit circle](hyp2f1_3716.md) · [hyp2f1 for b - a an integer](hyp2f1_463.md) · [The Lerch transcendent and polylogarithms](lerch_transcendent.md) · [Complex Hurwitz zeta in C++17](hurwitz_zeta.md) · [3D Parseval shearlets](shearlets_3d.md) · [Padua points](padua_points.md) · [Bode diagrams from a table](bode_from_a_table.md) · [findfreqs](findfreqs_symmetric_range.md) · [Float32 sums over outer axes](float32_outer_sum.md) · [Einsum on latticed tensors](sparse_latticed_tensors.md)
- **[MPS GPU Optimization](mps_gpu_optimization.md)** — bucketed-SVD dispatch and gate blocking for `MPSSimulator.run_circuit_jit`, 2.16x on real GPU hardware.
- **Density-Matrix Diagnostics** — [Sandwiched Renyi Divergence](sandwiched_renyi_density_matrix.md) · [Quantum Ruzsa Key Unitary & Magic Entropy](quantum_ruzsa_magic_entropy.md) · [Classical Shadows: Bug Fix & Magic Entropy Estimation](quantum_shadows_magic_entropy.md)
- **Vector Healing** — [Stratonovich-Projection Vector Healing](stratonovich_vector_healing.md) · [Healing Trigger False-Positive Audit](healing_trigger_false_positive_audit.md) · [Leaky-Switch Differentiable Healing](leaky_differentiable_healing.md)
- **[Dense-Armor: Robot Safety Monitoring](live_safety_loop.md)** — drift/fault detection and safety filtering on real IMU, Lidar, and LeRobot data.
- **Dense-Evolution: Quantum Simulation & Physics** — [Harrison / VHD Tight-Binding](harrison_tight_binding.md) · [Traversable-Wormhole Teleportation](wormhole_syk_teleportation.md) · [Photonic Predictive ZNE](photonic_predictive_zne.md) · [Quantum Many-Body Scar Investigation](quantum_scar_investigation.md)
- **[Dynamic Vacuum Pressure Theory](dynamic_vacuum_pressure_theory.md)** — Salvatore Pennacchio's own theoretical-physics paper, published here as its primary citable record: a `cosh`-shaped vacuum regularization derived from three independent directions (a no-go theorem, a statistical derivation, a dynamical-attractor proof), checked against real EHT/LIGO/NICER data, with a `dense_evolution`-verified Z₂ symmetry linking `cosh`, the Bell state, and Taoist duality.

---

## 🆕 Latest Results (start here)

- **[The Lerch transcendent Φ(z, s, a) and polylogarithms](lerch_transcendent.md)** — a selector by regime and by cancellation index with an estimate of its own error, Hasse's series in pure double-double, and NaN where no branch is good enough. On new seeds (4,523 points) against arb at 800 bits it has no wrong answer and no answer above its own estimate, and it covers 43 % to 94 % of the points of Φ (about half of abs(z) ≤ 3 is NaN). The polylogarithm Li_s(z) = z Φ(z, s, 1) has an inversion formula for abs(z) > 1 that takes the share of answered points from 49 % to 84 %.
- **[Complex Hurwitz zeta ζ(s, a) in double-double C++17](hurwitz_zeta.md)** — Euler–Maclaurin in double-double with the regular limit at s = 1, a cancellation index that turns a bad answer into NaN, and a header-only C++17 version with no dependency. On 3,000 new points against arb at 800 bits it has no wrong answer and none above its own estimate (largest error 3.5e-12 at large abs(s), 0 in three of five domains); the test passes with 8 compiler configurations, 0.1 to 0.8 ms per point. About a third of the points with abs(s) up to 100 are NaN.
- **[The Hurwitz zeta function for Re s < 0: the methods of the literature, checked](hurwitz_negative_re_s.md)** — the Fourier series, the Taylor series about a = 1, the asymptotic expansion with the bound of Nemes and the integral of Hermite, each checked against arb or mpmath, with a prototype in plain double (no double-word) and its ulps maps. For s and a real the three pieces proposed on boostorg/math#1722 are inside 4 ε κ on 99.3 % of 12,000 random points at 0.63 µs a call against 21 to 24 µs for the double-word; for complex a no plain-double method was found that stays inside the conditioning envelope.
- **[Parseval shearlets in 3D, cropped to 5-smooth boxes](shearlets_3d.md)** — a Parseval frame of 64 windows in the Fourier domain with the directional windows factorised in 2D. Round trip to 4e-16 at N = 32, 48 and 64 (after the correction of an off-by-one in the crop), 1.2 to 1.4 times faster than the same transform on the whole cube and with the same memory; keeping the 2 % largest coefficients of a volume with a spherical front it is 7 % better than Fourier at N = 48 and 15 % at N = 64, and worse at N = 32.
- **[hyp2f1 for b - a an integer and abs(z) > 1](hyp2f1_463.md)** — a selector by cancellation index: double precision below 1e4 and extended precision (mpmath) above it. On a new seed of 500 random points it is correct on all 500 (largest error 2.8e-12) where SciPy 1.18.1 is correct on 60; the first new seed gave 498 of 500 and the two failures are explained on the page.
- **[Padua points: interpolation and cubature in two variables](padua_points.md)** — the 2008 near-optimal point set for bivariate interpolation and cubature as a pandas table with the type and weight of each point. The formulas of the source check to about 1e-15 and Re 2F1(2.5, 3.5; 4.5; z) is interpolated to 9.4e-14 with 703 points instead of 1369; the bound on the Lebesgue constant was not tested.
- **[Bode diagrams from a table](bode_from_a_table.md)** — a system as a table of blocks gives the exact curves, the asymptotes and the resonance peaks. Summing the decibels block by block keeps an error of 9.0e-10 dB up to order 10,000, where the expanded polynomials are wrong by 0.42 dB already at order 60 and the zeros-and-poles gain overflows at order 120.
- **[Variance in float32](papers/float32_variance.md)** — on 3000 values around 1e6 with a spread of 1 the one-pass formula returns -196608 where the variance is 0.989742. `stable_var`, a four-step variance for float32, has a maximum relative error between 1.15e-7 and 1.64e-7 on four datasets, on a CPU and on a GPU.

---

## Quickstart

```bash
git clone https://github.com/tatopenn-cell/Dense-Evolution-Discovery.git
cd Dense-Evolution-Discovery
pip install -r requirements-ci.txt
pytest tests/ -v
```

---

## License

Business Source License 1.1 — © 2026 Salvatore Pennacchio (tatopenn-cell). The terms are in [LICENSE.md](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/LICENSE.md); from 1 June 2029 the license becomes Apache 2.0.
This repository depends on Dense Evolution, licensed under Business Source License 1.1. See https://github.com/tatopenn-cell/Dense-Evolution for license terms.
