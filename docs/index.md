![A window of the Mittag-Leffler fractal: fan-shaped branches repeating at smaller and smaller scales](assets/home_banner.jpg)

<p><small>Mittag-Leffler fractal, z → E<sub>α</sub>(z) + c: each pixel is a value of c, the colour is the number of steps before z runs away, and black pixels did not run away. A crop of the 4000 × 4000 picture of <a href="mellin_table/">the Mellin-Barnes table page</a>.</small></p>

# Dense-Evolution-Discovery

<!-- index:start -->
## Index

Every page, in the order of the menu. To search by words, open the [map of the pages](map.md).

### Papers

[Overview](papers/index.md) · [Variance in float32: the paper](papers/float32_variance.md) · [Sound](papers/lerch_sound.md) · [Padua points: the paper](papers/padua_points.md) · [Spherical Lissajous nodes: the paper](papers/spherical_lissajous.md) · [Hurwitz zeta and Lerch transcendent: the paper](papers/hurwitz_lerch.md) · [Hurwitz zeta and Lerch transcendent: the logbook](papers/hurwitz_lerch_logbook.md) · [Variance in float32: Shift, Centring and Compensated Tree Sum](dense_armor_float32_variance.md) · [Making the offline split of a regression tree online](ebst_lagrange_reference.md)

### Numerics

- **Special functions**: [The Mittag-Leffler and Fox H functions on a Mellin-Barnes contour](mittag_leffler_mellin.md) · [A table for Mellin-Barnes integrals, when only z changes](mellin_table.md) · [Modified Clenshaw recurrence for 3-term special functions](modified_clenshaw.md) · [A Legendre series built from a function](legendre_series.md) · [Visual audit of a special function, who answers, and the error against ball arithmetic](visual_audit.md)
- **Hypergeometric 2F1**: [hyp2f1 with large parameters](hyp2f1_large_parameters.md) · [hyp2f1 for Re(z) < 0: cancellation and early stop](hyp2f1_ariadne.md) · [hyp2f1 for abs(z) >= 1.1: the 1/z transformation](hyp2f1_ariadne_387.md) · [hyp2f1 for 0 < a <= 1, b < c < 0, abs(z) near 1](hyp2f1_3716.md) · [hyp2f1 for b - a an integer and abs(z) > 1](hyp2f1_463.md)
- **Zeta, Lerch and Bernoulli numbers**: [The Lerch transcendent and polylogarithms](lerch_transcendent.md) · [Complex Hurwitz zeta in double-double C++17](hurwitz_zeta.md) · [Hurwitz zeta for Re s < 0: the methods of the literature, checked](hurwitz_negative_re_s.md) · [Exact B_2m for a single m: Voronoi congruence and CRT against the tangent numbers](bernoulli_crt.md)
- **Differential equations**: [The general Heun function by analytic continuation](heun_general.md) · [The confluent Heun function](heun_confluent.md) · [Painlevé II, Hastings-McLeod](painleve2.md) · [Quasinormal modes of Kerr black holes](kerr_qnm.md) · [A Caputo fractional differential equation in C++17](fractional_ode.md)
- **Option pricing**: [A European option under the Heston model with the COS method](heston_cos.md) · [A time-fractional Black-Scholes price from one Fox H function](fractional_black_scholes.md)
- **Arithmetic and linear algebra**: [A number made of two doubles, multiplied and added by one double](double_limb.md) · [What the reduction of the argument costs in a number made of two values](double_word_trig_cost.md) · [NaN at the top of the range in a number made of two doubles](double_word_split_overflow.md) · [The action of the matrix exponential on a vector](expmv.md) · [Float32 sums over outer axes](float32_outer_sum.md) · [Einsum on latticed tensors](sparse_latticed_tensors.md)
- **Interpolation and approximation**: [Padua points: interpolation and cubature in two variables](padua_points.md) · [Interpolation points in the cube: approximate Fekete points](padua_points_3d.md) · [Interpolation points in four variables: stacks and QR-Fekete](padua_points_4d.md) · [Interpolation on the sphere with one curve: spherical Lissajous nodes](spherical_lissajous.md) · [Interpolation on the sphere: what it is for, with three simulations](spherical_lissajous_uses.md) · [Heterogeneous-unit bivariate interpolation](unit_interpolation.md) · [Parseval shearlets in 3D, cropped to 5-smooth boxes](shearlets_3d.md)
- **Signals and control**: [findfreqs: a range symmetric for low-pass and high-pass](findfreqs_symmetric_range.md) · [Bode diagrams from a table](bode_from_a_table.md)
- **Sound**: [A tube that changes shape](duct_audio.md)
- **Fractals**: [Deep Mandelbrot](mandelbrot_deep.md) · [A fractal made with the Mittag-Leffler function](mittag_leffler_fractal.md)

### Repository

[Architecture & Ecosystem](repository_architecture.md) · [Legacy experiments (1-25) and datasets](legacy_experiments.md)

### MPS GPU Optimization

[Bucketed SVD + Gate Blocking](mps_gpu_optimization.md)

### Diagnostics & Healing

- **Density-Matrix Diagnostics**: [Sandwiched Renyi Divergence](sandwiched_renyi_density_matrix.md) · [Quantum Ruzsa Key Unitary & Magic Entropy](quantum_ruzsa_magic_entropy.md) · [Classical Shadows: Bug Fix & Magic Entropy Estimation](quantum_shadows_magic_entropy.md) · [Kullback-Leibler Divergence](kullback_leibler_divergence.md)
- **Vector Healing**: [Stratonovich-Projection Vector Healing](stratonovich_vector_healing.md) · [Healing Trigger False-Positive Audit](healing_trigger_false_positive_audit.md) · [Leaky-Switch Differentiable Healing](leaky_differentiable_healing.md) · [ZNE Healing-Branch Sigma Provenance: a Confound](zne_healing_sigma_provenance.md) · [Central Charge (Calabrese-Cardy)](central_charge_calabrese_cardy.md)

### Philosophy

[To be or not to be](to_be_or_not_to_be.md)

### Dense-Armor: Robot Safety Monitoring

- **Sensor Validation**: [Dense-Armor on Real IMU Sensor Data](imu_sensor_validation.md) · [Dense-Armor on Real Lidar Sensor Data](lidar_sensor_validation.md) · [Dense-Armor on Real Robot-Arm Data (LeRobot)](lerobot_calibration_regime_detection.md) · [Real-Time Streaming Latency on Real LeRobot Data](realtime_streaming_lerobot.md)
- **Detection & Drift Algorithms**: [Predicting CUSUM Detectability From Theory](cusum_detectability_theory.md) · [Contributing Drift Detectors to river](river_drift_detector_contribution.md) · [Online Platt Scaling for river](river_platt_scaling.md) · [Neural Bricks for Online and Classic Learning](neural_bricks_plan.md) · [Online Metric Learning: OASIS, LEGO, POLA](river_metric_learning.md) · [StandardScaler.partial_fit overflow for scikit-learn](scikit_learn_overflow.md) · [Cross-Channel Correlation for Robot Fault Detection](cross_channel_correlation_fault_detection.md) · [Deadband/Backlash Gating for Spike/Regime](deadband_gate_spike_regime.md) · [Streaming Causal Deviation Detector](streaming_deviation_detector.md) · [Native Multi-Channel Support](multichannel_wrapper.md) · [Cross-Channel Mahalanobis Fusion (Negative Result)](cross_channel_mahalanobis_imu.md)
- **Safety & Control**: [A Causal Rate Limiter for Real Motor Commands](rate_limiter_real_joint_commands.md) · [A Geometric CBF Filter for Real Robot Commands](geometric_cbf_filter_real_joint_commands.md) · [RoboGuard-Inspired LTL Safety Check (with Claude)](roboguard_inspired_ltl_safety_check.md) · [The Full Safety Chain, Live](live_safety_loop.md) · [A Universal Point-to-Point Trajectory Generator](quintic_trajectory_planner.md) · [A Kinematic Tracking Controller](kinematic_tracking_controller.md)
- **Integration & Deployment**: [A Minimal ROS2 Deviation Node](ros2_deviation_node.md) · [A Real Live Gazebo Physics Loop](gazebo_live_physics_loop.md)
- **Security**: [Indirect Prompt Injection vs. Dense-Armor](agent_indirect_prompt_injection.md) · [A Pre-Reasoning Numeric Shield on Real Attack Telemetry](tool_output_shield.md)

### Dense-Evolution: Quantum Simulation & Physics

- **Materials & Tight-Binding**: [Harrison / VHD Tight-Binding](harrison_tight_binding.md) · [Hubbard Square (Mott Localization, d-Wave Pairing)](hubbard_square_arovas.md) · [Germanium iSWAP Validation](germanium_iswap_validation.md)
- **Noise, Error Mitigation & Validation**: [Photonic Predictive ZNE](photonic_predictive_zne.md) · [JSD-ZNE Noise Generalization](jsd_zne_noise_generalization.md) · [Pink-Noise ZNE Windowed Coherence](pink_noise_zne_windowed_coherence.md) · [Single-Qubit ZNE with Bloch-Ball Projection](single_qubit_bloch_ball_zne.md) · [Single-Qubit Coherence Nudge for ZNE](single_qubit_coherence_zne.md) · [Single-Qubit Population (JSD) Nudge for ZNE](single_qubit_jsd_zne.md) · [Expectation-Value Nudge for ZNE](expectation_nudge_zne.md) · [Cosmic-Ray Burst Validation](cosmic_ray_burst_validation.md) · [Cosmic-Ray Bursts: Zone-Weighted Decoding](cosmic_ray_zone_weighted_decoding.md) · [Finding the Noisy Qubits from the Check Alarms](syndrome_rate_estimator.md) · [VQE + ZNE + Autodiff (No Dense Hamiltonian)](vqe_pauli_sum_zne_autodiff.md)
- **Exotic Physics**: [Traversable-Wormhole Teleportation](wormhole_syk_teleportation.md) · [Negative Time (Weak-Value Group Delay)](negative_time_group_delay.md) · [Quantum Many-Body Scar Investigation](quantum_scar_investigation.md) · [Dynamic Vacuum Pressure Theory](dynamic_vacuum_pressure_theory.md) · [Companion: Z₂ Operator Family (Prisma)](prisma_operator_family.md) · [Supplement: Gentile Statistics](gentile_supplement.md) · [Unified Formula (Lambert W map)](dvpt_unified_formula.md) · [Asymptotic Width of the Pöschl-Teller Ground State](dvpt_poschl_teller_width.md) · [Closing the Inverse Temperature β](dvpt_beta_closure.md) · [Deriving the Operator Parameter μ](dvpt_mu_derivation.md) · [Ghost-Free Horndeski Embedding](ja_horndeski_embedding.md)
- **Simulator Infrastructure**: [Chunk: Distributed & Disk-Backed Simulation](chunk_distributed_disk_experiment.md) · [Chunk: GPU Dynamic-Cap Finding](chunk_gpu_cap_finding.md) · [native_hf: d-Shell Support](native_hf_d_shell_experiment.md) · [Gauge-Safe Gradients at Eigenvalue Degeneracy (Kato)](spectral_evolve_kato_degeneracy.md)
- **CASMI26 Chemistry & QM/MM**: [Isodesmic Bond-Scission Energy](isodesmic_bond_scission_energy.md) · [JAX Spectral Retrieval](jax_spectral_retrieval_casmi26.md) · [QM/MM Region Partitioning + MMFF94 Correction](qmmm_region_partitioning_mmff_correction.md) · [QM/MM Bond Order and Electrostatic Embedding](qmmm_bond_order_and_embedding.md) · [QM/MM Region Utilities](qmmm_utils.md)
<!-- index:end -->

This repository holds measured, reproducible work in numerical computing and quantum simulation, one page per topic, each with the script that produced its numbers. The newest pages are numerics: interpolation on the sphere with one closed curve, the Heun functions, a fractional differential equation, the action of the matrix exponential and two option pricing methods. Next to them are the Dense-Armor experiments on robot safety monitoring and the experiments run on **Dense Evolution**, a *Statevector* quantum simulator with 64-bit double precision (`complex128`) and JAX XLA compilation: Transverse Field Ising Model (TFIM), tight-binding fermions, semiconductor thermodynamics and quantum error mitigation. The older experiments ran on Dense Evolution v8.1.61.

Archived on Zenodo — see [CITATION.cff](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/CITATION.cff) in the repository root, or cite directly via the concept DOI [10.5281/zenodo.21855619](https://doi.org/10.5281/zenodo.21855619).

**New here?** Start with the index above or with the Latest Results below. The 25 earlier experiments, the repository layout and the output datasets are on the page [Legacy experiments](legacy_experiments.md); every claim there links to the exact script that produced it, so you can run it yourself.

---

## 🆕 Latest Results (start here)

- **[Bernoulli numbers: the whole table, and one number with no cache](bernoulli_crt.md)** — B_2 to B_2N with the zeta formula, each value from the one before, against Boost.Math 1.86, with about two digits less of accuracy:

    | Digits | N | Zeta | Boost.Math |
    | ---: | ---: | ---: | ---: |
    | 100 | 2000 | 2.2 ms | 290 ms |
    | 300 | 2000 | 9.5 ms | 438 ms |
    | 1000 | 2000 | 87 ms | 1,007 ms |
    | 1000 | 200 | 33 ms | 12 ms |

    One exact B_2m at m = 4000, with the header `bernoulli_single.hpp`, takes 1.8 s on one thread and 0.66 s on four.
- **[Interpolation on the sphere with one curve](spherical_lissajous.md)** — move a sensor along one curve and rebuild the field on the whole sphere. With a sine basis on Erb's points the interpolant takes one value at the poles and always exists; a 2161 x 3840 grid takes about 0.12 s. Errors in the data are amplified more than with Erb's basis, and no bound is proved. Also as [a paper](papers/spherical_lissajous.md), not peer reviewed.
- **[The general Heun function by analytic continuation](heun_general.md)** and **[the confluent one](heun_confluent.md)** — in Python and C++17, checked against Arb, with an estimate of the error. On 30 random points for each of four sets of parameters the largest errors are 1.7e-10, 1.3e-10, 1.8e-14 and 1.0e-4, the last one a real loss of digits that the estimate reports.
- **[A Caputo fractional differential equation in C++17](fractional_ode.md)** — predictor-corrector on a graded grid. For α = 0.3 and 1,280 steps the largest error goes from 7.4e-4 with equal steps to 2.8e-5 with the graded grid r = 2.
- **[The action of the matrix exponential on a vector](expmv.md)** — the algorithm of Al-Mohy and Higham in a small C++17 header, for real and complex sparse matrices, checked against Arb.
- **[A time-fractional Black-Scholes price from one Fox H function](fractional_black_scholes.md)** — a curve of 101 strikes in 4 to 5 ms, with a largest error of 1.8e-14 against a high-precision integral at 11 strikes.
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
