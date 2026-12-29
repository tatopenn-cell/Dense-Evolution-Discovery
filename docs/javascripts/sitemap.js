(function () {
  var DATA = [{"title": "Home", "file": "index.md", "desc": "Every page, in the order of the menu. To search by words, open the map of the pages."}, {"title": "Map of the pages", "file": "map.md", "desc": "Every page of this site, in cards by section. Type in the box to filter by title, section or the first line of a page, or choose a section above the cards. Click a page to open it. The…"}, {"title": "Papers", "children": [{"title": "index", "file": "papers/index.md", "desc": "This section collects the work that has been, or is being, turned into a paper. Each entry says what its status is and where the text, the code and the numbers are. The experiment pages of…"}, {"title": "Variance in float32: the paper", "file": "papers/float32_variance.md", "desc": "Salvatore Pennacchio, November 2026."}, {"title": "Sound", "file": "papers/lerch_sound.md", "desc": "Salvatore Pennacchio, December 2026. Analytic synthesis with the Lerch transcendent. The full paper as a PDF."}, {"title": "Padua points: the paper", "file": "papers/padua_points.md", "desc": "Salvatore Pennacchio, December 2026."}, {"title": "Hurwitz zeta and Lerch transcendent: the paper", "file": "papers/hurwitz_lerch.md", "desc": "Salvatore Pennacchio, December 2026."}, {"title": "Hurwitz zeta and Lerch transcendent: the logbook", "file": "papers/hurwitz_lerch_logbook.md", "desc": "Salvatore Pennacchio, December 2026."}, {"title": "Variance in float32: Shift, Centring and Compensated Tree Sum", "file": "dense_armor_float32_variance.md", "desc": "Salvatore Pennacchio, October 2026."}, {"title": "Making the offline split of a regression tree online", "file": "ebst_lagrange_reference.md", "desc": "Salvatore Pennacchio, Dense-Armor v1.1.31, October 2026."}]}, {"title": "Numerics", "children": [{"title": "Special functions and differential equations", "children": [{"title": "The Mittag-Leffler and Fox H functions on a Mellin-Barnes contour", "file": "mittag_leffler_mellin.md", "desc": "The two-parameter Mittag-Leffler function is the series"}, {"title": "The general Heun function by analytic continuation", "file": "heun_general.md", "desc": "The general Heun function Hl(a, q; α, β, γ, δ; z) is the solution with value 1 at z = 0 of"}, {"title": "The confluent Heun function", "file": "heun_confluent.md", "desc": "The confluent Heun function HeunC(q, α, γ, δ, ε; z) is the solution with value 1 at z = 0 of the equation in the form of the DLMF,"}, {"title": "Painlevé II, Hastings-McLeod", "file": "painleve2.md", "desc": "The second Painlevé equation is y'' = 2y³ + zy. Among its solutions, the one of Hastings and McLeod decreases like the Airy function Ai(z) on the right and grows like √(−z/2) on the left,…"}, {"title": "Quasinormal modes of Kerr black holes", "file": "kerr_qnm.md", "desc": "A black hole that is disturbed rings with complex frequencies, the quasinormal modes: the real part is the pitch and the imaginary part the damping. This page computes the fundamental…"}, {"title": "Modified Clenshaw recurrence for 3-term special functions", "file": "modified_clenshaw.md", "desc": "In January 2020 C. Kormanyos and N. Thompson listed \"Modified Clenshaw recurrence for all special functions governed by 3-term recurrence relations\" as the opening item of the feature…"}]}, {"title": "Hypergeometric 2F1", "children": [{"title": "hyp2f1 with large parameters", "file": "hyp2f1_large_parameters.md", "desc": "The Gauss function 2F1(a, b; c; z) of SciPy is wrong by many orders of magnitude for some large parameters. This page measures it, and tests one way to compute two families: a = b with…"}, {"title": "hyp2f1 for Re(z) < 0: cancellation and early stop", "file": "hyp2f1_ariadne.md", "desc": "The Gauss function 2F1(a, b; c; z) of SciPy and xsf loses every digit for some parameters when Re(z) < 0 and abs(z) < 1.1. This page shows why, and a method (hyp2f1ariadne) that fixes the…"}, {"title": "hyp2f1 for abs(z) >= 1.1: the 1/z transformation", "file": "hyp2f1_ariadne_387.md", "desc": "For abs(z) >= 1.1 the Gauss function 2F1(a, b; c; z) of SciPy and xsf is computed with the 1/z transformation, and it loses every digit when a + b - c is large. This page shows why and a…"}, {"title": "hyp2f1 for 0 < a <= 1, b < c < 0, abs(z) near 1", "file": "hyp2f1_3716.md", "desc": "The Gauss function 2F1(a, b; c; z) of SciPy and xsf loses every digit for 0 < a <= 1, b < c < 0 and abs(z) between 0.9 and 1, on almost the whole ring. This page shows the two causes and a…"}, {"title": "hyp2f1 for b - a an integer and abs(z) > 1", "file": "hyp2f1_463.md", "desc": "The Gauss function 2F1(a, a + m; c; z) with m an integer and abs(z) > 1 is returned as nan by SciPy 1.18.1 for large m, and gives wrong digits where it does not. This page describes a…"}]}, {"title": "Zeta, Lerch and Bernoulli numbers", "children": [{"title": "The Lerch transcendent and polylogarithms", "file": "lerch_transcendent.md", "desc": "The Lerch transcendent Φ(z, s, a) = Σ z^k (a + k)^(-s), the sum over k ≥ 0, contains the Hurwitz zeta function (z = 1), the Riemann zeta function (z = 1, a = 1) and the polylogarithm Lis(z)…"}, {"title": "Complex Hurwitz zeta in double-double C++17", "file": "hurwitz_zeta.md", "desc": "The Hurwitz zeta function ζ(s, a) = Σ (a + k)^(-s), the sum over k ≥ 0, is the Riemann zeta function for a = 1, and it is the building block of the Lerch transcendent and of the…"}, {"title": "Hurwitz zeta for Re s < 0: the methods of the literature, checked", "file": "hurwitz_negative_re_s.md", "desc": "Abstract. Boost.Math's hurwitzzeta (boostorg/math#1722) falls back to double-double arithmetic for Re(s) < 0, where the direct series does not converge and cancellation is severe;…"}, {"title": "Exact B_2m for a single m: Voronoi congruence and CRT against the tangent numbers", "file": "bernoulli_crt.md", "desc": "The Bernoulli numbers of Boost.Math are computed all at once, B2 up to B2n, from the tangent numbers, and kept in a cache. In January 2020 C. Kormanyos asked, in the wish list of…"}]}, {"title": "Interpolation and approximation", "children": [{"title": "Padua points: interpolation and cubature in two variables", "file": "padua_points.md", "desc": "A teaching note, and the code that goes with it. The Padua points are a set of (n+1)(n+2)/2 points in the square [-1, 1]², the first known near-optimal set for interpolating with…"}, {"title": "Interpolation points in the cube: approximate Fekete points", "file": "padua_points_3d.md", "desc": "A teaching note, and the measurements behind it. In two variables the Padua points (Padua points) give a set of (n+1)(n+2)/2 points of the square with a Lebesgue constant that grows like…"}, {"title": "Interpolation points in four variables: stacks and QR-Fekete", "file": "padua_points_4d.md", "desc": "A teaching note, and the measurements behind it. It continues the note on the cube: which points of the hypercube [-1, 1]⁴ interpolate polynomials of total degree n, and how large is the…"}, {"title": "Heterogeneous-unit bivariate interpolation", "file": "unit_interpolation.md", "desc": "In February 2020 boostorg/math#314 (consolidated into the boostorg/math#303 wishlist) requested support for distinct physical unit types (e.g. boost::units::quantity) across independent and…"}, {"title": "Parseval shearlets in 3D, cropped to 5-smooth boxes", "file": "shearlets_3d.md", "desc": "A shearlet system covers the Fourier space of a volume with windows that are long in one direction and thin in the others, at several scales and many orientations, so that a surface in the…"}]}, {"title": "Signals and control", "children": [{"title": "findfreqs: a range symmetric for low-pass and high-pass", "file": "findfreqs_symmetric_range.md", "desc": "scipy.signal.findfreqs picks the frequencies at which freqs, freqszpk, bode and freqresp evaluate an analog filter. For a low-pass filter and its mirror-image high-pass the range it picks…"}, {"title": "Bode diagrams from a table", "file": "bode_from_a_table.md", "desc": "A teaching note. A linear system is written as a table with one block per row, and the same table gives the exact diagrams, the straight-line approximation drawn by hand in a control…"}]}, {"title": "Arrays and float32", "children": [{"title": "Float32 sums over outer axes", "file": "float32_outer_sum.md", "desc": "Summing a large float32 array over its outer axes in NumPy can stop at 16,777,216. This page shows the problem, why it happens, and a small C loop that gives the correct answer in less time…"}, {"title": "Einsum on latticed tensors", "file": "sparse_latticed_tensors.md", "desc": "A sparse latticed tensor keeps a small dense tensor, physical, and places its entries on a lattice of a larger virtual tensor: virtualindex = basis @ physicalindex + offset. The idea is…"}]}, {"title": "Fractals", "children": [{"title": "Deep Mandelbrot", "file": "mandelbrot_deep.md", "desc": "A minibrot is a small copy of the Mandelbrot set inside itself. This page finds one whose size is about 10⁻¹⁰⁴⁸ and draws it. The methods used are known ones (Newton's method for the…"}]}]}, {"title": "Repository", "children": [{"title": "Architecture & Ecosystem", "file": "repository_architecture.md", "desc": "What every script and test file in this repository does, script by script."}, {"title": "Legacy experiments (1-25) and datasets", "file": "legacy_experiments.md", "desc": "This page keeps, unchanged, what used to follow the front page: the earlier highlights, the repository layout and architecture, the 25 numbered experiments, how to reproduce them and the…"}]}, {"title": "MPS GPU Optimization", "children": [{"title": "Bucketed SVD + Gate Blocking", "file": "mps_gpu_optimization.md", "desc": "In plain terms: MPSSimulator.runcircuitjit got two real, measured speed improvements — a smarter SVD size (bucketed dispatch) and fusing consecutive gates into one matrix before running…"}]}, {"title": "Diagnostics & Healing", "children": [{"title": "Density-Matrix Diagnostics", "children": [{"title": "Sandwiched Renyi Divergence", "file": "sandwiched_renyi_density_matrix.md", "desc": "In plain terms: when comparing two quantum states -- or checking how noisy one has become versus an ideal target -- you need a mathematical notion of \"distance\" between them. This page…"}, {"title": "Quantum Ruzsa Key Unitary & Magic Entropy", "file": "quantum_ruzsa_magic_entropy.md", "desc": "In plain terms: \"magic\" is a technical measure of how much a quantum state resists being simulated efficiently on a classical computer -- more magic means harder to fake classically. A…"}, {"title": "Classical Shadows: Bug Fix & Magic Entropy Estimation", "file": "quantum_shadows_magic_entropy.md", "desc": "In plain terms: \"classical shadows\" is a technique for estimating properties of a quantum state from a small number of random measurements, instead of needing to fully reconstruct the state…"}, {"title": "Kullback-Leibler Divergence", "file": "kullback_leibler_divergence.md", "desc": "In plain terms: Kullback-Leibler (KL) divergence is a standard way to measure how different two probability distributions are from each other. The healing pipeline's own code already uses…"}]}, {"title": "Vector Healing", "children": [{"title": "Stratonovich-Projection Vector Healing", "file": "stratonovich_vector_healing.md", "desc": "In plain terms: a proposal for a fancier way to patch corrupted or missing data points in a time series (borrowing ideas from a physics paper about randomness on curved spaces) reported a…"}, {"title": "Healing Trigger False-Positive Audit", "file": "healing_trigger_false_positive_audit.md", "desc": "In plain terms: the data-correction (\"healing\") pipeline first has to decide when to kick in -- a \"trigger\" that watches for signs of corrupted data. This page measures how often that…"}, {"title": "Leaky-Switch Differentiable Healing", "file": "leaky_differentiable_healing.md", "desc": "In plain terms: to use the data-correction (\"healing\") step inside a training loop that needs gradients, someone proposed a smoothed, differentiable rewrite of it. This page checks two…"}, {"title": "ZNE Healing-Branch Sigma Provenance: a Confound", "file": "zne_healing_sigma_provenance.md", "desc": "denseevolution.zeronoiseextrapolation's \"healing-adapted\" branch (sigmaatbasenoise, see docs/api/healing.md) perturbs the 3 Richardson coefficients via…"}, {"title": "Central Charge (Calabrese-Cardy)", "file": "central_charge_calabrese_cardy.md", "desc": "In plain terms: every quantum critical point has a number attached to it, called the central charge, that tells you what \"universality class\" it belongs to -- the Ising model's is exactly…"}]}]}, {"title": "Philosophy", "children": [{"title": "To be or not to be", "file": "to_be_or_not_to_be.md", "desc": "An essay on the perimeter of the unknown, on a definition of being, on why it tends to be lost in modern life, and on a rule for acting. It is a position, not a result: nothing here is…"}]}, {"title": "Dense-Armor: Robot Safety Monitoring", "children": [{"title": "Sensor Validation", "children": [{"title": "Dense-Armor on Real IMU Sensor Data", "file": "imu_sensor_validation.md", "desc": "Dense-Armor's runtime detectors had only ever been validated on quantum-chemistry simulation output (real physics, but not sensor hardware) and LLM agent latency (real software, but not…"}, {"title": "Dense-Armor on Real Lidar Sensor Data", "file": "lidar_sensor_validation.md", "desc": "Experiment 41 validated Dense-Armor's runtime detectors on a real accelerometer. This experiment does the same for a real rotating lidar -- the sensing modality actually requested -- using…"}, {"title": "Dense-Armor on Real Robot-Arm Data (LeRobot)", "file": "lerobot_calibration_regime_detection.md", "desc": "Experiments 41 and 42 validated Dense-Armor's runtime detectors on a real accelerometer and a real lidar. This experiment looks for an actual, currently-open need rather than a hypothetical…"}, {"title": "Real-Time Streaming Latency on Real LeRobot Data", "file": "realtime_streaming_lerobot.md", "desc": "Prior work (Experiments 48-49) validated MultiChannelStreamingDeviationDetector's correctness -- bit-exact against a hand-written per-channel loop -- and cited an isolated ~18.6kHz…"}]}, {"title": "Detection & Drift Algorithms", "children": [{"title": "Predicting CUSUM Detectability From Theory", "file": "cusum_detectability_theory.md", "desc": "Experiment 42 explained its own 3.3% persistent-drift-detection result with a single ad hoc number: the injected offset sat at \"1.29 sigma of local noise, below the 3.0 threshold.\" That…"}, {"title": "Contributing Drift Detectors to river", "file": "river_drift_detector_contribution.md", "desc": "Same GitHub-issue-research strategy as Experiment 43 (LeRobot): search real, currently-open needs instead of guessing one, and only propose a fix after validating it -- but this time the…"}, {"title": "Online Platt Scaling for river", "file": "river_platt_scaling.md", "desc": "online-ml/river issue #1421 asks for Platt scaling: a small model that takes the probabilities of another classifier and makes them honest. River learns one sample at a time, so the…"}, {"title": "Neural Bricks for Online and Classic Learning", "file": "neural_bricks_plan.md", "desc": "Dense-Armor streams one sample at a time. The next set of modules adds neural bricks, and every brick has two modes that share the same code: a batch or mini-batch (classic) and one sample…"}, {"title": "Online Metric Learning: OASIS, LEGO, POLA", "file": "river_metric_learning.md", "desc": "A k-nearest-neighbours classifier is only as good as its distance. Euclidean distance treats every feature the same; metric learning learns a matrix M so that d(u, v) = sqrt((u - v)^T M (u…"}, {"title": "StandardScaler.partial_fit overflow for scikit-learn", "file": "scikit_learn_overflow.md", "desc": "scikit-learn issue #5602 asks for a fix to StandardScaler.partialfit, which overflows to inf on long streams or on values with a large magnitude. The fix replaces the cumulative sum with…"}, {"title": "Cross-Channel Correlation for Robot Fault Detection", "file": "cross_channel_correlation_fault_detection.md", "desc": "A real, published result -- Anonymous, \"Unsupervised Anomaly Detection for Autonomous Robots via Mahalanobis SVDD with Audio-IMU Fusion\" (arXiv:2505.05811, checked directly via WebFetch…"}, {"title": "Deadband/Backlash Gating for Spike/Regime", "file": "deadband_gate_spike_regime.md", "desc": "Experiment 43's own addendum closed with seven independent, real-data-tested candidate fixes for the spike/regime labeling gap, all rejected -- and a specific conclusion: the signal being…"}, {"title": "Streaming Causal Deviation Detector", "file": "streaming_deviation_detector.md", "desc": "Real robot control loops run at 30-100Hz and can't wait for a batch array -- but reading arbiter.classifysegments' own implementation line by line first (not assuming) found a real…"}, {"title": "Native Multi-Channel Support", "file": "multichannel_wrapper.md", "desc": "Second standard building block toward real robotics adoption. Every real robotics experiment in this repo -- LeRobot's 6 joints (Experiments 43, 46, 47), the UCI HAR IMU's multiple axes…"}, {"title": "Cross-Channel Mahalanobis Fusion (Negative Result)", "file": "cross_channel_mahalanobis_imu.md", "desc": "The Mahalanobis-SVDD Audio-IMU paper (Yang, Zhao et al. 2025, arXiv:2505.05811, indexed in quantumrag) claims a fault can break the normal correlation between two sensor channels without…"}]}, {"title": "Safety & Control", "children": [{"title": "A Causal Rate Limiter for Real Motor Commands", "file": "rate_limiter_real_joint_commands.md", "desc": "prog.txt's roadmap named motor-command damping as the second half of a sensor-LLM-motor robotics pipeline. An earlier attempt with healingfilter (and a causal rewrite of it, kept private --…"}, {"title": "A Geometric CBF Filter for Real Robot Commands", "file": "geometric_cbf_filter_real_joint_commands.md", "desc": "prog.txt's roadmap named spatial safety (never letting a command drive a robot into a forbidden region) as a real gap beyond kinematic rate limiting: ratelimitedfollower bounds how fast a…"}, {"title": "RoboGuard-Inspired LTL Safety Check (with Claude)", "file": "roboguard_inspired_ltl_safety_check.md", "desc": "prog.txt's roadmap named the \"contextual/semantic\" safety layer -- checking whether a robot's plan violates a natural-language safety rule, not just whether a single command violates a…"}, {"title": "The Full Safety Chain, Live", "file": "live_safety_loop.md", "desc": "Every real, promoted Dense-Armor safety primitive, chained into one loop and driven by real physics, not recorded data:"}, {"title": "A Universal Point-to-Point Trajectory Generator", "file": "quintic_trajectory_planner.md", "desc": "Two real papers (both read in full, not trusted from a summary) proposed very different scopes for a \"universal\" trajectory planner: Lozer, Scalera, Boscariol & Gasparetto, \"Planning…"}, {"title": "A Kinematic Tracking Controller", "file": "kinematic_tracking_controller.md", "desc": "The \"universal controller\" project note in prog.txt asked for a controller layer between quintictrajectory (generates a reference) and ratelimiter/cbffilter (keep whatever follows the…"}]}, {"title": "Integration & Deployment", "children": [{"title": "A Minimal ROS2 Deviation Node", "file": "ros2_deviation_node.md", "desc": "Third standard building block toward real robotics adoption -- the single most \"standard\" ecosystem integration point: practically every real robotics stack (Gazebo, TurtleBot, IsaacLab,…"}, {"title": "A Real Live Gazebo Physics Loop", "file": "gazebo_live_physics_loop.md", "desc": "Experiment 50's ROS2 node was tested against a fake publisher (a synthetic script feeding made-up JointState messages). This experiment closes that gap for real: a real Gazebo simulation,…"}]}, {"title": "Security", "children": [{"title": "Indirect Prompt Injection vs. Dense-Armor", "file": "agent_indirect_prompt_injection.md", "desc": "Dense-Armor 1.1.12 shipped two new runtime detectors -- cusumdetector (a change-point detector for slow, sustained drift) and onesidedupperfilter (a false-positive reducer for latency-style…"}, {"title": "A Pre-Reasoning Numeric Shield on Real Attack Telemetry", "file": "tool_output_shield.md", "desc": "An agent that calls an external tool and gets back a number usually treats that number as fact the instant it arrives -- before any reasoning happens. This experiment asks a narrower…"}]}]}, {"title": "Dense-Evolution: Quantum Simulation & Physics", "children": [{"title": "Materials & Tight-Binding", "children": [{"title": "Harrison / VHD Tight-Binding", "file": "harrison_tight_binding.md", "desc": "The implementation lives in the main library: harrisontb.py / vhdtb.py. This page is the full experimental validation record."}, {"title": "Hubbard Square (Mott Localization, d-Wave Pairing)", "file": "hubbard_square_arovas.md", "desc": "In plain terms: the Hubbard model is the simplest description of electrons that both hop between neighboring atoms AND feel a real energy cost for two electrons sharing the same site (Pauli…"}, {"title": "Germanium iSWAP Validation", "file": "germanium_iswap_validation.md", "desc": "In plain terms: a paper published just days before this experiment demonstrated a new, fast two-qubit gate on a real quantum chip made from germanium. This page reproduces their result…"}]}, {"title": "Noise, Error Mitigation & Validation", "children": [{"title": "Photonic Predictive ZNE", "file": "photonic_predictive_zne.md", "desc": "The general-purpose znedensitymatrix and the promoted jsdpredictiveznedensitymatrix live in the main library: denseevolution.mitigation (shipped in dense-evolution>=8.1.56). This page is…"}, {"title": "JSD-ZNE Noise Generalization", "file": "jsd_zne_noise_generalization.md", "desc": "Both signals on this page are now in the main library: denseevolution.mitigation -- jsdpredictiveznedensitymatrix (classical JSD, validated on photon-loss/amplitude-damping, see Photonic…"}, {"title": "Pink-Noise ZNE Windowed Coherence", "file": "pink_noise_zne_windowed_coherence.md", "desc": "Negative result. denseevolution.noise.pinknoisepeff (real 1/f-spectrum noise, Timmer & Koenig 1995 spectral synthesis) is a shipped library feature. This page documents an attempt to build…"}, {"title": "Single-Qubit ZNE with Bloch-Ball Projection", "file": "single_qubit_bloch_ball_zne.md", "desc": "Variant 1 of issue #243. Script: scripts/noisemitigationvalidation/singlequbitblochballzne.py."}, {"title": "Single-Qubit Coherence Nudge for ZNE", "file": "single_qubit_coherence_zne.md", "desc": "Variant 2 of issue #243. Script: scripts/noisemitigationvalidation/singlequbitcoherencezne.py. Negative result."}, {"title": "Single-Qubit Population (JSD) Nudge for ZNE", "file": "single_qubit_jsd_zne.md", "desc": "Variant 3 of issue #243. Script: scripts/noisemitigationvalidation/singlequbitjsdzne.py. Negative result."}, {"title": "Expectation-Value Nudge for ZNE", "file": "expectation_nudge_zne.md", "desc": "Script: scripts/noisemitigationvalidation/expectationnudgezne.py. Negative result."}, {"title": "Cosmic-Ray Burst Validation", "file": "cosmic_ray_burst_validation.md", "desc": "In plain terms: a stray cosmic ray hitting a quantum chip can knock out many qubits at once for a brief window, then recovery happens gradually over milliseconds -- a real, measured effect…"}, {"title": "Cosmic-Ray Bursts: Zone-Weighted Decoding", "file": "cosmic_ray_zone_weighted_decoding.md", "desc": "In plain terms: a cosmic ray hits a superconducting chip, errors first concentrate on a few qubits, then spread until the whole chip is affected. This page asks whether a decoder that knows…"}, {"title": "Finding the Noisy Qubits from the Check Alarms", "file": "syndrome_rate_estimator.md", "desc": "A quantum computer that protects its data does not look at the data. It looks at a few helper qubits, called checks, that ring an alarm when two neighbouring data qubits disagree. The list…"}, {"title": "VQE + ZNE + Autodiff (No Dense Hamiltonian)", "file": "vqe_pauli_sum_zne_autodiff.md", "desc": "In plain terms: to find a molecule's ground-state energy on a quantum computer (VQE, Variational Quantum Eigensolver), you need two things at every optimization step: the current energy,…"}]}, {"title": "Exotic Physics", "children": [{"title": "Traversable-Wormhole Teleportation", "file": "wormhole_syk_teleportation.md", "desc": "The implementation lives in the main library: dashboardcore.wormhole, built on denseevolution.fermions/.entropy/.trotter (all shipped in dense-evolution>=8.1.49, with their own unit test…"}, {"title": "Negative Time (Weak-Value Group Delay)", "file": "negative_time_group_delay.md", "desc": "In plain terms: when a pulse of light passes through a cloud of atoms, some of that light's energy is briefly \"stored\" as an atomic excitation before the photon continues on. A 2024…"}, {"title": "Quantum Many-Body Scar Investigation", "file": "quantum_scar_investigation.md", "desc": "In parole semplici: nel 2017 sono state osservate per la prima volta le \"quantum many-body scars\" -- stati quantistici speciali che rifiutano di raggiungere l'equilibrio termico come…"}, {"title": "Dynamic Vacuum Pressure Theory", "children": [{"title": "Dynamic Vacuum Pressure Theory", "file": "dynamic_vacuum_pressure_theory.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026 (revised)"}, {"title": "Companion: Z₂ Operator Family (Prisma)", "file": "prisma_operator_family.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026"}, {"title": "Supplement: Gentile Statistics", "file": "gentile_supplement.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026"}, {"title": "Unified Formula (Lambert W map)", "file": "dvpt_unified_formula.md", "desc": "- the complete equation — below on this page - scripts/dvpt/dvptunifiedformulatest.py — numerical verification"}, {"title": "Asymptotic Width of the Pöschl-Teller Ground State", "file": "dvpt_poschl_teller_width.md", "desc": "Salvatore Pennacchio — Independent Researcher — October 2026"}, {"title": "Closing the Inverse Temperature β", "file": "dvpt_beta_closure.md", "desc": "Salvatore Pennacchio — Independent Researcher — October 2026"}, {"title": "Deriving the Operator Parameter μ", "file": "dvpt_mu_derivation.md", "desc": "Salvatore Pennacchio — Independent Researcher — October 2026"}, {"title": "Ghost-Free Horndeski Embedding", "file": "ja_horndeski_embedding.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026"}]}]}, {"title": "Simulator Infrastructure", "children": [{"title": "Chunk: Distributed & Disk-Backed Simulation", "file": "chunk_distributed_disk_experiment.md", "desc": "The implementation lives in the main library: denseevolution.Chunk (shipped in dense-evolution>=8.1.67, with its own unit test suite in the main repo). This page is the experimental log for…"}, {"title": "Chunk: GPU Dynamic-Cap Finding", "file": "chunk_gpu_cap_finding.md", "desc": "denseevolution.chunk.getdynamicchunk already reads the ACTIVE compute device's real available memory (device.memorystats() on GPU/TPU, falling back to psutil.virtualmemory() on CPU) -- that…"}, {"title": "native_hf: d-Shell Support", "file": "native_hf_d_shell_experiment.md", "desc": "The implementation lives in the main library: denseevolution.nativehf (not yet released to PyPI at the time this page was written -- see the note at the bottom). This page is the…"}, {"title": "Gauge-Safe Gradients at Eigenvalue Degeneracy (Kato)", "file": "spectral_evolve_kato_degeneracy.md", "desc": "A Hermitian matrix H has real eigenvalues lambda and orthonormal eigenvectors V. Many physics quantities are built from H through its eigendecomposition, e.g. time evolution exp(-iHt) = V…"}]}, {"title": "CASMI26 Chemistry & QM/MM", "children": [{"title": "Isodesmic Bond-Scission Energy", "file": "isodesmic_bond_scission_energy.md", "desc": "Two molecules with the same formula (isomers) can pack their atoms differently, so a bond in one isn't equally strong in the other. Cutting a bond, capping both new ends with a hydrogen,…"}, {"title": "JAX Spectral Retrieval", "file": "jax_spectral_retrieval_casmi26.md", "desc": "Matching a real MS/MS spectrum to the right candidate molecule out of thousands is a retrieval problem: encode the spectrum, encode each candidate, and score them by similarity. This…"}, {"title": "QM/MM Region Partitioning + MMFF94 Correction", "file": "qmmm_region_partitioning_mmff_correction.md", "desc": "The isodesmic-scission-energy feature (see Isodesmic bond-scission energy) hits a real scaling wall on competition-scale molecules: STO-3G on a 20-heavy-atom molecule needs ~140 basis…"}, {"title": "QM/MM Bond Order and Electrostatic Embedding", "file": "qmmm_bond_order_and_embedding.md", "desc": "Two follow-up experiments to QM/MM region partitioning's steps 1-4, each with a real, honest result -- one still open, one reversed from negative to positive on a second test."}, {"title": "QM/MM Region Utilities", "file": "qmmm_utils.md", "desc": "Every QM/MM experiment in this repo (issue #283) needs the same three pieces: pick which atoms are \"QM\", cut a valid molecule out of them, and optionally weight that choice by something…"}]}]}];

  var MACROS = [
    { label: "All", key: "" },
    { label: "Numerics", key: "Numerics" },
    { label: "Papers", key: "Papers" },
    { label: "Dense-Armor", key: "Dense-Armor" },
    { label: "Dense-Evolution", key: "Dense-Evolution" },
    { label: "Diagnostics", key: "Diagnostics" }
  ];
  var PREVIEW = 6;

  var ROOT = "";
  var scripts = document.getElementsByTagName("script");
  for (var i = 0; i < scripts.length; i++) {
    var s = scripts[i].src || "";
    var k = s.indexOf("javascripts/sitemap.js");
    if (k >= 0) { ROOT = s.substring(0, k); break; }
  }

  function href(file) {
    if (file === "index.md") return ROOT;
    if (file.slice(-9) === "/index.md") return ROOT + file.slice(0, -8);
    return ROOT + file.replace(/\.md$/, "/");
  }

  function flatten(nodes, path, out) {
    nodes.forEach(function (n) {
      if (n.file) { out.push({ title: n.title, file: n.file, desc: n.desc || "", path: path.slice() }); }
      else { flatten(n.children, path.concat([n.title]), out); }
    });
    return out;
  }

  function el(tag, cls, text) {
    var e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text !== undefined) e.textContent = text;
    return e;
  }

  function build(root) {
    var pages = flatten(DATA, [], []);
    var terr = [];
    var byName = {};
    pages.forEach(function (p) {
      var name = p.path.length ? p.path[0] : "Top level";
      if (!byName[name]) { byName[name] = { name: name, pages: [] }; terr.push(byName[name]); }
      byName[name].pages.push(p);
    });

    root.innerHTML = "";
    root.className = "smap";

    var bar = el("div", "smap-bar");
    var box = el("label", "smap-searchbox");
    box.appendChild(el("span", "smap-icon", "\u2315"));
    var input = el("input", "smap-search");
    input.type = "search";
    input.placeholder = "Search " + pages.length + " pages by title, section or first line";
    input.setAttribute("aria-label", "Search pages");
    box.appendChild(input);
    bar.appendChild(box);
    var count = el("span", "smap-count", "");
    bar.appendChild(count);
    root.appendChild(bar);

    var chipRow = el("div", "smap-filters");
    chipRow.setAttribute("role", "group");
    chipRow.setAttribute("aria-label", "Filter by section");
    var macro = "";
    var pills = [];
    MACROS.forEach(function (m) {
      var b = el("button", "smap-pill", m.label);
      b.type = "button";
      b.setAttribute("aria-pressed", m.key === "" ? "true" : "false");
      b.addEventListener("click", function () {
        macro = m.key;
        pills.forEach(function (x) { x.el.setAttribute("aria-pressed", x.key === macro ? "true" : "false"); });
        apply();
      });
      chipRow.appendChild(b);
      pills.push({ el: b, key: m.key });
    });
    root.appendChild(chipRow);

    var grid = el("div", "smap-grid");
    root.appendChild(grid);
    var empty = el("p", "smap-empty", "No page matches.");
    empty.style.display = "none";
    root.appendChild(empty);

    var cards = [];
    terr.forEach(function (t) {
      var card = el("section", "smap-card");
      var head = el("div", "smap-head");
      head.appendChild(el("h2", "smap-title", t.name));
      var badge = el("span", "smap-badge", String(t.pages.length));
      head.appendChild(badge);
      card.appendChild(head);
      var list = el("div", "smap-list");
      var items = [];
      var lastGroup = null;
      t.pages.forEach(function (p) {
        var g = p.path.length > 1 ? p.path.slice(1).join(" / ") : "";
        var label = null;
        if (g !== lastGroup && g) { label = el("div", "smap-gname", g); }
        lastGroup = g;
        var a = el("a", "smap-item");
        a.href = href(p.file);
        a.appendChild(el("span", "smap-ititle", p.title));
        if (p.desc) { a.appendChild(el("span", "smap-idesc", p.desc)); }
        if (label) { list.appendChild(label); }
        list.appendChild(a);
        items.push({ a: a, label: label, page: p, group: g });
      });
      card.appendChild(list);
      var more = el("button", "smap-more", "");
      more.type = "button";
      card.appendChild(more);
      var c = { el: card, badge: badge, items: items, more: more, expanded: false, terr: t };
      more.addEventListener("click", function () { c.expanded = !c.expanded; apply(); });
      grid.appendChild(card);
      cards.push(c);
    });

    function inMacro(c) {
      return macro === "" || c.terr.name.indexOf(macro) === 0;
    }

    function apply() {
      var q = input.value.trim().toLowerCase();
      var words = q ? q.split(/\s+/) : [];
      var total = 0;
      var visibleCards = 0;
      cards.forEach(function (c) {
        if (!inMacro(c)) { c.el.style.display = "none"; return; }
        var matched = [];
        c.items.forEach(function (x) {
          var hay = (x.page.title + " " + x.page.path.join(" ") + " " + x.page.desc).toLowerCase();
          var ok = words.every(function (w) { return hay.indexOf(w) >= 0; });
          if (ok) { matched.push(x); }
          x.a.style.display = "none";
          if (x.label) { x.label.style.display = "none"; }
        });
        var limit = (words.length || c.expanded) ? matched.length : Math.min(PREVIEW, matched.length);
        matched.forEach(function (x, idx) {
          if (idx < limit) {
            x.a.style.display = "";
            if (x.label) { x.label.style.display = ""; }
          }
        });
        c.badge.textContent = words.length ? matched.length + " / " + c.items.length : String(c.items.length);
        if (matched.length > PREVIEW && !words.length) {
          c.more.style.display = "";
          c.more.textContent = c.expanded ? "Show fewer" : "Show all " + matched.length;
        } else {
          c.more.style.display = "none";
        }
        total += matched.length;
        c.el.style.display = matched.length ? "" : "none";
        if (matched.length) { visibleCards++; }
      });
      count.textContent = total + " of " + pages.length;
      empty.style.display = total ? "none" : "";
      if (history.replaceState) {
        history.replaceState(null, "", q ? "#q=" + encodeURIComponent(q) : location.pathname + location.search);
      }
    }

    input.addEventListener("input", apply);
    var m = /[#&]q=([^&]*)/.exec(location.hash || "");
    if (m) { input.value = decodeURIComponent(m[1]); }
    apply();
  }

  function init() {
    var root = document.getElementById("sitemap-root");
    if (root) { build(root); }
  }

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
