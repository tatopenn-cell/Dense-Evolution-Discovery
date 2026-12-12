(function () {
  var DATA = [{"title": "Home", "file": "index.md", "desc": "This repository contains a rigorous empirical study, raw datasets, and quantum error mitigation protocols executed on Dense Evolution (v8.1.61)—a high-performance Statevector quantum…"}, {"title": "Papers", "children": [{"title": "index", "file": "papers/index.md", "desc": "This section collects the work that has been, or is being, turned into a paper. Each entry says what its status is and where the text, the code and the numbers are. The experiment pages of…"}, {"title": "Variance in float32: the paper", "file": "papers/float32_variance.md", "desc": "Salvatore Pennacchio, November 2026."}, {"title": "Variance in float32: Shift, Centring and Compensated Tree Sum", "file": "dense_armor_float32_variance.md", "desc": "Salvatore Pennacchio, October 2026."}]}, {"title": "Numerics", "children": [{"title": "Float32 sums over outer axes", "file": "float32_outer_sum.md", "desc": "Summing a large float32 array over its outer axes in NumPy can stop at 16,777,216. This page shows the problem, why it happens, and a small C loop that gives the correct answer in less time…"}, {"title": "hyp2f1 with large parameters", "file": "hyp2f1_large_parameters.md", "desc": "The Gauss function 2F1(a, b; c; z) of SciPy is wrong by many orders of magnitude for some large parameters. This page measures it, and tests one way to compute two families: a = b with…"}, {"title": "hyp2f1 for Re(z) < 0: cancellation and early stop", "file": "hyp2f1_ariadne.md", "desc": "The Gauss function 2F1(a, b; c; z) of SciPy and xsf loses every digit for some parameters when Re(z) < 0 and abs(z) < 1.1. This page shows why, and a method (hyp2f1ariadne) that fixes the…"}, {"title": "hyp2f1 for abs(z) >= 1.1: the 1/z transformation", "file": "hyp2f1_ariadne_387.md", "desc": "For abs(z) >= 1.1 the Gauss function 2F1(a, b; c; z) of SciPy and xsf is computed with the 1/z transformation, and it loses every digit when a + b - c is large. This page shows why and a…"}, {"title": "hyp2f1 for 0 < a <= 1, b < c < 0, abs(z) near 1", "file": "hyp2f1_3716.md", "desc": "The Gauss function 2F1(a, b; c; z) of SciPy and xsf loses every digit for 0 < a <= 1, b < c < 0 and abs(z) between 0.9 and 1, on almost the whole ring. This page shows the two causes and a…"}, {"title": "hyp2f1 for b - a an integer and abs(z) > 1", "file": "hyp2f1_463.md", "desc": "The Gauss function 2F1(a, a + m; c; z) with m an integer and abs(z) > 1 is returned as nan by SciPy 1.18.1 for large m, and gives wrong digits where it does not. This page describes a…"}, {"title": "findfreqs: a range symmetric for low-pass and high-pass", "file": "findfreqs_symmetric_range.md", "desc": "scipy.signal.findfreqs picks the frequencies at which freqs, freqszpk, bode and freqresp evaluate an analog filter. For a low-pass filter and its mirror-image high-pass the range it picks…"}, {"title": "Bode diagrams from a table", "file": "bode_from_a_table.md", "desc": "A teaching note. A linear system is written as a table with one block per row, and the same table gives the exact diagrams, the straight-line approximation drawn by hand in a control…"}, {"title": "Padua points: interpolation and cubature in two variables", "file": "padua_points.md", "desc": "A teaching note. The Padua points are a set of (n+1)(n+2)/2 points in the square [-1, 1]², the first known near-optimal set for interpolating with polynomials of total degree n. The same…"}, {"title": "Einsum on latticed tensors", "file": "sparse_latticed_tensors.md", "desc": "A sparse latticed tensor keeps a small dense tensor, physical, and places its entries on a lattice of a larger virtual tensor: virtualindex = basis @ physicalindex + offset. The idea is…"}]}, {"title": "Repository", "children": [{"title": "Architecture & Ecosystem", "file": "repository_architecture.md", "desc": "What every script and test file in this repository does, script by script."}]}, {"title": "MPS GPU Optimization", "children": [{"title": "Bucketed SVD + Gate Blocking", "file": "mps_gpu_optimization.md", "desc": "In plain terms: MPSSimulator.runcircuitjit got two real, measured speed improvements — a smarter SVD size (bucketed dispatch) and fusing consecutive gates into one matrix before running…"}]}, {"title": "Diagnostics & Healing", "children": [{"title": "Density-Matrix Diagnostics", "children": [{"title": "Sandwiched Renyi Divergence", "file": "sandwiched_renyi_density_matrix.md", "desc": "In plain terms: when comparing two quantum states -- or checking how noisy one has become versus an ideal target -- you need a mathematical notion of \"distance\" between them. This page…"}, {"title": "Quantum Ruzsa Key Unitary & Magic Entropy", "file": "quantum_ruzsa_magic_entropy.md", "desc": "In plain terms: \"magic\" is a technical measure of how much a quantum state resists being simulated efficiently on a classical computer -- more magic means harder to fake classically. A…"}, {"title": "Classical Shadows: Bug Fix & Magic Entropy Estimation", "file": "quantum_shadows_magic_entropy.md", "desc": "In plain terms: \"classical shadows\" is a technique for estimating properties of a quantum state from a small number of random measurements, instead of needing to fully reconstruct the state…"}, {"title": "Kullback-Leibler Divergence", "file": "kullback_leibler_divergence.md", "desc": "In plain terms: Kullback-Leibler (KL) divergence is a standard way to measure how different two probability distributions are from each other. The healing pipeline's own code already uses…"}]}, {"title": "Vector Healing", "children": [{"title": "Stratonovich-Projection Vector Healing", "file": "stratonovich_vector_healing.md", "desc": "In plain terms: a proposal for a fancier way to patch corrupted or missing data points in a time series (borrowing ideas from a physics paper about randomness on curved spaces) reported a…"}, {"title": "Healing Trigger False-Positive Audit", "file": "healing_trigger_false_positive_audit.md", "desc": "In plain terms: the data-correction (\"healing\") pipeline first has to decide when to kick in -- a \"trigger\" that watches for signs of corrupted data. This page measures how often that…"}, {"title": "Leaky-Switch Differentiable Healing", "file": "leaky_differentiable_healing.md", "desc": "In plain terms: to use the data-correction (\"healing\") step inside a training loop that needs gradients, someone proposed a smoothed, differentiable rewrite of it. This page checks two…"}, {"title": "ZNE Healing-Branch Sigma Provenance: a Confound", "file": "zne_healing_sigma_provenance.md", "desc": "denseevolution.zeronoiseextrapolation's \"healing-adapted\" branch (sigmaatbasenoise, see docs/api/healing.md) perturbs the 3 Richardson coefficients via…"}, {"title": "Central Charge (Calabrese-Cardy)", "file": "central_charge_calabrese_cardy.md", "desc": "In plain terms: every quantum critical point has a number attached to it, called the central charge, that tells you what \"universality class\" it belongs to -- the Ising model's is exactly…"}]}]}, {"title": "Dense-Armor: Robot Safety Monitoring", "children": [{"title": "Sensor Validation", "children": [{"title": "Dense-Armor on Real IMU Sensor Data", "file": "imu_sensor_validation.md", "desc": "Dense-Armor's runtime detectors had only ever been validated on quantum-chemistry simulation output (real physics, but not sensor hardware) and LLM agent latency (real software, but not…"}, {"title": "Dense-Armor on Real Lidar Sensor Data", "file": "lidar_sensor_validation.md", "desc": "Experiment 41 validated Dense-Armor's runtime detectors on a real accelerometer. This experiment does the same for a real rotating lidar -- the sensing modality actually requested -- using…"}, {"title": "Dense-Armor on Real Robot-Arm Data (LeRobot)", "file": "lerobot_calibration_regime_detection.md", "desc": "Experiments 41 and 42 validated Dense-Armor's runtime detectors on a real accelerometer and a real lidar. This experiment looks for an actual, currently-open need rather than a hypothetical…"}, {"title": "Real-Time Streaming Latency on Real LeRobot Data", "file": "realtime_streaming_lerobot.md", "desc": "Prior work (Experiments 48-49) validated MultiChannelStreamingDeviationDetector's correctness -- bit-exact against a hand-written per-channel loop -- and cited an isolated ~18.6kHz…"}]}, {"title": "Detection & Drift Algorithms", "children": [{"title": "Predicting CUSUM Detectability From Theory", "file": "cusum_detectability_theory.md", "desc": "Experiment 42 explained its own 3.3% persistent-drift-detection result with a single ad hoc number: the injected offset sat at \"1.29 sigma of local noise, below the 3.0 threshold.\" That…"}, {"title": "Contributing Drift Detectors to river", "file": "river_drift_detector_contribution.md", "desc": "Same GitHub-issue-research strategy as Experiment 43 (LeRobot): search real, currently-open needs instead of guessing one, and only propose a fix after validating it -- but this time the…"}, {"title": "Online Platt Scaling for river", "file": "river_platt_scaling.md", "desc": "online-ml/river issue #1421 asks for Platt scaling: a small model that takes the probabilities of another classifier and makes them honest. River learns one sample at a time, so the…"}, {"title": "Neural Bricks for Online and Classic Learning", "file": "neural_bricks_plan.md", "desc": "Dense-Armor streams one sample at a time. The next set of modules adds neural bricks, and every brick has two modes that share the same code: a batch or mini-batch (classic) and one sample…"}, {"title": "Online Metric Learning: OASIS, LEGO, POLA", "file": "river_metric_learning.md", "desc": "A k-nearest-neighbours classifier is only as good as its distance. Euclidean distance treats every feature the same; metric learning learns a matrix M so that d(u, v) = sqrt((u - v)^T M (u…"}, {"title": "StandardScaler.partial_fit overflow for scikit-learn", "file": "scikit_learn_overflow.md", "desc": "scikit-learn issue #5602 asks for a fix to StandardScaler.partialfit, which overflows to inf on long streams or on values with a large magnitude. The fix replaces the cumulative sum with…"}, {"title": "Cross-Channel Correlation for Robot Fault Detection", "file": "cross_channel_correlation_fault_detection.md", "desc": "A real, published result -- Anonymous, \"Unsupervised Anomaly Detection for Autonomous Robots via Mahalanobis SVDD with Audio-IMU Fusion\" (arXiv:2505.05811, checked directly via WebFetch…"}, {"title": "Deadband/Backlash Gating for Spike/Regime", "file": "deadband_gate_spike_regime.md", "desc": "Experiment 43's own addendum closed with seven independent, real-data-tested candidate fixes for the spike/regime labeling gap, all rejected -- and a specific conclusion: the signal being…"}, {"title": "Streaming Causal Deviation Detector", "file": "streaming_deviation_detector.md", "desc": "Real robot control loops run at 30-100Hz and can't wait for a batch array -- but reading arbiter.classifysegments' own implementation line by line first (not assuming) found a real…"}, {"title": "Native Multi-Channel Support", "file": "multichannel_wrapper.md", "desc": "Second standard building block toward real robotics adoption. Every real robotics experiment in this repo -- LeRobot's 6 joints (Experiments 43, 46, 47), the UCI HAR IMU's multiple axes…"}, {"title": "Cross-Channel Mahalanobis Fusion (Negative Result)", "file": "cross_channel_mahalanobis_imu.md", "desc": "The Mahalanobis-SVDD Audio-IMU paper (Yang, Zhao et al. 2025, arXiv:2505.05811, indexed in quantumrag) claims a fault can break the normal correlation between two sensor channels without…"}]}, {"title": "Safety & Control", "children": [{"title": "A Causal Rate Limiter for Real Motor Commands", "file": "rate_limiter_real_joint_commands.md", "desc": "prog.txt's roadmap named motor-command damping as the second half of a sensor-LLM-motor robotics pipeline. An earlier attempt with healingfilter (and a causal rewrite of it, kept private --…"}, {"title": "A Geometric CBF Filter for Real Robot Commands", "file": "geometric_cbf_filter_real_joint_commands.md", "desc": "prog.txt's roadmap named spatial safety (never letting a command drive a robot into a forbidden region) as a real gap beyond kinematic rate limiting: ratelimitedfollower bounds how fast a…"}, {"title": "RoboGuard-Inspired LTL Safety Check (with Claude)", "file": "roboguard_inspired_ltl_safety_check.md", "desc": "prog.txt's roadmap named the \"contextual/semantic\" safety layer -- checking whether a robot's plan violates a natural-language safety rule, not just whether a single command violates a…"}, {"title": "The Full Safety Chain, Live", "file": "live_safety_loop.md", "desc": "Every real, promoted Dense-Armor safety primitive, chained into one loop and driven by real physics, not recorded data:"}, {"title": "A Universal Point-to-Point Trajectory Generator", "file": "quintic_trajectory_planner.md", "desc": "Two real papers (both read in full, not trusted from a summary) proposed very different scopes for a \"universal\" trajectory planner: Lozer, Scalera, Boscariol & Gasparetto, \"Planning…"}, {"title": "A Kinematic Tracking Controller", "file": "kinematic_tracking_controller.md", "desc": "The \"universal controller\" project note in prog.txt asked for a controller layer between quintictrajectory (generates a reference) and ratelimiter/cbffilter (keep whatever follows the…"}]}, {"title": "Integration & Deployment", "children": [{"title": "A Minimal ROS2 Deviation Node", "file": "ros2_deviation_node.md", "desc": "Third standard building block toward real robotics adoption -- the single most \"standard\" ecosystem integration point: practically every real robotics stack (Gazebo, TurtleBot, IsaacLab,…"}, {"title": "A Real Live Gazebo Physics Loop", "file": "gazebo_live_physics_loop.md", "desc": "Experiment 50's ROS2 node was tested against a fake publisher (a synthetic script feeding made-up JointState messages). This experiment closes that gap for real: a real Gazebo simulation,…"}]}, {"title": "Security", "children": [{"title": "Indirect Prompt Injection vs. Dense-Armor", "file": "agent_indirect_prompt_injection.md", "desc": "Dense-Armor 1.1.12 shipped two new runtime detectors -- cusumdetector (a change-point detector for slow, sustained drift) and onesidedupperfilter (a false-positive reducer for latency-style…"}, {"title": "A Pre-Reasoning Numeric Shield on Real Attack Telemetry", "file": "tool_output_shield.md", "desc": "An agent that calls an external tool and gets back a number usually treats that number as fact the instant it arrives -- before any reasoning happens. This experiment asks a narrower…"}]}]}, {"title": "Dense-Evolution: Quantum Simulation & Physics", "children": [{"title": "Materials & Tight-Binding", "children": [{"title": "Harrison / VHD Tight-Binding", "file": "harrison_tight_binding.md", "desc": "The implementation lives in the main library: harrisontb.py / vhdtb.py. This page is the full experimental validation record."}, {"title": "Hubbard Square (Mott Localization, d-Wave Pairing)", "file": "hubbard_square_arovas.md", "desc": "In plain terms: the Hubbard model is the simplest description of electrons that both hop between neighboring atoms AND feel a real energy cost for two electrons sharing the same site (Pauli…"}, {"title": "Germanium iSWAP Validation", "file": "germanium_iswap_validation.md", "desc": "In plain terms: a paper published just days before this experiment demonstrated a new, fast two-qubit gate on a real quantum chip made from germanium. This page reproduces their result…"}]}, {"title": "Noise, Error Mitigation & Validation", "children": [{"title": "Photonic Predictive ZNE", "file": "photonic_predictive_zne.md", "desc": "The general-purpose znedensitymatrix and the promoted jsdpredictiveznedensitymatrix live in the main library: denseevolution.mitigation (shipped in dense-evolution>=8.1.56). This page is…"}, {"title": "JSD-ZNE Noise Generalization", "file": "jsd_zne_noise_generalization.md", "desc": "Both signals on this page are now in the main library: denseevolution.mitigation -- jsdpredictiveznedensitymatrix (classical JSD, validated on photon-loss/amplitude-damping, see Photonic…"}, {"title": "Pink-Noise ZNE Windowed Coherence", "file": "pink_noise_zne_windowed_coherence.md", "desc": "Negative result. denseevolution.noise.pinknoisepeff (real 1/f-spectrum noise, Timmer & Koenig 1995 spectral synthesis) is a shipped library feature. This page documents an attempt to build…"}, {"title": "Single-Qubit ZNE with Bloch-Ball Projection", "file": "single_qubit_bloch_ball_zne.md", "desc": "Variant 1 of issue #243. Script: scripts/noisemitigationvalidation/singlequbitblochballzne.py."}, {"title": "Single-Qubit Coherence Nudge for ZNE", "file": "single_qubit_coherence_zne.md", "desc": "Variant 2 of issue #243. Script: scripts/noisemitigationvalidation/singlequbitcoherencezne.py. Negative result."}, {"title": "Single-Qubit Population (JSD) Nudge for ZNE", "file": "single_qubit_jsd_zne.md", "desc": "Variant 3 of issue #243. Script: scripts/noisemitigationvalidation/singlequbitjsdzne.py. Negative result."}, {"title": "Expectation-Value Nudge for ZNE", "file": "expectation_nudge_zne.md", "desc": "Script: scripts/noisemitigationvalidation/expectationnudgezne.py. Negative result."}, {"title": "Cosmic-Ray Burst Validation", "file": "cosmic_ray_burst_validation.md", "desc": "In plain terms: a stray cosmic ray hitting a quantum chip can knock out many qubits at once for a brief window, then recovery happens gradually over milliseconds -- a real, measured effect…"}, {"title": "Cosmic-Ray Bursts: Zone-Weighted Decoding", "file": "cosmic_ray_zone_weighted_decoding.md", "desc": "In plain terms: a cosmic ray hits a superconducting chip, errors first concentrate on a few qubits, then spread until the whole chip is affected. This page asks whether a decoder that knows…"}, {"title": "Finding the Noisy Qubits from the Check Alarms", "file": "syndrome_rate_estimator.md", "desc": "A quantum computer that protects its data does not look at the data. It looks at a few helper qubits, called checks, that ring an alarm when two neighbouring data qubits disagree. The list…"}, {"title": "VQE + ZNE + Autodiff (No Dense Hamiltonian)", "file": "vqe_pauli_sum_zne_autodiff.md", "desc": "In plain terms: to find a molecule's ground-state energy on a quantum computer (VQE, Variational Quantum Eigensolver), you need two things at every optimization step: the current energy,…"}]}, {"title": "Exotic Physics", "children": [{"title": "Traversable-Wormhole Teleportation", "file": "wormhole_syk_teleportation.md", "desc": "The implementation lives in the main library: dashboardcore.wormhole, built on denseevolution.fermions/.entropy/.trotter (all shipped in dense-evolution>=8.1.49, with their own unit test…"}, {"title": "Negative Time (Weak-Value Group Delay)", "file": "negative_time_group_delay.md", "desc": "In plain terms: when a pulse of light passes through a cloud of atoms, some of that light's energy is briefly \"stored\" as an atomic excitation before the photon continues on. A 2024…"}, {"title": "Quantum Many-Body Scar Investigation", "file": "quantum_scar_investigation.md", "desc": "In parole semplici: nel 2017 sono state osservate per la prima volta le \"quantum many-body scars\" -- stati quantistici speciali che rifiutano di raggiungere l'equilibrio termico come…"}, {"title": "Dynamic Vacuum Pressure Theory", "children": [{"title": "Dynamic Vacuum Pressure Theory", "file": "dynamic_vacuum_pressure_theory.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026 (revised)"}, {"title": "Companion: Z₂ Operator Family (Prisma)", "file": "prisma_operator_family.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026"}, {"title": "Supplement: Gentile Statistics", "file": "gentile_supplement.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026"}, {"title": "Unified Formula (Lambert W map)", "file": "dvpt_unified_formula.md", "desc": "- the complete equation — below on this page - scripts/dvpt/dvptunifiedformulatest.py — numerical verification"}, {"title": "Asymptotic Width of the Pöschl-Teller Ground State", "file": "dvpt_poschl_teller_width.md", "desc": "Salvatore Pennacchio — Independent Researcher — October 2026"}, {"title": "Closing the Inverse Temperature β", "file": "dvpt_beta_closure.md", "desc": "Salvatore Pennacchio — Independent Researcher — October 2026"}, {"title": "Deriving the Operator Parameter μ", "file": "dvpt_mu_derivation.md", "desc": "Salvatore Pennacchio — Independent Researcher — October 2026"}, {"title": "Ghost-Free Horndeski Embedding", "file": "ja_horndeski_embedding.md", "desc": "Salvatore Pennacchio — Independent Researcher — September 2026"}]}]}, {"title": "Simulator Infrastructure", "children": [{"title": "Chunk: Distributed & Disk-Backed Simulation", "file": "chunk_distributed_disk_experiment.md", "desc": "The implementation lives in the main library: denseevolution.Chunk (shipped in dense-evolution>=8.1.67, with its own unit test suite in the main repo). This page is the experimental log for…"}, {"title": "Chunk: GPU Dynamic-Cap Finding", "file": "chunk_gpu_cap_finding.md", "desc": "denseevolution.chunk.getdynamicchunk already reads the ACTIVE compute device's real available memory (device.memorystats() on GPU/TPU, falling back to psutil.virtualmemory() on CPU) -- that…"}, {"title": "native_hf: d-Shell Support", "file": "native_hf_d_shell_experiment.md", "desc": "The implementation lives in the main library: denseevolution.nativehf (not yet released to PyPI at the time this page was written -- see the note at the bottom). This page is the…"}, {"title": "Gauge-Safe Gradients at Eigenvalue Degeneracy (Kato)", "file": "spectral_evolve_kato_degeneracy.md", "desc": "A Hermitian matrix H has real eigenvalues lambda and orthonormal eigenvectors V. Many physics quantities are built from H through its eigendecomposition, e.g. time evolution exp(-iHt) = V…"}]}, {"title": "CASMI26 Chemistry & QM/MM", "children": [{"title": "Isodesmic Bond-Scission Energy", "file": "isodesmic_bond_scission_energy.md", "desc": "Two molecules with the same formula (isomers) can pack their atoms differently, so a bond in one isn't equally strong in the other. Cutting a bond, capping both new ends with a hydrogen,…"}, {"title": "JAX Spectral Retrieval", "file": "jax_spectral_retrieval_casmi26.md", "desc": "Matching a real MS/MS spectrum to the right candidate molecule out of thousands is a retrieval problem: encode the spectrum, encode each candidate, and score them by similarity. This…"}, {"title": "QM/MM Region Partitioning + MMFF94 Correction", "file": "qmmm_region_partitioning_mmff_correction.md", "desc": "The isodesmic-scission-energy feature (see Isodesmic bond-scission energy) hits a real scaling wall on competition-scale molecules: STO-3G on a 20-heavy-atom molecule needs ~140 basis…"}, {"title": "QM/MM Bond Order and Electrostatic Embedding", "file": "qmmm_bond_order_and_embedding.md", "desc": "Two follow-up experiments to QM/MM region partitioning's steps 1-4, each with a real, honest result -- one still open, one reversed from negative to positive on a second test."}, {"title": "QM/MM Region Utilities", "file": "qmmm_utils.md", "desc": "Every QM/MM experiment in this repo (issue #283) needs the same three pieces: pick which atoms are \"QM\", cut a valid molecule out of them, and optionally weight that choice by something…"}]}]}];

  var scripts = document.getElementsByTagName("script");
  var ROOT = "";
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
      if (n.file) {
        out.push({ title: n.title, file: n.file, desc: n.desc || "", path: path.slice() });
      } else {
        flatten(n.children, path.concat([n.title]), out);
      }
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
    var territories = [];
    var byName = {};
    pages.forEach(function (p) {
      var name = p.path.length ? p.path[0] : "Top level";
      if (!byName[name]) { byName[name] = { name: name, pages: [] }; territories.push(byName[name]); }
      byName[name].pages.push(p);
    });

    root.innerHTML = "";
    var bar = el("div", "smap-bar");
    var input = el("input", "smap-search");
    input.type = "search";
    input.placeholder = "Search " + pages.length + " pages by title, section or first line";
    input.setAttribute("aria-label", "Search pages");
    var count = el("span", "smap-count", "");
    var bAll = el("button", "smap-btn", "Expand all");
    var bNone = el("button", "smap-btn", "Collapse all");
    bar.appendChild(input); bar.appendChild(count); bar.appendChild(bAll); bar.appendChild(bNone);
    root.appendChild(bar);

    var detail = el("div", "smap-detail");
    detail.setAttribute("aria-live", "polite");
    detail.textContent = "Click a page to read its first line; click Open to go there.";
    root.appendChild(detail);

    var grid = el("div", "smap-grid");
    root.appendChild(grid);

    var cards = [];
    territories.forEach(function (t, ti) {
      var card = el("section", "smap-card");
      card.style.setProperty("--smap-hue", String((ti * 47 + 200) % 360));
      var head = el("button", "smap-head");
      var title = el("span", "smap-title", t.name);
      var badge = el("span", "smap-badge", String(t.pages.length));
      head.appendChild(title); head.appendChild(badge);
      head.setAttribute("aria-expanded", "true");
      card.appendChild(head);
      var body = el("div", "smap-body");
      var groups = [];
      var gmap = {};
      t.pages.forEach(function (p) {
        var g = p.path.length > 1 ? p.path.slice(1).join(" / ") : "";
        if (!gmap[g]) { gmap[g] = { name: g, pages: [] }; groups.push(gmap[g]); }
        gmap[g].pages.push(p);
      });
      var chips = [];
      groups.forEach(function (g) {
        var box = el("div", "smap-group");
        if (g.name) box.appendChild(el("div", "smap-gname", g.name));
        var list = el("div", "smap-chips");
        g.pages.forEach(function (p) {
          var chip = el("button", "smap-chip", p.title);
          chip.type = "button";
          chip.setAttribute("data-file", p.file);
          chip.addEventListener("click", function () { show(p); });
          list.appendChild(chip);
          chips.push({ el: chip, page: p, box: box });
        });
        box.appendChild(list);
        body.appendChild(box);
      });
      card.appendChild(body);
      head.addEventListener("click", function () {
        var open = card.classList.toggle("smap-closed");
        head.setAttribute("aria-expanded", open ? "false" : "true");
      });
      grid.appendChild(card);
      cards.push({ el: card, head: head, chips: chips, name: t.name });
    });

    function show(p) {
      detail.innerHTML = "";
      detail.appendChild(el("strong", "", p.title));
      detail.appendChild(el("div", "smap-dpath", (p.path.length ? p.path.join(" / ") : "Top level")));
      detail.appendChild(el("p", "", p.desc || "(no description)"));
      var a = el("a", "md-button smap-open", "Open page");
      a.href = href(p.file);
      detail.appendChild(a);
    }

    function filter() {
      var q = input.value.trim().toLowerCase();
      var words = q ? q.split(/\s+/) : [];
      var shown = 0;
      cards.forEach(function (c) {
        var any = 0;
        c.chips.forEach(function (x) {
          var hay = (x.page.title + " " + x.page.path.join(" ") + " " + x.page.desc).toLowerCase();
          var ok = words.every(function (w) { return hay.indexOf(w) >= 0; });
          x.el.style.display = ok ? "" : "none";
          x.el.classList.toggle("smap-hit", ok && words.length > 0);
          if (ok) { any++; shown++; }
        });
        c.chips.forEach(function (x) {
          var visible = false;
          x.box.querySelectorAll(".smap-chip").forEach(function (ch) { if (ch.style.display !== "none") visible = true; });
          x.box.style.display = visible ? "" : "none";
        });
        c.el.style.display = any ? "" : "none";
        if (words.length && any) { c.el.classList.remove("smap-closed"); c.head.setAttribute("aria-expanded", "true"); }
      });
      count.textContent = shown + " of " + pages.length;
      if (history.replaceState) {
        history.replaceState(null, "", q ? "#q=" + encodeURIComponent(q) : location.pathname + location.search);
      }
    }

    input.addEventListener("input", filter);
    bAll.addEventListener("click", function () {
      cards.forEach(function (c) { c.el.classList.remove("smap-closed"); c.head.setAttribute("aria-expanded", "true"); });
    });
    bNone.addEventListener("click", function () {
      cards.forEach(function (c) { c.el.classList.add("smap-closed"); c.head.setAttribute("aria-expanded", "false"); });
    });

    var m = /[#&]q=([^&]*)/.exec(location.hash || "");
    if (m) { input.value = decodeURIComponent(m[1]); }
    filter();
  }

  function init() {
    var root = document.getElementById("sitemap-root");
    if (root) build(root);
  }

  if (typeof document$ !== "undefined" && document$.subscribe) {
    document$.subscribe(init);
  } else if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
