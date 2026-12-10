# kickmix: the phase 1/sqrt(x), Benchmark I

Benchmark I of the [Google Quantum AI Verifiable Quantum Circuit Compilation](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation) competition asks for a small circuit that applies the phase `exp(2 pi i / sqrt(x))` to a register of 22 qubits. This page gives the task, the score, and the circuits found so far, all measured with the official verifier. Nothing has been submitted to the leaderboard.

## Step 1: the task and the score

The task comes from the verifier and from the paper of the competition ([arXiv:2610.23832](https://arxiv.org/abs/2610.23832)). A submission is a kickmix circuit with one register `x` of 22 qubits, and for every `x` from 1 to 3,133,452 it must apply the phase `1/sqrt(x)` turns, restore `x`, and return every other qubit to zero. The phase error must stay below `2^-24 / sqrt(x)` turns on every shot. Every `x` is run 64 times, 200,540,928 shots in all, because the measurement-based uncomputation (`HMR`, `R`) is random.

The score is `Q * C`, with `Q` the number of qubits and `C` the Toffolis plus a quarter of the T gates per shot. A non-Clifford rotation costs `0.56 log2(1/eps) + 5.3` T gates, with `eps` taken from the tolerance that the circuit leaves unused, so a more accurate circuit pays less for its rotations.

## Step 2: the reference circuit

The reference of the competition normalizes `x` by counting leading pairs of zeros, reads a cubic polynomial for `1/sqrt` from a table indexed by the top three bits, evaluates it with Horner's rule, applies one Newton-Raphson step, phases the result with one rotation per bit, and uncomputes. Measured on Kaggle with the official verifier it gives 260 qubits, 7,735 Toffolis and 37 non-Clifford rotations: a score of **2,076,774**.

## Step 3: a quadratic over 8 intervals

The first circuit (`opt_v4`) replaces the cubic over 4 intervals with a quadratic over 8: four intervals of width 1/4 on [1, 2) and four of width 1/2 on [2, 4). The coefficient table is loaded by Clifford gates, and the coefficient `c2`, the selectors and the Horner scratch are kept in qubits that are still clean. It uses 223 qubits and 6,904 Toffolis, and its score is **1,598,190**.

## Step 4: a linear polynomial over 64 slots

A first variant (`opt_v5`) reads the coefficients from 7 high bits of `x`, which needs 120 products of bits, and 32 extra qubits were allocated for them: 255 qubits and 6,244 Toffolis. It has fewer Toffolis but a higher score (1,656,359), because the score is a product and the extra qubits cost more than the Toffolis saved.

The second variant (`v5.3`) uses 6 high bits, so 64 slots with 57 products of bits, which fit in the qubits that are free in the registers `z` and `square`. The polynomial is linear with a step of 1/16, and the four intervals of [1, 1.25) are split in halves with a correction of the two coefficients, because a plain step of 1/16 left the interval near 1.09 at the edge of the tolerance in an earlier attempt. It uses 224 qubits and 6,204 Toffolis, and its score is **1,446,530**.

## Results

Official verifier, all `x` from 1 to 3,133,452, 64 shots per `x` (200,540,928 shots), run on Kaggle with CPU only and the default salt.

| Circuit | Qubits | Toffolis | Toffolis plus T / 4 | Worst error over tolerance | Score | Against the reference |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Reference | 260 | 7,735 | 7,987.6 | - | 2,076,774 | 1.000 |
| `opt_v4`, quadratic | 223 | 6,904 | 7,166.8 | 0.8846 (x = 2,223,871) | 1,598,190 | 0.770 |
| `opt_v5`, 7 bits | 255 | 6,244 | 6,495.5 | 0.4418 (x = 1,040,511) | 1,656,359 | 0.798 |
| `v5.3`, linear | 224 | 6,204 | 6,457.7 | 0.6772 (x = 1,544,184) | 1,446,530 | 0.697 |

All four use 37 non-Clifford rotations and one T gate. The depth of reaction is 3,554 for `opt_v4`, 3,083 for `opt_v5` and 3,114 for `v5.3`. A partial check (one shot per `x`, `x` up to 3,133,440) takes about 17 seconds on 4 CPUs and the full check about 730 to 810 seconds per circuit.

## Details

### Reproduce

The notebooks and the circuits are in [scripts/kickmix_invsqrt](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/kickmix_invsqrt). Create a Kaggle notebook with the data of the competition attached and no accelerator, upload one of the notebooks, and run it. The verifier is the file `verifiers/invsqrt/verify_submission_invsqrt.py` of the competition data:

```bash
python verifiers/invsqrt/verify_submission_invsqrt.py circuit.kmb --shots-per-x 64
```

### Limits

- The checks use the default salt of the verifier (empty). The random outcomes of `HMR` and `R` depend on the salt; the circuits are built to correct them, but they have not been run with another salt.
- Only Benchmark I. The other two benchmarks, Reed-Solomon decoding and the FeMoCo lookup table, are not covered.
- The partial check leaves out the last 12 values of `x` and uses one shot per `x`; only the full check counts as a verification.
- The terms of the competition (licence, sharing, submission format) are not covered here.
- The score of the reference is measured with the verifier and is slightly different from the 2.08e6 that the paper gives, because the cost of the rotations depends on the margin left by each circuit.

### The circuits

| File | SHA-256 (first 16) |
| :--- | :--- |
| `opt_v4_quad8_223q.kmb` | `4e0dcfa5bcc99089` |
| `opt_v5_255q.kmb` | `fa5686cc6b03b601` |
| `opt_v5_3_224q.kmb` | `de1a3ff186793e03` |
