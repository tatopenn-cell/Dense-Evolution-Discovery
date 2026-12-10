# kickmix benchmark I: phase by 1/sqrt(x)

Circuits, notebooks and results for Benchmark I of the Google Quantum AI Verifiable Quantum Circuit Compilation competition on Kaggle: a kickmix circuit that applies the phase `exp(2 pi i / sqrt(x))` to a 22-qubit register `x`, for every `x` from 1 to 3,133,452, within a relative error of 2^-24. The page `docs/kickmix_invsqrt.md` describes the results.

All figures come from the official verifier of the competition (`verifiers/invsqrt/verify_submission_invsqrt.py`), run on Kaggle with CPU only.

| Circuit | File | Qubits | Toffolis | Score |
| :--- | :--- | :---: | :---: | :---: |
| Reference of the competition | not included | 260 | 7,735 | 2,076,774 |
| quadratic, 8 intervals (`opt_v4`) | `circuits/opt_v4_quad8_223q.kmb` | 223 | 6,904 | 1,598,190 |
| 7 high bits (`opt_v5`) | `circuits/opt_v5_255q.kmb` | 255 | 6,244 | 1,656,359 |
| linear, 64 slots (`v5.3`) | `circuits/opt_v5_3_224q.kmb` | 224 | 6,204 | 1,446,530 |

Notebooks (`notebooks/`), written for a Kaggle notebook with the competition data attached and no accelerator:

- `invsqrt_quad8_cpu.ipynb`: builds the quadratic circuit with 8 intervals, tunes it with a partial check and verifies it in full, together with the reference.
- `invsqrt_verify_candidates.ipynb`: verifies `.kmb` files from a dataset, partial check first and full check only if the partial one passes.
- `invsqrt_v53.ipynb`: builds the v5.3 circuit and verifies it.

The `.kmb` files are binary kickmix circuits; to check one, run the verifier of the competition on it.
