<img width="1600" height="650" alt="1e-155_three_quarters_fire" src="https://github.com/user-attachments/assets/66bd88fa-be8e-4c29-86b9-a9a0899df6a6" />

# Dense-Evolution-Discovery

[![CI](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/actions/workflows/ci.yml/badge.svg)](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/actions/workflows/ci.yml)
[![DOI](https://zenodo.org/badge/1258407155.svg)](https://doi.org/10.5281/zenodo.21855619)

Measured, reproducible work in numerical computing and quantum simulation: one page per topic, each with the script that produced its numbers, negative results included.

**[Read the documentation](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/)**

## What is inside

- **[Special functions](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/heun_general/)**: Heun, Mittag-Leffler and Fox H, Painlevé II, Kerr quasinormal modes
- **[Hypergeometric 2F1](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/hyp2f1_large_parameters/)**: where SciPy returns nan or wrong digits
- **[Zeta and Lerch](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/lerch_transcendent/)**: Hurwitz zeta, Lerch transcendent, polylogarithms
- **[Interpolation](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/padua_points/)**: Padua points in two, three and four variables
- **[Fractals](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/mandelbrot_deep/)**: deep points of the Mandelbrot set
- **[Robot safety](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/live_safety_loop/)**: Dense-Armor on real sensor and robot-arm data
- **[Quantum simulation](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/legacy_experiments/)**: experiments on [Dense Evolution](https://github.com/tatopenn-cell/Dense-Evolution), error mitigation, chemistry
- **[Papers](https://tatopenn-cell.github.io/Dense-Evolution-Discovery/papers/)**

## Run it

```bash
git clone https://github.com/tatopenn-cell/Dense-Evolution-Discovery.git
cd Dense-Evolution-Discovery
pip install -r requirements-ci.txt
pytest tests/ -v
```

## License and citation

Business Source License 1.1, © 2026 Salvatore Pennacchio; see [LICENSE.md](LICENSE.md). From 1 June 2029 it becomes Apache 2.0. To cite, use [CITATION.cff](CITATION.cff).
