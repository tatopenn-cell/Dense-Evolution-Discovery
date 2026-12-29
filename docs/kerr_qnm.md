# Quasinormal modes of Kerr black holes: Leaver's method in a C++17 header

![Four frequency planes of a rotating black hole, one for each spin: wheels of colour mark the zeros and poles of Leaver's continued fraction, and a white circle marks the fundamental mode](assets/kerr_qnm/phase.png)

A black hole that is disturbed rings with complex frequencies, the **quasinormal modes**: the real part is the pitch and the imaginary part the damping. This page computes the fundamental gravitational mode with l = 2 of a rotating (Kerr) black hole, for every m and for spins a/M from 0 to 0.98, with a C++17 header without dynamic memory, and compares it with a published table.

**The method is Leaver's (1985).** Nothing in it is new. What is here is an implementation and its check.

The files are in `scripts/qnm/`; run the examples from that folder. Frequencies are in units G = c = 1, given as Mω, with time dependence e^(−iωt).

## Step 1: one mode

`qnm::fundamental_l2(a_over_M, m)` returns Mω, the angular separation constant A and a flag.

```cpp
#include <cstdio>
#include "kerr_qnm.hpp"
int main() {
  const auto r = qnm::fundamental_l2(0.7, 2);
  std::printf("%.10f %.10f\n", r.omega.real(), r.omega.imag());
}
```

This prints `0.5326002436 -0.0807928732`: the mode with l = m = 2 of a black hole with a/M = 0.7.

## Step 2: what is solved

Two boundary conditions fix the frequency: only waves going in at the horizon, only waves going out at infinity. Leaver writes the solution as a series whose coefficients obey a three-term recurrence; the series satisfies both conditions when a continued fraction built from the recurrence vanishes.

For a rotating black hole there are two such fractions, one for the radial equation and one for the angular equation, and two unknowns, ω and A. The header solves the angular one for A at each trial ω and the radial one for ω, both by the secant method. It starts from the value at a = 0 and increases the spin in steps of at most 0.02.

## Step 3: what the modes look like

![Real part and minus the imaginary part of M omega against the spin a/M, for m = +2, 0 and -2](assets/kerr_qnm/spin.png)

For m = +2 the frequency rises and the damping falls as the spin grows: at a/M = 0.98 the mode rings much longer than for a black hole at rest. For m = −2 the frequency falls and the damping changes little. `python kerr_qnm_figure.py` draws this figure with the header.

| a/M | m = 2 | m = 0 | m = −2 |
|---|---|---|---|
| 0 | 0.373672 − 0.088962i | 0.373672 − 0.088962i | 0.373672 − 0.088962i |
| 0.7 | 0.532600 − 0.080793i | 0.394129 − 0.084453i | 0.309808 − 0.088717i |
| 0.9 | 0.671614 − 0.064869i | 0.412004 − 0.078483i | 0.297244 − 0.088281i |
| 0.98 | 0.825429 − 0.038630i | 0.422254 − 0.073532i | 0.292663 − 0.088079i |

## The modes in the complex plane

In the figure at the top of the page each panel is the plane of the frequency Mω for one spin, with m = 2. The picture is the radial continued fraction of Step 2, computed at every point with the separation constant solved there. Its **zeros are the quasinormal modes**. The **colour** is the argument of the fraction and the **bands** follow its modulus. The white circle is the mode computed by `qnm::fundamental_l2`: it sits on a zero, and it moves to the right and towards the real axis as the spin grows.

The other wheels of colour are further zeros, the tones that die faster, or poles of the fraction; they were not identified or checked. Low in each panel the picture depends on where the fraction is cut: between 600 and 2400 terms, on a coarser grid, no point with Im Mω above −0.4 changes by more than 1 %, while over the whole panel up to 3.3 % of the points do, at a/M = 0.98. The figure is drawn by `python kerr_qnm_plane.py`.

## Step 4: the comparison with the published table

The GRIT group distributes the frequencies of Berti, Cardoso and Starinets. `kerr_qnm_check.py` downloads the l = 2 file, computes every point of the fundamental mode with a/M ≤ 0.98, and compares.

```bash
pip install python-flint matplotlib
python kerr_qnm_check.py
```

| m | points | median difference in Mω | largest | at a/M | largest difference in A |
|---:|---:|---:|---:|---:|---:|
| 2 | 9801 | 2.9e-11 | 4.9e-10 | 0.0167 | 1.0e-08 |
| 1 | 9801 | 2.8e-11 | 5.0e-10 | 0.0209 | 1.0e-08 |
| 0 | 9801 | 2.8e-11 | 5.0e-09 | 0.98 | 1.0e-08 |
| −1 | 9801 | 3.2e-11 | 7.9e-08 | 0.98 | 7.4e-08 |
| −2 | 9801 | 3.6e-11 | 5.2e-07 | 0.98 | 1.2e-06 |

![Fundamental l = 2 modes in the complex plane for the five values of m, spins from 0 to 0.98, with the published values as circles](assets/kerr_qnm/modes.png)

The largest differences are at a/M = 0.98 with negative m. On a sample of 30 points, which includes those spins and values of m, the header gives the same frequency with 600 and with 4000 terms (6.2e-14) and the same as ball arithmetic in 200 bits (6.5e-16). The cause of the differences from the table was not investigated.

## Step 5: the comparison with Leaver's article

Leaver's tables 2 and 3 give 2Mω and A for l = 2, m = 0 and ±1, with his rotation parameter a from 0 to ½, so a/M = 2a. `python kerr_qnm_leaver.py` computes the 21 entries with a ≤ 0.49.

In 20 of them the frequency differs by less than 1e-6 in 2Mω and the separation constant by less than 1e-5, which is the size of the last printed digit. The exception is m = 1 at a = 0.1: the article prints a real part of 0.776500, while the header, ball arithmetic and the GRIT table all give 0.7764956398.

## Step 6: an independent look at the angular equation

The angular equation is a [confluent Heun equation](heun_confluent.md). With k₁ = |m + 2|/2, k₂ = |m − 2|/2 and c = aω (in units 2M = 1), the function regular at one pole is HeunC(q, 4c(1 + k₁ + k₂ − 2), 2k₁ + 1, 2k₂ + 1, 4c; z) with q = 2c(2k₁ − 1) − (k₁ + k₂)(k₁ + k₂ + 1) + c² + 2 + A, and it stays bounded at z = 1 only for the right A.

`python kerr_qnm.py` evaluates it near z = 1. For a/M = 0.7 and m = 0 the absolute values at z = 0.99, 0.999 and 0.9999 are 0.834, 0.832, 0.832; with A moved by 1e-4 they are 0.823, 0.155, 95.6. For m = −2 the divergence is much stronger, and at z = 0.9999 the error estimate of the Heun evaluation rises to 2e-2 even at the right A: that point must not be used.

## Times

| a/M | one mode |
|---:|---:|
| 0 | 0.09 ms |
| 0.3 | 1.9 ms |
| 0.7 | 5.7 ms |
| 0.98 | 8.9 ms |

The time grows with the spin because each call starts at a = 0. Medians of seven calls on an Intel i5-8250U, clang (through zig 0.17.1) at `-O2` on Windows. The program counts the calls to `operator new` during a computation: there are none.

## Limits

1. **Only l = 2, n = 0**, gravitational perturbations. Other l, overtones and other spins of the field were not implemented.
2. **a/M from 0 to 0.98.** Outside this range the function returns NaN in the flag and the values. The extremal case needs a different treatment.
3. **Not a blind search.** The mode is followed from the Schwarzschild value.
4. **The check is against a table,** computed by others with the same method; it shows that the implementation agrees with it, not an independent physical result.
5. GCC and embedded processors were not tried.

## References and data

- E. W. Leaver, *An analytic representation for the quasi-normal modes of Kerr black holes*, Proc. R. Soc. Lond. A 402, 285 (1985). The header uses its equations (19)–(21) for the angular part and (24)–(27) for the radial part, in the same units.
- E. Berti, V. Cardoso, A. O. Starinets, *Quasinormal modes of black holes and black branes*, Class. Quantum Grav. 26, 163001 (2009), arXiv:0905.2975.
- Data: the file `l2.tar.gz` of the [GRIT ringdown page](https://centra.tecnico.ulisboa.pt/network/grit/files/ringdown/). It is downloaded by the script and not copied into this repository.

The differences of all five values of m are in `scripts/qnm/kerr_qnm_table.csv`, the times in `kerr_qnm_timing.csv`.
