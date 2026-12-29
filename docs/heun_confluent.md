# The confluent Heun function

![Four phase portraits of the confluent Heun function; colour shows the argument of the value and the bands follow its modulus](assets/heun_confluent/phase.png)

The confluent Heun function HeunC(q, α, γ, δ, ε; z) is the solution with value 1 at z = 0 of the equation in the form of the DLMF,

$$w'' + \left(\frac{\gamma}{z} + \frac{\delta}{z-1} + \varepsilon\right) w' + \frac{\alpha z - q}{z(z-1)}\, w = 0 .$$

It has regular singular points at 0 and 1 and an irregular one at infinity. This page evaluates it with the method of [the general Heun function](heun_general.md): the series at 0, Taylor steps along the segment to z, and an estimate of the error. It is in Python and in a C++17 header without dynamic memory, and it is checked against ball arithmetic.

The files are in `scripts/heun/`; run the examples from that folder.

## Step 1: one value

```python
from heun_confluent import heun_confluent_auto

v, e = heun_confluent_auto(0.3, 0.7, 1.5, 0.8, 1.2, 4 + 2j)
print(f"{v:.12f} {e:.1e}")
```

This prints `0.419710979525+0.027946389825j 3.8e-15`: the value and the estimate of its relative error. The function returns NaN when the segment to z passes through 1, which includes real z of 1 or more, and when γ is zero or a negative integer.

## Step 2: a case with a known answer

For δ = 0 and q = α the equation becomes the one of Kummer's function, and HeunC(α, α, γ, 0, ε; z) = ₁F₁(α/ε; γ; −εz), which Arb computes.

```python
from flint import acb
from heun_confluent import heun_confluent_auto

al, ga, ep, z = 0.7, 1.5, 1.2, 4 + 2j
v, e = heun_confluent_auto(al, al, ga, 0, ep, z)
r = complex(acb(-ep * z.real, -ep * z.imag).hypgeom_1f1(al / ep, ga))
print(f"{abs(v - r) / abs(r):.1e}")
```

This prints `1.6e-15`, the relative error.

## Step 3: a solution much smaller than the others

For α = εγ, q = α and δ = 0 the solution is e^(−εz). For Re(εz) > 0 the other solutions of the equation are much larger, so the rounding errors grow and cover it.

```python
import cmath
from heun_confluent import heun_confluent_checked, heun_confluent_auto

z = 30 * cmath.exp(0.3j)
for f in (heun_confluent_checked, heun_confluent_auto):
    v, e = f(1.5, 1.5, 1.5, 0, 1, z)
    r = cmath.exp(-z)
    print(f"{abs(v - r) / abs(r):.1e} {e:.1e}")
```

This prints, as true error and estimate:

```
3.4e-06 2.4e-05
0.0e+00 7.0e-15
```

The second line is the automatic choice; in this example the new factor w is the constant 1, so the gain is the largest possible, and the tables below include cases where it is not. The substitution y = e^(−εz) w gives an equation of the same kind, with q − εγ, α − ε(γ+δ) and −ε:

$$\mathrm{HeunC}(q, \alpha, \gamma, \delta, \varepsilon; z) = e^{-\varepsilon z}\, \mathrm{HeunC}(q - \varepsilon\gamma,\ \alpha - \varepsilon(\gamma+\delta),\ \gamma, \delta, -\varepsilon; z).$$

In the new equation the factor w is not small against the others. `heun_confluent_auto` computes the direct form; if its estimate is above 1e-13 it computes the second form too and returns the one with the smaller estimate.

![Relative error against the size of epsilon z for the solution exp(-epsilon z), direct form and automatic choice](assets/heun_confluent/recessive.png)

## Step 4: the same function in C++17

```cpp
#include <cstdio>
#include "heun_confluent.hpp"
int main() {
  const heun::confluent::params p{0.3, 0.7, 1.5, 0.8, 1.2};
  const auto r = heun::confluent::value_auto(p, {4.0, 2.0});
  std::printf("%.12f %.12f %.1e\n", r.value.real(), r.value.imag(), r.error);
}
```

This prints `0.419710979525 0.027946389825 6.3e-15`. The names are `value`, `value_checked` and `value_auto`, and nothing is allocated on the heap.

## The function in the complex plane

In the figure at the top of the page: the **colour** is the argument of the value and the **bands** follow its modulus, doubling from one band to the next. Where all colours meet in a point there is a zero. The sharp line that leaves the point 1 to the right is the cut: the two sides belong to different branches. The dense stripes are where the argument of the value turns quickly, towards the irregular point at infinity.

| panel | q | α | γ | δ | ε | largest error on 30 points |
|---|---|---|---|---|---|---:|
| top left | −20 | 1 | 2 | 1 | 1 | 1.3e-14 |
| top right | 0 | 1 | −6.5 | 1 | 2 | 4.6e-14 |
| bottom left | 30i | 5 | 1.5 | 1.5 | 4 | 6.3e-11 |
| bottom right | 0 | 20 | 1.5 | 0.5 | 0 | 2.2e-14 |

The values are those of `heun_confluent_auto`. The errors are relative, against the Arb reference of Step 5, at points drawn at random (seed 7). The figure is drawn by `python heun_confluent_figure.py`, which compiles `heun_confluent_grid.cpp` and writes `heun_confluent_figure.csv`.

## Step 5: the check against ball arithmetic

```bash
pip install python-flint matplotlib
python heun_confluent_arb.py
python heun_confluent_cpp.py
```

The first script tests the Python module and the second the header, on the same 1312 cases, with `python-flint` in 400 bits.

| C++ header, automatic choice | cases | median error | largest | above 1e-8 |
|---|---:|---:|---:|---:|
| ₁F₁, abs(z) up to 5, 15 and 40 | 650 | 2.4e-16 or less | 7.1e-15 | 0 |
| ₁F₁, ε and α large | 150 | 3.6e-16 | 5.2e-14 | 0 |
| ₂F₁ (α = 0, ε = 0), abs(z) up to 10 | 300 | 2.9e-16 | 7.5e-13 | 0 |
| general parameters, abs(z) up to 8 | 60 | 2.3e-16 | 7.0e-15 | 0 |
| general parameters, abs(εz) 10 to 30 | 40 | 7.6e-16 | 1.1e-14 | 0 |
| e^(−εz), abs(εz) 5 to 40 | 28 | 9.3e-16 | 2.3e-14 | 0 |
| near e^(−εz): a = c + 1e-8 and c + 1e-3 | 56 | 1.6e-15 or less | 5.0e-15 | 0 |
| e^(−εz) times a cubic | 28 | 5.2e-15 | 1.2e-09 | 0 |

The same groups with the direct form only:

| C++ header, direct form | median error | largest | above 1e-8 |
|---|---:|---:|---:|
| e^(−εz) | 3.7e-10 | 3.6e-02 | 10 |
| near e^(−εz), a = c + 1e-8 | 1.8e-10 | 4.8e-08 | 6 |
| e^(−εz) times a cubic | 2.3e-14 | 1.3e-08 | 1 |

In all these groups no case had a true error above the estimate, with either form. For one value with the automatic choice the median time was 26 µs and the longest 491 µs, one run on an Intel i5-8250U with clang (through zig 0.17.1) at `-O2` on Windows. The tables are `heun_confluent_errors.csv` (Python), `heun_confluent_cpp_auto.csv` and `heun_confluent_cpp_plain.csv`.

## Limits

1. **Measured cases only.** abs(z) up to 40. The errors and the estimate are not bounds.
2. **Not the solution at infinity.** The function computed is the one regular at z = 0. The asymptotic series at infinity and the connection between the two are not implemented, so quasi-normal modes cannot yet be obtained from this page.
3. **The substitution helps only one kind of loss.** It exchanges the two behaviours e^(−εz) and a power of z. Losses from large parameters are not cured by it.
4. **Reference.** For general parameters the reference is a separate stepping in 400 bits with the same mathematics; the independent checks are the ₁F₁ and ₂F₁ cases.
5. **One branch.** For real z of 1 or more, pass z with a small imaginary part.
6. GCC and embedded processors were not tried. No claim of a new method is made.
