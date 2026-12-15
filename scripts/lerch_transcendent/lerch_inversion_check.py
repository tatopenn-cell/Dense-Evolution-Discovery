"""Check of the functional equation (inversion) of the Lerch transcendent for abs(z) > 1 and any a > 0, against Arb at 800 bits.

Phi(z, s, a) is brought to a in (0, 1] by the recurrence Phi(z, s, a + 1) = (Phi(z, s, a) - a^(-s)) / z, and then written with two Lerch transcendents
on the unit circle, Phi(e^(-2 pi i a), 1 - s, w1) and Phi(e^(2 pi i a), 1 - s, w2), with w1 = log(z) / (2 pi i) (shifted by 1 for Im z < 0) and w2 = 1 - w1,
times Gamma(1 - s) / (2 pi)^(1 - s) z^(-a) and the phases e^(+-i pi (1 - s) / 2).

What this script shows and what it does not. It shows that the formula, the shift and the phases are right: on 40 points with abs(z) in [1.15, 6] and a in [0.15, 4.5]
(seed 7001, random numbers of Python, one point in two with Im z < 0) it answers 39 and the largest relative error is 2.0e-11, at a cancellation index of
6.4e4, which is about kappa * eps (with Gamma computed as exp(lgamma) in double the largest was 8.5e-11: the rounding of that Gamma was most of it). It does not show a branch of lerch_phi: the two Lerch transcendents of the formula are computed here by Arb itself, and our selector (lerch_phi.py,
lerch_phi.hpp) answers none of them (0 of 80 on the same points): they are on abs(z) = 1 and have a complex second argument. For a = 1 the two reduce to the Hurwitz zeta function
and the formula is the branch `inversion` of the polylogarithm; for a != 1 a function that evaluates the Lerch transcendent on the unit circle is needed first.

The seed 7001 was chosen when the script was written; it does not appear in any other script or page of this repository (searched). The formula was not checked against a paper: only against Arb.
Needs python-flint. Run: python lerch_inversion_check.py
"""

import cmath
import math
import random
import flint

flint.ctx.dps = 240  # about 800 bits, the oracle of Arb

def arb_lerch(z, s, a):
  zf = flint.acb(z.real, z.imag)
  sf = flint.acb(s.real, s.imag)
  af = flint.acb(a.real, a.imag)
  res = zf.lerch_phi(sf, af)
  return complex(float(res.real), float(res.imag))

def lerch_functional_inversion(z, s, a, kappa_limit=1e6):
  inv_z = 1.0 / z
  shift_sub = 0j
  shift_abs = 0.0
  inv_z_pow = 1.0 + 0j
  a_red = a
  while a_red > 1.0:
    a_red -= 1.0
    inv_z_pow *= inv_z
    term = inv_z_pow * (a_red ** (-s))
    shift_sub += term
    shift_abs += abs(term)

  ln_z = cmath.log(z)
  z_pow = cmath.exp(-a_red * ln_z)
  one_minus_s = 1.0 - s

  if abs(one_minus_s.imag) < 1e-12 and one_minus_s.real <= 0.0:
    if abs(one_minus_s.real - round(one_minus_s.real)) < 1e-12:
      return complex("nan"), float("inf")

  gamma_1ms = complex(flint.acb(one_minus_s.real, one_minus_s.imag).gamma())
  pref = (gamma_1ms / ((2.0 * math.pi) ** one_minus_s)) * z_pow

  e_plus = cmath.exp(1j * math.pi * one_minus_s * 0.5)
  e_minus = cmath.exp(-1j * math.pi * one_minus_s * 0.5)

  z_m = cmath.exp(-2j * math.pi * a_red)
  z_p = cmath.exp(2j * math.pi * a_red)

  if z.imag >= 0:
    w1 = ln_z / (2j * math.pi)
    w2 = 1.0 - w1
    l1 = arb_lerch(z_m, one_minus_s, w1)
    l2 = arb_lerch(z_p, one_minus_s, w2)
    t1 = pref * e_plus * l1
    t2 = pref * e_minus * z_p * l2
  else:
    w1 = 1.0 + ln_z / (2j * math.pi)
    w2 = 1.0 - w1
    l1 = arb_lerch(z_m, one_minus_s, w1)
    l2 = arb_lerch(z_p, one_minus_s, w2)
    t1 = pref * e_plus * z_m * l1
    t2 = pref * e_minus * l2

  phi_red = t1 + t2
  val = inv_z_pow * phi_red - shift_sub

  tot_abs = abs(inv_z_pow) * (abs(t1) + abs(t2)) + shift_abs
  kappa = tot_abs / abs(val) if abs(val) > 0 else float("inf")

  if not math.isfinite(kappa) or kappa > kappa_limit:
    return complex("nan"), kappa

  return val, kappa

SEED = 7001
rng = random.Random(SEED)
answered = 0
max_err = 0.0
worst_case = None

for i in range(40):
  r = rng.uniform(1.15, 6.0)
  theta = rng.uniform(0.15, math.pi - 0.15) * (1 if i % 2 == 0 else -1)
  z = r * cmath.exp(1j * theta)
  s = complex(rng.uniform(-4.0, 6.0), rng.uniform(-5.0, 5.0))
  a = rng.uniform(0.15, 4.5)

  ref = arb_lerch(z, s, a)
  got, kappa = lerch_functional_inversion(z, s, a)

  if not cmath.isnan(got):
    answered += 1
    err = abs(got - ref) / abs(ref)
    if err > max_err:
      max_err = err
      worst_case = (i, z, s, a, err, kappa)

print(f"Points answered (abs(z) > 1, any a), seed {SEED}: {answered} / 40")
print(f"Largest relative error on the answered points: {max_err:.2e}")
if worst_case:
  print(
      f"Worst case: i={worst_case[0]}, err={worst_case[4]:.2e},"
      f" kappa={worst_case[5]:.2e}"
  )
