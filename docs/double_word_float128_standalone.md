# A number made of two quadruple precision values, without Boost

`cpp_double_float128` in Boost.Multiprecision stores a number as two `__float128` values and gets about 67 digits. The library also has a **standalone mode**, selected with `BOOST_MP_STANDALONE`, that does not need the rest of Boost. In that mode this type did not work: this page shows the two causes and the fix.

```cpp
#define BOOST_MP_STANDALONE
#include <boost/multiprecision/cpp_double_fp.hpp>
#include <iostream>
#include <iomanip>

int main() {
  using quad2 = boost::multiprecision::cpp_double_float128;
  const quad2 x = 1;
  std::cout << std::setprecision(40) << sin(x) << "\n";
}
```

The program is built with `g++ -std=gnu++17 example.cpp -lquadmath`. The `gnu` dialect matters: with `-std=c++17` Boost.Config does not define `BOOST_HAS_FLOAT128`, and the type does not exist.

## Step 1: the calls were ambiguous

The type calls `fma`, `ldexp`, `frexp`, `sqrt`, `floor` and `log` on a `__float128`. The full Boost library provides these functions; standalone mode did not, so `g++ -std=gnu++17` found no single best candidate. The fix adds the six functions of `libquadmath` to the namespace that already holds `ldexp`, `frexp` and `floor`.

## Step 2: numbers below one half became zero

Reading a number from text goes through a wider type, which is then converted to `__float128`. The conversion first asks whether the result is subnormal, that is, too small for the normal precision:

```cpp
if (original_arg.exponent() < std::numeric_limits<Float>::min_exponent - 1)
```

In standalone mode `min_exponent` of `__float128` comes out as 0 in place of -16381. Every value below 0.5 then looks subnormal:

| converting 0.333... | bits to keep | result |
|---|---:|---|
| full Boost | 113 | 0.33333333333333331 |
| standalone | 16493 | all bits shifted out, `std::domain_error` |

`sin` needs pi, pi is read from text, and its low part is a very small number: this is where the error appeared. The fix is the same choice that the function already makes a few lines below, -16381 for `__float128`.

## Details & Limits

Measured with g++ 13.3 on `develop` (c472c234):

| build of `standalone_test_arithmetic_cpp_double_fp` | result |
|---|---|
| `develop`, `gnu++17` | does not compile, ambiguous calls |
| `develop`, `gnu++23` | compiles, then `std::domain_error` |
| with the six functions only, `gnu++17` | compiles, then `std::domain_error` |
| with the six functions and the conversion line, `gnu++17` and `gnu++23` | passes |

The test passes with `c++17` on `develop` because it skips `cpp_double_float128` there. The two rows of the conversion table come from a program that converts the value alone, built with `-std=gnu++17`, with and without `BOOST_MP_STANDALONE`. That the zero `min_exponent` is the cause follows from the number of bits, 113 + (-2 + 16382) = 16493; the value itself was not printed.

With the fix, `test_cpp_double_fp_single_limb` and `test_round` for the double-fp types also pass with `gnu++17`.

The patch is [fix.patch](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/blob/main/scripts/double_word_standalone/fix.patch). Not tried: clang and MSVC. The fix is proposed in [boostorg/multiprecision#811](https://github.com/boostorg/multiprecision/pull/811).
