# Visual audit of a special function: who answers, and the error against ball arithmetic

![hypergeometric_1F1 of Boost.Math on a grid of 224 by 224 points: which points are answered, and the relative error against Arb](assets/visual_audit/hyp1f1_b_m20.png)

A way to look for wrong values in a function of two variables: evaluate it on a dense grid, compare every point with a reference that shares no code with it, and draw two maps side by side. The left map says **who answers** (which method, or a refusal), the right map says **how wrong the answer is**. The files are in `scripts/visual_audit/`.

It adds to the ULP plots of Boost.Math (`ulps_heatmap.hpp`) and does not replace them: those measure the error in units of the last place against the reference that is given to them.

## Step 1: what a test with a few points misses

The case is `lerch_phi` of [boostorg/math#1748](https://github.com/boostorg/math/pull/1748). Its tests passed, and ULP plots had been made with the Boost tool on five slices of 60 by 40 pixels, against the same function at quadruple precision.

![ULP plot of lerch_phi on the z plane for s = -3.2 + i and a = 0.7, made with ulps_heatmap.hpp](assets/lerch_transcendent/ulps/lerch_ulps_z_plane_negative_s.svg)

One of the five slices. It does show large errors in ULP, up to 3.0e5. None of the five slices has s = -12 + 4i.

## Step 2: the dense map against an independent reference

![For eight choices of s and a over the z plane, which branch of lerch_phi answers and the relative error against Arb, before the correction](assets/visual_audit/lerch_error_before.png)

The same function at commit `08f1c7f46`, on 51,200 points, against [Arb](https://arblib.org): 12 answers are above the tolerance of 1.0e-10, the largest 3.5e-10. All of them have s = -12 + 4i and a = 2 and come from the contour integral, whose error estimate was too low by a few times eps times its cancellation index. After the correction none of the 51,200 points is above the tolerance; the [page on the Lerch transcendent](lerch_transcendent.md) shows that map.

## Step 3: a map fixes some arguments, so sample them all too

A later commit of the same pull request (`434f03540`) introduced a wrong value: for a large real a the reduction of a stopped early and kept the wrong power of z. The relative error reached 0.31, without a refusal.

The dense map could not see it, because it uses a = 2: on its 51,200 points the two commits give the same results. A sample of 6,000 random points with all the arguments free and a up to 100, against Arb, found it in 4 points in `double`.

| check | arguments | the 12 points of the contour integral | the large a error |
|---|---|---|---|
| ULP plots, five slices | two free, the others fixed, a up to 10 | not in the slices | not in the slices |
| dense map, 51,200 points | z free; four values of s, two of a | found | not reachable, a = 2 |
| random sample, 6,000 points | all free, a up to 100 | not measured | found |

## Step 4: the template

A case is a C++ header with one function, which returns 0 for a refusal or the number of the method that answered:

```cpp
inline int evaluate(double a, double z, double& re, double& im)
{
   using policy = boost::math::policies::policy<boost::math::policies::promote_double<false>>;
   try { re = boost::math::hypergeometric_1F1(a, B_VALUE, z, policy()); im = 0; return 1; }
   catch (const std::exception&) { return 0; }
}
```

The header is `case_hyp1f1.hpp`, with its includes. A Python module with the same name gives the two ranges, the names of the methods and the reference:

```python
def reference(a, z):
    for bits in (200, 800, 3200):
        ctx.prec = bits
        v = acb(z).hypgeom_1f1(acb(a), acb(-20.5))
        if v.is_finite() and v.rel_accuracy_bits() > 60:
            return v
    return None
```

Run it with the compiler in `CXX` and the include folders in `AUDIT_INCLUDE`, separated as in `PATH`. It needs `python-flint`, `numpy` and `matplotlib`.

```bash
python audit.py case_hyp1f1
```

It writes a csv with the counts and the worst point, and the figure with the two maps.

## Step 5: a function already in Boost.Math

`hypergeometric_1F1(a, -20.5, z)` in plain `double`, from the `develop` branch at `45f191374` (29 December 2026), on the square a and z in [-50, 50], 224 by 224 points. This is the figure at the top of the page.

| points | answered | above 1e-12 | above 1e-10 | median error | largest error |
|---:|---:|---:|---:|---:|---:|
| 50,176 | 50,176 | 2 | 0 | 7.1e-17 | 4.3e-12 |

On this slice the function has no wrong region. The map still shows where it works harder: two areas, where a and z have opposite signs and are large, with errors that are higher and follow curved lines. The largest is at a = 36.8, z = -35.5.

## Limits

1. **A grid is not a proof.** It sees what lies on it: two variables at a time, with the others fixed. Strips thinner than the spacing can be missed.
2. **The reference must be independent.** Arb gives an interval that contains the true value; a function that Arb does not have needs another reference, checked on its own.
3. **One case measured.** The 1F1 result holds for b = -20.5 and this square, and for nothing else.
4. **One compiler.** The runs were made with clang (`zig c++`) on Windows, not with GCC or MSVC.

## Details

The table is `scripts/visual_audit/hyp1f1_b_m20.csv`. The map of Step 2 is the one of the Lerch page before commit `c07b525`. The sample of Step 3 is `scripts/lerch_transcendent/complex_a/real_a/sample_6000.txt`.
