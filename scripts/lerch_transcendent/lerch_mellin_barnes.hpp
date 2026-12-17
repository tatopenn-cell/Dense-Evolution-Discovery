//  Copyright Salvatore Pennacchio 2026.
//  Use, modification and distribution are subject to the
//  Boost Software License, Version 1.0. (See accompanying file
//  LICENSE_1_0.txt or copy at http://www.boost.org/LICENSE_1_0.txt)

// Phi(z, s, a) = sum_{k>=0} z^k (a+k)^(-s), for complex z with z not a real number >= 1 (the branch cut), complex
// a with Re(a) > 0, complex s, in plain double. Written and tuned for the corona abs(z) in [0.72, 0.99] (where
// the direct series needs too many terms and Hasse's series has not yet taken over); also checked on abs(z) in
// [1.01, 3.0] (outside the unit circle, up to the branch cut) and right around abs(z) = 1 itself, with the same
// formula and the same code, no change needed beyond the exponent cutoff below and (for complex a, 17 December
// 2026) using Re(a) for the contour abscissa c and abs(a) in the tail-cutoff formula, in place of a itself.
//
// A Mellin-Barnes contour integral representation (kernel 1/sin(pi u)), inspired by the residue device Hardy uses
// in his proof of Ramanujan's master theorem (Hardy 1978, ch. XI) - not the theorem itself, and not previously
// written for the Lerch transcendent as far as this file's author knows; adapted and recalibrated here:
//
//    Phi(z, s, a) = -(1/(2 pi i)) int_{c - i inf}^{c + i inf} (-z)^u (a + u)^(-s) / sin(pi u) du,  -min(1, a) < c < 0,
//
// 1/sin(pi u) has a simple pole at every integer u = k with residue (-1)^k/pi; closing the contour to the right
// (valid for abs(arg(-z)) < pi, i.e. z not on the positive real axis, and abs(z) < 1 so the series the poles sum to
// converges) picks up exactly the terms (-1)^k (-z)^k (a+k)^(-s) / pi = z^k (a+k)^(-s) / pi, k = 0, 1, 2, ...; the
// prefactor is fixed by matching the sum, not re-derived from the classical pi/sin(pi s) form (checked against
// mpmath.lerchphi, not re-derived symbolically here). The integral itself is not limited to abs(z) < 1: closing
// the contour to sum residues needs it, but the contour integral converges for any z off the branch cut, which is
// how it still gives the right answer for abs(z) >= 1 (checked against mpmath, not re-derived symbolically).
//
// The integrand decays like exp(-pi abs(Im u)) along the contour but its exact rate also depends on abs(s) and
// arg(-z) (how fast (a+u)^(-s) and (-z)^u move away from 1), so a fixed node count and a fixed cutoff both
// found by a review (17 December 2026) to be too coarse in places - a fixed step of 10 units between panels can
// resonate with the integrand's own oscillation at specific panel counts (confirmed: 16 and 32 panels can be exact
// to machine precision at a point where 21 panels is wrong by 8e-8, with kappa unchanged - not a cancellation
// error, an aliasing one), and the cutoff found for Im(s) = 0 is too short once Im(s) grows (the tail of (a+u)^(-s)
// is scaled by exp(Im(s) arg(a+u)), which the original 45/margin bound did not account for). Both are fixed below;
// a nested-grid check (the same integral at twice the panel count) catches what is left and refuses rather than
// returning a confident wrong answer.
//
// A second review (17 December 2026, extending the domain to abs(z) >= 1) found the per-sample exponent cutoff
// of -55 (meant only to dodge overflow when exp(e) would be astronomically large) silently drops terms of order
// exp(-55) ~ 1.9e-24 as if they were exactly zero; that is negligible against a Phi of order 1 but not against a
// Phi that is itself only ~1e-14 (as happens for some abs(z) >= 1, large-a points), where the dropped terms are a
// relative error of ~1e-24 / 1e-14 = 1e-10 - exactly the size of the one wrong point this review started from.
// Lowering the cutoff to -300 (still far above the double underflow floor near -745) removed it: the same point
// went from 9.9e-11 relative error to 5.1e-15. Confirmed this is the whole story by replicating the identical
// discretized sum in 30-digit arithmetic: it reproduces the double answer to 1e-10 relative with the old cutoff
// and matches mpmath.lerchphi to 1e-15 with the new one, at every panel count and step tried (so it is not a
// quadrature or resonance issue, and the nested-grid check above cannot catch it either, since both grids share
// the same cutoff and agree with each other while both being equally wrong).

#ifndef LERCH_MELLIN_BARNES_HPP
#define LERCH_MELLIN_BARNES_HPP

#include <cmath>
#include <complex>
#include <limits>

namespace lerch_detail {

using cd = std::complex<double>;
constexpr double mb_pi = 3.14159265358979323846264338327950288;

inline cd mb_integrand(const cd& u, const cd& s, const cd& a, const cd& ln_neg_z, double c)
{
   const double pi_y = mb_pi * u.imag();
   if (pi_y > 35.0)
   {
      const cd e = u * ln_neg_z - s * std::log(a + u) + cd(0.0, mb_pi * c) - pi_y;
      if (e.real() < -300.0 || e.real() > 650.0) return cd(0.0, 0.0);
      return cd(0.0, -2.0) * std::exp(e);
   }
   if (pi_y < -35.0)
   {
      const cd e = u * ln_neg_z - s * std::log(a + u) - cd(0.0, mb_pi * c) + pi_y;
      if (e.real() < -300.0 || e.real() > 650.0) return cd(0.0, 0.0);
      return cd(0.0, 2.0) * std::exp(e);
   }
   const cd e = u * ln_neg_z - s * std::log(a + u);
   if (e.real() < -300.0 || e.real() > 650.0) return cd(0.0, 0.0);
   return std::exp(e) / std::sin(mb_pi * u);
}

// 64-point Gauss-Legendre nodes and weights on [-1, 1].
static const double gl64_x[64] = {
   -0.99930504173577217, -0.99634011677195522, -0.99101337147674429, -0.98333625388462598,
   -0.97332682778991098, -0.96100879965205377, -0.94641137485840277, -0.92956917213193957,
   -0.91052213707850282, -0.88931544599511414, -0.86599939815409277, -0.84062929625258032,
   -0.81326531512279754, -0.78397235894334139, -0.75281990726053194, -0.71988185017161088,
   -0.68523631305423327, -0.64896547125465731, -0.61115535517239328, -0.571895646202634,
   -0.53127946401989457, -0.48940314570705296, -0.44636601725346409, -0.40227015796399163,
   -0.35722015833766813, -0.31132287199021097, -0.26468716220876742, -0.21742364374000708,
   -0.16964442042399283, -0.12146281929612054, -0.072993121787799042, -0.024350292663424429,
   0.024350292663424429, 0.072993121787799042, 0.12146281929612054, 0.16964442042399283,
   0.21742364374000708, 0.26468716220876742, 0.31132287199021097, 0.35722015833766813,
   0.40227015796399163, 0.44636601725346409, 0.48940314570705296, 0.53127946401989457,
   0.571895646202634, 0.61115535517239328, 0.64896547125465731, 0.68523631305423327,
   0.71988185017161088, 0.75281990726053194, 0.78397235894334139, 0.81326531512279754,
   0.84062929625258032, 0.86599939815409277, 0.88931544599511414, 0.91052213707850282,
   0.92956917213193957, 0.94641137485840277, 0.96100879965205377, 0.97332682778991098,
   0.98333625388462598, 0.99101337147674429, 0.99634011677195522, 0.99930504173577217,
};
static const double gl64_w[64] = {
   0.0017832807216941399, 0.0041470332605644993, 0.0065044579689785024, 0.008846759826363397,
   0.011168139460131028, 0.01346304789671786, 0.01572603047602503, 0.017951715775697284,
   0.020134823153530088, 0.022270173808382969, 0.0243527025687112, 0.026377469715054912,
   0.028339672614259535, 0.030234657072402554, 0.032057928354851495, 0.033805161837141794,
   0.035472213256882303, 0.037055128540240088, 0.03855015317861564, 0.039953741132720544,
   0.041262563242623576, 0.042473515123653612, 0.043583724529323548, 0.044590558163756566,
   0.045491627927418184, 0.046284796581314472, 0.046968182816210076, 0.047540165714830419,
   0.047999388596458421, 0.048344762234802996, 0.048575467441503511, 0.048690957009139814,
   0.048690957009139814, 0.048575467441503511, 0.048344762234802996, 0.047999388596458421,
   0.047540165714830419, 0.046968182816210076, 0.046284796581314472, 0.045491627927418184,
   0.044590558163756566, 0.043583724529323548, 0.042473515123653612, 0.041262563242623576,
   0.039953741132720544, 0.03855015317861564, 0.037055128540240088, 0.035472213256882303,
   0.033805161837141794, 0.032057928354851495, 0.030234657072402554, 0.028339672614259535,
   0.026377469715054912, 0.0243527025687112, 0.022270173808382969, 0.020134823153530088,
   0.017951715775697284, 0.01572603047602503, 0.01346304789671786, 0.011168139460131028,
   0.008846759826363397, 0.0065044579689785024, 0.0041470332605644993, 0.0017832807216941399,
};
inline void gauss_legendre_64(const double*& x, const double*& w, int& n) { x = gl64_x; w = gl64_w; n = 64; }

struct mb_result
{
   cd value;
   double kappa;
   double trunc_est; // the boundary term: how much the integrand's tail, cut off at +-y_lim, could still add
   bool ok;
};

// log(cosh(x)) without overflow: |x| + log1p(exp(-2|x|)) - log(2).
inline double mb_logcosh(double x)
{
   const double ax = std::fabs(x);
   return ax + std::log1p(std::exp(-2.0 * ax)) - 0.6931471805599453;
}

// The integrand on the shifted contour c = N - 1/2 (the "lever at 2/3", below): there sin(pi (N - 1/2 + i y)) =
// (-1)^(N-1) cosh(pi y) exactly, so 1/sin is (-1)^(N-1) exp(-log cosh(pi y)), formed in log space.
inline cd mb_integrand_shifted(const cd& u, const cd& s, const cd& a, const cd& ln_neg_z, double sign)
{
   const cd e = u * ln_neg_z - s * std::log(a + u) - mb_logcosh(mb_pi * u.imag());
   if (e.real() < -300.0 || e.real() > 650.0) return cd(0.0, 0.0);
   return sign * std::exp(e);
}

inline mb_result lerch_mellin_barnes(cd z, cd s, cd a)
{
   if (!(a.real() > 0.0))
   {
      return {cd(0, 0), 0.0, 0.0, false};
   }
   // (No guard on abs(z) > 1.05 with a.imag() != 0: one was added on 17 December 2026 for a "confidently wrong
   // answer" measured against mpmath.lerchphi, which is itself wrong there - see refresh_complex_a_refs_with_arb.py -
   // and removed the same day after this function was checked against Arb in Python and in C++.)
   // OPEN PROBLEM (17 December 2026): abs(s) > 15 was never part of this function's own calibration (its tuning
   // and all its dedicated test points stayed within Re(s) in [-12, 15], Im(s) in [-12, 12]). The blind
   // benchmark's large_s domain (Re(s) up to 40, Im(s) up to 20) found 9 points above abs(s) = 16.5, all
   // confidently wrong (kappa as low as 3.4 - no cancellation flagged - yet 1.0e-10 to 2.5e-10 true error,
   // undetected by both kappa and the nested-grid check). Refuse past the calibrated range rather than guess;
   // extending the calibration there is a separate piece of work, not done here.
   //
   // The lever at 2/3 (17 December 2026, found on Colab, reproduced here in Python against Arb before this code was
   // written: 0 wrong on about 280 answered points with abs(s) in [15, 60], real and complex a, worst error 3.2e-12): where
   // Re(s) > 0 and abs(z) <= 1.05, move the vertical contour to c = N - 1/2, N = min(60, round(2 abs(s) / 3)), and add
   // the N residues passed on the way - the first N terms z^k (a+k)^(-s), k < N - to the integral on the new line.
   // Used only for 15 < abs(s) <= 40 (where this function used to refuse); abs(s) <= 15 keeps the contour and the
   // code it was calibrated on, unchanged. The limit 40 is the one asked for; the sample above was clean to 60.
   const bool lever = s.real() > 0.0 && std::abs(z) <= 1.05 && std::abs(s) > 15.0 && std::abs(s) <= 40.0;
   if (std::abs(s) > 15.0 && !lever)
   {
      return {cd(0, 0), 0.0, 0.0, false};
   }
   const cd neg_z = -z;
   if (neg_z == cd(0.0, 0.0))
   {
      return {std::exp(-s * std::log(a)), 1.0, 0.0, true};
   }
   const cd ln_neg_z = std::log(neg_z);
   const double margin = mb_pi - std::fabs(ln_neg_z.imag());
   if (margin < 0.05)
   {
      return {cd(0, 0), 0.0, 0.0, false};
   }
   // the contour c must stay in (-Re(a), 0): this also keeps it off the branch cut of (a+u)^(-s), which (-z)^u
   // picks the standard branch of along the negative real axis of a+u - on the vertical contour u = c + iy, a+u
   // is real only at y = -Im(a), where Re(a+u) = Re(a)+c, which is positive exactly because c > -Re(a); so the
   // cut (on the negative reals) is never crossed, for any Im(a) (checked against mpmath, not re-derived here).
   const int lever_n = lever ? (std::min)(60, static_cast<int>(std::lround((2.0 / 3.0) * std::abs(s)))) : 0;
   const double c = lever ? lever_n - 0.5 : -0.5 * (std::min)(1.0, a.real());
   const double lever_sign = (lever_n % 2 == 1) ? 1.0 : -1.0; // (-1)^(N-1)
   cd head(0.0, 0.0);
   double head_abs = 0.0;
   for (int k = 0; k < lever_n; ++k)
   {
      const cd term = std::pow(z, k) * std::exp(-s * std::log(a + static_cast<double>(k)));
      head += term;
      head_abs += std::abs(term);
   }

   // y_lim: 45/margin alone (the tail of exp(-pi abs(Im u))) is not enough once Im(s) is large, because
   // (a+u)^(-s) also contributes exp(Im(s) arg(a+u)), roughly exp(Im(s) * pi/2) at worst along the ray; the extra
   // pi/2 abs(Im(s)) term compensates (found and checked on one line of points, 17 December 2026). abs(a) (not
   // Re(a)) bounds the magnitude of a+u for complex a too.
   const double poly_pow = (std::max)(0.0, -s.real());
   const double abs_a = std::abs(a);
   double y_lim = (55.0 + 0.5 * mb_pi * std::fabs(s.imag())) / margin;
   for (int i = 0; i < (lever ? 0 : 3); ++i)
   {
      y_lim = (55.0 + 0.5 * mb_pi * std::fabs(s.imag()) + poly_pow * std::log((std::max)(2.0, y_lim + abs_a))) / margin;
   }
   y_lim = (std::min)(600.0, (std::max)(25.0, y_lim));

   // the panel step: 4 units (not the coarser 10 that let the quadrature resonate with the integrand at some
   // panel counts and lose 7 to 8 digits with no warning - kappa unchanged, only the panel count different).
   // (with the lever the step grows as (abs(s)/10)^(2/3): the integrand is much gentler on the line c = N - 1/2; in the
   // Python test the step 4, 4 (abs(s)/10)^(2/3) and 4 / (abs(s)/10)^(2/3) gave the same errors, so the cheapest is kept)
   const double step = lever ? 4.0 * std::pow(std::abs(s) / 10.0, 2.0 / 3.0) : 4.0;
   const int n_panels = (std::max)(16, (std::min)(256, static_cast<int>(std::ceil((2.0 * y_lim) / step))));

   const double* gx; const double* gw; int gn;
   gauss_legendre_64(gx, gw, gn);

   const auto integrate = [&](int panels) {
      cd total(0.0, 0.0);
      double abs_sum = 0.0;
      const double du = (2.0 * y_lim) / panels;
      for (int p = 0; p < panels; ++p)
      {
         const double mid = -y_lim + (p + 0.5) * du;
         const double half = 0.5 * du;
         for (int k = 0; k < gn; ++k)
         {
            const cd u(c, mid + half * gx[k]);
            const cd f = lever ? mb_integrand_shifted(u, s, a, ln_neg_z, lever_sign) : mb_integrand(u, s, a, ln_neg_z, c);
            const cd val = -0.5 * f * (gw[k] * half);
            if (std::isfinite(val.real()) && std::isfinite(val.imag()))
            {
               total += val;
               abs_sum += std::abs(val);
            }
         }
      }
      return std::pair<cd, double>(total, abs_sum);
   };

   const auto [integral, integral_abs] = integrate(n_panels);
   const cd total = head + integral;
   const double abs_sum = head_abs + integral_abs;
   if (!std::isfinite(total.real()) || !std::isfinite(total.imag()) || total == cd(0.0, 0.0))
   {
      return {cd(0, 0), 0.0, 0.0, false};
   }
   const double kappa = abs_sum / std::abs(total);

   const cd f_hi = lever ? mb_integrand_shifted(cd(c, y_lim), s, a, ln_neg_z, lever_sign) : mb_integrand(cd(c, y_lim), s, a, ln_neg_z, c);
   const cd f_lo = lever ? mb_integrand_shifted(cd(c, -y_lim), s, a, ln_neg_z, lever_sign) : mb_integrand(cd(c, -y_lim), s, a, ln_neg_z, c);
   const double trunc_est = (std::abs(f_hi) + std::abs(f_lo)) * (2.0 * y_lim / n_panels) / std::abs(total);

   // the nested-grid check: n_panels -> 2x -> 4x -> 8x, stopping at the first pair that agrees to 1e-10 (most
   // points need just the first doubling, which is also what catches the resonant case above, 8e-8 disagreement
   // there; a few that are merely under-resolved, not wrong, pass on the second or third - found 17 December
   // 2026 while using this on the general Lerch inversion formula's own abs(z) = 1 evaluations, where the
   // default single doubling was refusing points only a little short of the tolerance).
   cd prev = total;
   double last_disagree = std::numeric_limits<double>::infinity();
   for (const int mult : {2, 4, 8})
   {
      const auto [cur_integral, abs_sum_cur] = integrate(mult * n_panels);
      const cd cur = head + cur_integral;
      if (!std::isfinite(cur.real()) || !std::isfinite(cur.imag()) || cur == cd(0.0, 0.0))
      {
         return {cd(0, 0), kappa, std::numeric_limits<double>::infinity(), false};
      }
      last_disagree = std::abs(prev - cur) / std::abs(cur);
      if (last_disagree <= 1e-10)
      {
         return {cur, kappa, trunc_est, true};
      }
      prev = cur;
   }
   return {cd(0, 0), kappa, last_disagree, false};
}

} // namespace lerch_detail

#endif
