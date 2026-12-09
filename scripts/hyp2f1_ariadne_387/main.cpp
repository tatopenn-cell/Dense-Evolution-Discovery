/*
 * main.cpp - checks hyp2f1_inv_z_ariadne against mpmath at 60 digits.
 *   ./test_387            runs the 6 reference cases
 *   ./test_387 points.csv also measures the random points of points_387.csv
 */
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include "hyp2f1_ariadne_387.hpp"

using ariadne387::cplx;

struct test_case {
    const char *name;
    double a, b, c, zr, zi;
    double ref_re, ref_im;
};

static const test_case cases[] = {
    {"issue 387, case 1 (a - b = 2, limiting case)", 8.5, 6.5, -4.25, -1, 0.5, -14.91415496280138639752, 2.508617290210916513464},
    {"issue 387, case 2", 4.2999999999999998, 4.4000000000000004, -4.2000000000000002, -0.90000000000000002, 0.80000000000000004, -13.46883285247071258918, -27.98352573579948690089},
    {"issue 387, case 3 (c = a + b)", -37.25, -29.125, -66.375, 1.2, -0.050000000000000003, 5.898405622729852264133e-17, 1.181924914703653274101e-16},
    {"limiting case, a - b = 1", 3.5, 2.5, -1.75, -1.5, 1, 1.234030905982861369176, -0.9276710796004564555873},
    {"limiting case, a - b = 3", 5.25, 2.25, 1.5, 2, -0.69999999999999996, -1.211523086173820019462, -0.3784258215375129763462},
    {"generic parameters, |z| = 3", 1.3, -2.7000000000000002, 0.59999999999999998, -2, 2.2000000000000002, -28.76523994965237979883, -108.0801618398122007969}
};

static double rel_err(cplx v, double rr, double ri) {
    return std::hypot(v.real() - rr, v.imag() - ri) / std::hypot(rr, ri);
}

static int run_points(const char *path) {
    std::FILE *f = std::fopen(path, "r");
    char line[512];
    long n[2] = {0, 0}, bad_cur[2] = {0, 0}, bad_ari[2] = {0, 0}, dd_used[2] = {0, 0}, terms[2] = {0, 0};
    const char *names[2] = {"A", "C"};
    int i;
    if (!f) {
        std::printf("cannot open %s\n", path);
        return 1;
    }
    if (!std::fgets(line, sizeof line, f)) {
        std::fclose(f);
        return 1;
    }
    while (std::fgets(line, sizeof line, f)) {
        char s;
        double a, b, c, zr, zi, rr, ri;
        int idx;
        ariadne387::result r;
        if (std::sscanf(line, "%c,%lf,%lf,%lf,%lf,%lf,%lf,%lf", &s, &a, &b, &c, &zr, &zi, &rr, &ri) != 8) {
            continue;
        }
        idx = (s == 'A') ? 0 : 1;
        n[idx]++;
        if (!(rel_err(ariadne387::inv_z_usual_stop(a, b, c, cplx(zr, zi)), rr, ri) <= 1e-10)) {
            bad_cur[idx]++;
        }
        r = ariadne387::hyp2f1_inv_z_ariadne(a, b, c, cplx(zr, zi));
        if (!(rel_err(r.value, rr, ri) <= 1e-10)) {
            bad_ari[idx]++;
        }
        terms[idx] += r.terms;
        dd_used[idx] += r.used_dd ? 1 : 0;
    }
    std::fclose(f);
    for (i = 0; i < 2; i++) {
        std::printf("Set %s (%ld points): wrong (>1e-10) usual stop %ld, ariadne %ld | mean terms %.1f | double-double %ld\n",
                    names[i], n[i], bad_cur[i], bad_ari[i], n[i] ? static_cast<double>(terms[i]) / n[i] : 0.0, dd_used[i]);
    }
    return 0;
}

int main(int argc, char **argv) {
    const int n = static_cast<int>(sizeof(cases) / sizeof(cases[0]));
    int failures = 0, i;

    for (i = 0; i < n; i++) {
        const test_case *t = &cases[i];
        ariadne387::result r = ariadne387::hyp2f1_inv_z_ariadne(t->a, t->b, t->c, cplx(t->zr, t->zi));
        double err = rel_err(r.value, t->ref_re, t->ref_im);
        bool pass = err <= 1e-10;
        std::printf("%-46s %s  rel.err = %.2e  kappa = %.1e  terms = %d  dd = %d\n", t->name, pass ? "PASS" : "FAIL", err,
                    r.kappa, r.terms, r.used_dd ? 1 : 0);
        std::printf("   result    = %.16g %+.16gi\n   reference = %.16g %+.16gi\n", r.value.real(), r.value.imag(), t->ref_re, t->ref_im);
        if (!pass) {
            failures++;
        }
    }
    {
        ariadne387::result r = ariadne387::hyp2f1_inv_z_ariadne(1.0, 1.0, 2.0, cplx(0.5, 0.3));
        bool ok = std::isnan(r.value.real()) && std::isnan(r.value.imag());
        std::printf("outside the domain (|z| < 1.1) returns NaN: %s\n", ok ? "PASS" : "FAIL");
        if (!ok) {
            failures++;
        }
    }
    std::printf("%d failure(s)\n", failures);
    if (argc > 1) {
        run_points(argv[1]);
    }
    return failures != 0;
}
