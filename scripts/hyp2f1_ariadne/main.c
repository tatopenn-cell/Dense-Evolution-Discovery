/*
 * main.c - checks hyp2f1_ariadne against reference values computed with
 * mpmath at 60 digits from the same double inputs.
 */
#include <math.h>
#include <stdio.h>
#include "hyp2f1_ariadne.h"

typedef struct {
    double a, b, c, zr, zi;
    double ref_re, ref_im;
    const char *name;
} test_case;

static const test_case cases[] = {
    {-57.25, 3.2000000000000002e-08, -60.249999967999997, -1.0, 0.0,
     0.9999999786227324546671, 0.0, "issue 689, order (a, b)"},
    {3.2000000000000002e-08, -57.25, -60.249999967999997, -1.0, 0.0,
     0.9999999786227324546671, 0.0, "issue 689, order (b, a)"},
    {-22.995000000000001, -15.952999999999999, -2.3250000000000002,
     -0.90100000000000002, 0.28699999999999998,
     2192318275.09661313117, 1916157086.065609146734, "high cancellation in both orders"},
    {17.856000000000002, 16.602, 0.28199999999999997,
     -0.68799999999999994, 0.503,
     0.01695271749369895419245, -0.0174477824089328872035, "large a, b, small c"},
    {-66.350999999999999, -0.001, -67.903999999999996,
     -0.89200000000000002, 0.626,
     1.000683182224344719318, -0.0003191843044992760647022, "tiny b, large negative c"},
    {0.5, 1.5, -3.25, -0.29999999999999999, 0.20000000000000001,
     1.086905973307730483263, -0.1051994402179428079302, "moderate parameters"}
};

int main(void) {
    const int n = (int)(sizeof(cases) / sizeof(cases[0]));
    int failures = 0;
    int i;

    for (i = 0; i < n; i++) {
        const test_case *t = &cases[i];
        ariadne_complex r = hyp2f1_ariadne(t->a, t->b, t->c, t->zr, t->zi);
        double dre = r.re - t->ref_re;
        double dim = r.im - t->ref_im;
        double err = hypot(dre, dim) / hypot(t->ref_re, t->ref_im);
        int pass = err <= 1e-10;

        printf("%-34s %s  rel.err = %.2e\n", t->name, pass ? "PASS" : "FAIL", err);
        printf("   result    = %.16g %+.16gi\n", r.re, r.im);
        printf("   reference = %.16g %+.16gi\n", t->ref_re, t->ref_im);
        if (!pass) {
            failures++;
        }
    }

    {
        ariadne_complex out = hyp2f1_ariadne(1.0, 1.0, 2.0, 0.5, 0.0);
        printf("outside the domain (Re z >= 0) returns NaN: %s\n",
               (isnan(out.re) && isnan(out.im)) ? "PASS" : "FAIL");
        if (!(isnan(out.re) && isnan(out.im))) {
            failures++;
        }
    }

    printf("%d failure(s)\n", failures);
    return failures != 0;
}
