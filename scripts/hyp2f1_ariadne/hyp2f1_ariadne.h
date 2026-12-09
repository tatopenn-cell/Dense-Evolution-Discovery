#ifndef HYP2F1_ARIADNE_H
#define HYP2F1_ARIADNE_H

typedef struct {
    double re;
    double im;
} ariadne_complex;

/*
 * Gauss hypergeometric function 2F1(a, b; c; z) for complex z with
 * Re(z) < 0 and |z| < 1.1, evaluated through the Pfaff transformation
 * (1 - z)^(-p) 2F1(p, c - q; c; z / (z - 1)), DLMF 15.8.1, with (p, q) = (a, b)
 * or (b, a).
 *
 * Returns NaN in both parts when z is outside that region or when no order
 * can be summed (for example c a non-positive integer).
 */
ariadne_complex hyp2f1_ariadne(double a, double b, double c, double zr, double zi);

#endif
