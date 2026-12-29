from flint import acb, ctx

NAME = "hyp1f1_b_m20"
HEADER = "case_hyp1f1.hpp"
DEFINES = ["-DB_VALUE=-20.5"]
TITLE = "boost::math::hypergeometric_1F1(a, -20.5, z) in double"
XLABEL, YLABEL = "a", "z"
XRANGE, YRANGE = (-50.0, 50.0), (-50.0, 50.0)
SIDE = 224
BRANCHES = ["refused", "answered"]


def reference(a, z):
    for bits in (200, 800, 3200):
        ctx.prec = bits
        v = acb(z).hypgeom_1f1(acb(a), acb(-20.5))
        if v.is_finite() and v.rel_accuracy_bits() > 60:
            return v
    return None
