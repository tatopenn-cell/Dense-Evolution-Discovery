# Lerch transcendent for Boost.Math

The files of the branch [`lerch-phi`](https://github.com/tatopenn-cell/math/tree/lerch-phi) (commit 7c6e416fa), with their paths in Boost.Math.
`lerch_phi.patch` is the whole difference from `develop` at af3753de1, including `test/Jamfile.v2` and `doc/math.qbk`.
`gen_lerch_phi_data.py` writes `test/lerch_phi_data.ipp` from Arb (python-flint, seed 2612).

The workflow `lerch-phi-boost.yml` runs the new test and the compile test with b2, with MSVC and GCC.
