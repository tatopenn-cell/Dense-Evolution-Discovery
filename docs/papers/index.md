# Papers

This section collects the work that has been, or is being, turned into a paper. Each entry says what its
status is and where the text, the code and the numbers are. The experiment pages of the rest of the site
are lab notes; a paper is written from one of them only when its numbers can be reproduced and each claim
has a source.

| # | Title | Status | Text | Code and numbers |
|---|---|---|---|---|
| 1 | Variance in float32 with a first-element shift, a local centring and a compensated tree sum | paper written (the tests of the library page, CPU and GPU); not submitted | [the paper](float32_variance.md), [the note](../dense_armor_float32_variance.md) | `benchmarks/stable_variance_float32.py` and the two JSON files of the library |
| 2 | Making the offline split of a regression tree online without changing its result | text written, Dense-Armor `v1.1.31`, October 2026; submission status not recorded on this page | [the paper](../ebst_lagrange_reference.md) | `dense_armor/utility/tree/fimt.py` and the tests `test_sdr_paper_example_matches_the_temporal_offset` and `test_ebst_offset_makes_the_paper_difference_explicit` |
| 3 | The Padua points in two variables, a fast implementation, and stacks of Padua curves in three variables | paper written (Part I the two-variable points with the O(n² log n) construction and the Lebesgue constant, Part II the three-variable constructions, the cubature weights and the layer-by-layer reconstruction up to n = 30, Part III a short comparison in four variables, web version only); not submitted | [the paper](padua_points.md) ([PDF](assets/padua/padua_points.pdf)), [the note](../padua_points.md), [the three-variable note](../padua_points_3d.md), [the four-variable note](../padua_points_4d.md) | `scripts/padua_points/` and `papers/padua_points/reproduce_standalone.py` |
| 4 | The Hurwitz zeta function and the Lerch transcendent for complex arguments in generic C++17, with an estimate of their own error | paper written (the Boost.Math implementation, measured against Arb on all supported types; the estimates are empirical; one defect found in `float` `hurwitz_zeta`, reported in Section 5.1); not submitted | [the paper](hurwitz_lerch.md) | `scripts/hurwitz_zeta_boost/`, `scripts/lerch_transcendent/complex_a/` |
| 4b | Logbook of the first implementation of paper 4, in double-double arithmetic | kept whole | [the logbook](hurwitz_lerch_logbook.md) | `scripts/hurwitz_zeta/`, `scripts/lerch_transcendent/` |
| 5 | Sound | paper written (spectra of the web engine reproducible; timing and aliasing of a C++17 oscillator whose source is not public); not submitted | [the paper](lerch_sound.md) ([PDF](../assets/lerch_sound/lerch_sound.pdf)) | `scripts/lerch_sound/measure.py` |
| 6 | Unisolvence on spherical Lissajous nodes with a pole-compatible double Fourier basis | paper written; not submitted | [the paper](spherical_lissajous.md) ([PDF](../assets/spherical_lissajous/spherical_lissajous.pdf)), [the note](../spherical_lissajous.md) | `scripts/spherical_lissajous/` |
