# Papers

This section collects the work that has been, or is being, turned into a paper. Each entry says what its
status is and where the text, the code and the numbers are. The experiment pages of the rest of the site
are lab notes; a paper is written from one of them only when its numbers can be reproduced and each claim
has a source.

| # | Title | Status | Text | Code and numbers |
|---|---|---|---|---|
| 1 | Variance in float32 with a first-element shift, a local centring and a compensated tree sum | paper written (the tests of the library page, CPU and GPU); not submitted | [the paper](float32_variance.md), [the note](../dense_armor_float32_variance.md) | `benchmarks/stable_variance_float32.py` and the two JSON files of the library |
| 2 | Making the offline split of a regression tree online without changing its result | text written, Dense-Armor `v1.1.31`, October 2026; submission status not recorded on this page | [the paper](../ebst_lagrange_reference.md) | `dense_armor/utility/tree/fimt.py` and the tests `test_sdr_paper_example_matches_the_temporal_offset` and `test_ebst_offset_makes_the_paper_difference_explicit` |
