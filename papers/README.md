# Papers

One folder per paper. A folder holds what is needed to build the paper from the notes of `docs/`: the
outline, the list of open points and the sources of the text. The notes themselves stay in `docs/`, where
they are published, and the code and the numbers stay in `scripts/`.

| Folder | Paper | Note | Code and numbers |
|---|---|---|---|
| `float32_variance/` | Variance in float32 with a first-element shift, a local centring and a compensated tree sum | `docs/dense_armor_float32_variance.md` | `scripts/dense_armor_float32_variance/` |
| `padua_points/` | The Padua points in two variables, a fast implementation, and stacks of Padua curves in three variables | `docs/padua_points.md`, `docs/padua_points_3d.md` | `scripts/padua_points/` |
| `hurwitz_lerch/` | The Hurwitz zeta function and the Lerch transcendent for complex arguments in double-double arithmetic, in C++17, with an estimate of their own error | `docs/hurwitz_zeta.md`, `docs/lerch_transcendent.md` | `scripts/hurwitz_zeta/`, `scripts/lerch_transcendent/` |
