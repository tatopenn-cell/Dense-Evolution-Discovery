# Papers

One folder per paper. A folder holds what is needed to build the paper from the notes of `docs/`: the
outline, the list of open points and the sources of the text. The notes themselves stay in `docs/`, where
they are published, and the code and the numbers stay in `scripts/`.

| Folder | Paper | Note | Code and numbers |
|---|---|---|---|
| `float32_variance/` | Variance in float32 with a first-element shift, a local centring and a compensated tree sum | `docs/dense_armor_float32_variance.md` | `scripts/dense_armor_float32_variance/` |
| `padua_points/` | The Padua points in two variables, a fast implementation, and stacks of Padua curves in three variables | `docs/padua_points.md`, `docs/padua_points_3d.md` | `scripts/padua_points/` |
| `hurwitz_lerch/` | The Hurwitz zeta function and the Lerch transcendent for complex arguments in generic C++17, with an estimate of their own error (Boost.Math) | `docs/papers/hurwitz_lerch.md` | `scripts/hurwitz_zeta_boost/`, `scripts/lerch_transcendent/complex_a/` |
| `hurwitz_lerch_logbook/` | Logbook of the first implementation of the same functions, in double-double arithmetic | `docs/papers/hurwitz_lerch_logbook.md` | `scripts/hurwitz_zeta/`, `scripts/lerch_transcendent/` |
| `lerch_sound/` | The Lerch transcendent as a sound source (the Lich Soundsystem engine) | | `scripts/lerch_sound/` |
| `spherical_lissajous/` | Unisolvence on spherical Lissajous nodes with a pole-compatible double Fourier basis | `docs/spherical_lissajous.md` | `scripts/spherical_lissajous/` |
