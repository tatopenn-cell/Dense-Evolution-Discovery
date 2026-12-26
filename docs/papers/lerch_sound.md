# Sound

Salvatore Pennacchio, December 2026. Analytic synthesis with the Lerch transcendent. [The full paper as a PDF](../assets/lerch_sound/lerch_sound.pdf).

## Idea

$\Phi(z,s,a)=\sum_{k\ge0} z^k (a+k)^{-s}$. On the circle $z=re^{i\theta}$, without the constant term, it is a periodic signal whose harmonic $k$ is
$r^k (a+k)^{-s} e^{ik\theta}$. The complex numbers $s$ and $a$ are the controls of the timbre. The signal has only positive frequencies, so its
imaginary part is the Hilbert transform of its real part: the two channels have the same amplitude spectrum, 90 degrees apart. A band limit is the
order at which the series is cut.

## Relation to Moorer (1976)

Moorer's discrete summation formulae give closed forms for finite and infinite sums of sinusoids with geometric amplitudes, with an exact limit on
the number of partials (J. A. Moorer, *The synthesis of complex audio spectra by means of discrete summation formulae*, CCRMA STAN-M-5;
J. Audio Eng. Soc. 24, 1976). That is the case $s=0$ here. The closed form needs no table and its parameters can move at every sample. The Lerch series
adds a power law, a phase dispersion and an index shift; its signal is read from tables built from the terms.

## Spectra measured in the web engine

On 200 random parameter sets (seed 2026) the harmonics of the tables of the running engine differ from $r^k(a+k)^{-s}$ by at most
$4.8\times10^{-9}$ of the largest, and the largest component at negative frequencies of $L+iR$ is $2.2\times10^{-8}$
(`scripts/lerch_sound/measure.py`).

![One period of the two channels and the first harmonics](../assets/lerch_sound/tables.png)

## A band-limited oscillator in C++17

A separate oscillator, one header with the standard library only. Its source is not public, so the numbers of this section cannot be reproduced from
public material. WebAssembly (Emscripten `-O2`, Node), Intel Core i5-8250U, 48 kHz; notes 24, 48, 72, 96 and 108; frequencies moved to a whole
number of periods in 65536 samples.

| $r$, $s$, $a$ | Note | Harmonics | Spurious, dB | Harmonic error |
| --- | --- | --- | --- | --- |
| 0.999, 1, 1 | 24 | 512 | -97 | 1.1e-5 |
| 0.999, 1, 1 | 72 | 32 | -145 | 2.5e-8 |
| 0.99, 1+4i, 1.3+0.5i | 24 | 512 | -134 | 9.2e-8 |
| 0.99, 1+4i, 1.3+0.5i | 108 | 5 | -174 | 3.9e-8 |
| 1.0, 0.5-7i, 0.7 | 24 | 512 | -69 (the worst case found) | 2.6e-4 |
| 1.0, 0.5-7i, 0.7 | 72 | 32 | -133 | 1.9e-8 |

"Spurious" is the largest component outside the wanted harmonics, aliasing and interpolation together, and "harmonic error" the largest difference
from $r^k(a+k)^{-s}$, both relative to the largest harmonic.

| Quantity | Value |
| --- | --- |
| $s=0$ against the closed form $z(1-z^K)/(1-z)$, $K=22$ | 2.2e-7 of the peak |
| one stereo voice | 20 ns a sample (0.1 % of a core) |
| direct evaluation of the closed form, same signal, not optimised | 126 ns a sample |
| rebuild of the 19 band-limited tables | 2.3 ms |
| memory of one set of tables | 696 KB |
| heap allocations | none |

## Limits

No listening test. Any periodic wave can be stored in a wave table: what the function gives is a few parameters that move a whole spectrum.
Parameter sweeps and pitch glides were not measured. No native build was timed. The search for earlier uses of the Lerch transcendent as a sound
source was short and supports "not found", not "new".
