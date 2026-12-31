# Interpolation on the sphere: what it is for, with three simulations

![The spherical Lissajous curve for m1 = 7, m2 = 6 and its 38 nodes, on the sphere and unrolled in longitude and colatitude](assets/spherical_lissajous/curve.png)

## What it is for

- **3D audio in video games:** it could help to rebuild, from a limited number of measurements, the sound that reaches an ear from any direction, so that in your headphones you can hear whether an enemy is behind you or above. Tried only on a simulated head, a rigid sphere, without bounces; at 16 kHz it needed 3970 points.
- **Satellites and radar:** one sensor moved along the curve could show in which direction an antenna is transmitting, without having to build a thousand sensors. Tried only on simulated antennas: with 962 points the typical error was under 1 degree, though now and then it picked a completely wrong direction, and it did no better than spherical harmonics.
- **Hospital machines (magnetic resonance):** it could help to measure how much the head has turned during the exam. Tried only on simulated data, where it did no better than spherical harmonics.

The method, with the nodes, the code and the proof, is on the page [Interpolation on the sphere with one closed curve](spherical_lissajous.md).

## The motion of the sensor

Run the code from `scripts/spherical_lissajous/`.

The case for these nodes is a sensor that must be carried over a sphere, so that the path matters and the points cannot be chosen one by one.

The curve needs two rotations at constant speed: the colatitude turns at speed m2 and the longitude at speed m1, as an arm that goes round on a turntable. With m1 = m2 - 1, the readings taken at the regular times t = k·pi/(m1·m2), k = 0, ..., 2·m1·m2 - 1, all fall on nodes and cover every node, most of them twice.

```python
import numpy as np
from spherical_lissajous import nodes

m1, m2 = 19, 20
t = np.arange(2 * m1 * m2) * np.pi / (m1 * m2)
point = lambda a, b: map(tuple, np.round(np.stack([np.sin(a) * np.cos(b), np.sin(a) * np.sin(b), np.cos(a)], 1), 9) + 0.0)
print(len(t), len(set(point(m2 * t, m1 * t)) & set(point(*nodes(m1, m2)))))
```

This prints `760 362`: 760 readings, all 362 nodes.

## Where this can serve

These are applications that fit the method. Audio, antennas and magnetic resonance were tried on simulated data only (see the last section), magnetics was not tried, and none was tried on real measurements.

| field | what is measured along the curve | what is rebuilt |
|---|---|---|
| acoustics | pressure and phase of a source of fixed frequency, with a reference microphone | the field on the whole sphere |
| magnetics | one component of the field of a magnet or a coil | that component on the sphere |
| antennas | amplitude and phase of one polarisation | the pattern over all directions |
| magnetic resonance | navigator signals on a sphere of k-space | the signal on the sphere, to follow motion |

## The three simulations

Each picture is one case, drawn as a map of all the directions: longitude across, latitude upwards.

![Three maps of the level at the left ear of a rigid-sphere head at 8 kHz: exact, rebuilt from 962 points, and their difference](assets/spherical_lissajous/uses_audio.png)

**Audio.** The level that reaches the left ear at 8 kHz, for a source in every direction. It is high when the source is on the side of the ear (longitude 90) and has rings on the opposite side, the shadow of the head. Rebuilt from 962 points with 1 % noise, the median difference is 0.05 dB and the largest is 1.6 dB, in the shadow.

![Three maps of the power radiated by 16 dipoles: exact, rebuilt from 362 points, and their difference, with the strongest direction marked](assets/spherical_lissajous/uses_antennas.png)

**Antennas.** The power that 16 dipoles send in every direction. The circle is the strongest direction of the exact pattern, the cross the one found on the rebuilt pattern: here they are 1 degree apart. A second lobe is almost as strong as the first; with two lobes so close in strength, a small error can pick the wrong one.

![Three maps of the signal of a simulated object on a sphere: before a turn of 10 degrees, after it, and their difference](assets/spherical_lissajous/uses_rotation.png)

**Magnetic resonance.** The strength of the signal of a simulated object on a sphere, before and after the object turns by 10 degrees. The pattern moves with the object, and the size of the turn is found by looking for the rotation of the first map that gives the second. With 362 points and 1 % noise it finds 10.02 degrees, with an error of 0.05 degrees. This is one good case: the typical errors are in the files of the simulations.

## What to check before using it

- **One curve needs coprime frequencies.** For m1 = 6 and m2 = 6 one curve visits only 11 of the 32 nodes. The doubling of Step 7 of the method gives frequencies with a common factor: it is for functions that can be computed anywhere, not for a moving sensor.
- **The field must not change during the scan**, or the change must be measured by a fixed reference.
- **Noise is amplified.** The Lebesgue constant of this basis, the worst-case gain, was measured between 10 and 20 for 226 to 3970 nodes. Random noise was tried only in the simulations of the last section.
- **The values are needed at the nodes.** A position error of the sensor becomes an error in the data; it was not studied.
- **If the points are free**, spherical harmonics on well chosen points are much more accurate (Step 5 of the method).

## How to repeat the simulations

The simulations of the three uses are in `scripts/spherical_lissajous/uses/`, with seed 7. Run them from that folder. `python mri_rotation.py .. results.csv` turns a simulated object and estimates the rotation from the values on a sphere (about 5 minutes). `python uses_test.py ..` writes `audio.csv`, the field on a rigid sphere from 1 to 16 kHz, and `antennas.csv`, the direction of strongest emission of 16 dipoles (about 18 minutes). `python figures.py .. ../../../docs/assets/spherical_lissajous` draws the three pictures of the simulations. `python degree_check.py ..` repeats two audio cases with every degree of the spherical harmonics: the degree used in the tables is a cautious one, and a better one lowers their error.
