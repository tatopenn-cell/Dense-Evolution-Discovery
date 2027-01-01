# A fractal made with the Mittag-Leffler function

[![Branching fans and tufts of a fractal made with the Mittag-Leffler function; click for the image at 4000 by 4000 pixels](assets/mittag_leffler_fractal/zoom_preview.png)](assets/mittag_leffler_fractal/zoom_4000.png)

The picture is 1600×1600; click it to open the original at 4000×4000.

The Mandelbrot set comes from repeating z → z² + c and asking for which c the values stay bounded. Here the square is replaced by the Mittag-Leffler function,

$$E_\alpha(z) = \sum_{k=0}^{\infty} \frac{z^k}{\Gamma(\alpha k + 1)} ,$$

which for α = 1 is the exponential. Each pixel is a value of c. The iteration z → E_α(z) + c starts from z = 0, and the colour is the number of steps before z runs away. Black pixels did not run away in 60 steps.

The files are in `scripts/mittag_leffler_fractal/`; run the commands from that folder.

## Step 1: a small picture

The argument is the side of the picture in pixels.

```bash
python zoom.py 200
```

It compiles `zoom.cpp`, draws the window of the picture above (α = 0.6, c = 1.6 + 2.2i, half width 0.7) and writes `zoom_200.png` to `docs/assets/mittag_leffler_fractal/`, replacing `zoom_preview.png` there. It needs a C++17 compiler, NumPy, Matplotlib and Pillow.

## Step 2: how the shape changes with α

![Three planes for alpha 0.6, 0.8 and 1: vertical fingers for the exponential become thinner and then open like a fan](assets/mittag_leffler_fractal/planes.png)

The window is |Re c|, |Im c| ≤ 6, at 300×300. For α = 1 the large fingers repeat in the vertical direction. At α = 0.8 they are thinner and further apart, and at α = 0.6 they open like a fan.

## Step 3: which formula computes each value

| region | method |
|---|---|
| abs(z)^(1/α) ≤ 6 | the series |
| abs(z) > 30 | the asymptotic formula |
| between them, inside the sector where the integral converges | [the Mellin-Barnes integral](mittag_leffler_mellin.md) |
| between them, outside the sector | the series up to abs(z)^(1/α) = 24, then the asymptotic formula |

The error against ball arithmetic, on 300 random points with abs(z) ≤ 40 for each α:

| α | method | points | median error | largest error | above 1e-8 |
|---:|---|---:|---:|---:|---:|
| 0.6 | series | 38 | 7.0e-16 | 8.3e-09 | 0 |
| 0.6 | asymptotic | 62 | 3.5e-14 | 5.6e-11 | 0 |
| 0.6 | Mellin-Barnes | 131 | 1.4e-15 | 1.5e-08 | 1 |
| 0.8 | series | 62 | 1.4e-15 | 1.1e-04 | 3 |
| 0.8 | asymptotic | 138 | 7.4e-15 | 9.2e-11 | 0 |
| 0.8 | Mellin-Barnes | 100 | 4.3e-15 | 4.7e-13 | 0 |

`draw.py` computes this table, writes it to `accuracy.csv` and then draws the three planes. Drawing them took more than ten minutes for the first α alone on a laptop.

## The large picture

The 4000×4000 picture was drawn in five parts on Kaggle, each with one row in five, with four threads per part. The parts took between 28239 and 30167 seconds. `zoom.cpp` differs from `ml_fractal.cpp` in two points: it computes the coefficients of the series once, and it stops an orbit that no longer moves. On an 80×80 grid the two programs give the same pixels.

## The same map in ckormanyos/mandelbrot

![Escape-time picture in grey of the map E_0.8(z) + c: a dark half disc on the right with fan shaped bands and a lace like boundary](assets/mandelbrot_general_map/mittag_leffler_bw.png)

The map is proposed as a C++ class for [ckormanyos/mandelbrot](https://github.com/ckormanyos/mandelbrot) in [pull request 217](https://github.com/ckormanyos/mandelbrot/pull/217), and this picture is drawn by it: `E_0.8(z) + c` for c from -1.5 to 2.5 and from -2 to 2, at most 100 iterations, with the black and white colours of that repository.

The class uses other thresholds between the formulas than Step 3: the asymptotic expansion from abs(z)^(1/α) above 36, and outside the sector of the integral the series only up to 18. Its largest errors against ball arithmetic are between 2.8e-10 and 1.7e-8 for α = 0.3, 0.5, 0.8 and 0.95. These are measured on other points than the table of Step 3, up to abs(z) = 60, so the two sets of errors are not a direct comparison. The [code, the measurement and the program of the picture](https://github.com/tatopenn-cell/Dense-Evolution-Discovery/tree/main/scripts/mandelbrot_general_map) are in the repository.

## Limits

1. **Escape is decided by a rule,** not proved: z is in the sector where E_α grows and the size of the exponential term is above e⁵⁰.
2. **Sixty steps.** A black pixel may run away later.
3. **One sample per pixel,** so the finest branches look grainy.
4. **The series loses digits** for some z at α = 0.8, with errors up to 1.1e-4, so the smallest details of that plane are less certain.
5. **Error measured only for abs(z) ≤ 40** and on random points; the orbits also visit larger z.
6. **One window.** The zoom is at α = 0.6 only.
