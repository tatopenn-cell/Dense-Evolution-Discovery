# Deep Mandelbrot: a minibrot of size 10⁻¹⁰⁴⁸

![Spirals at level 4, about 10⁻⁷⁵, in the palette from black to yellow](assets/mandelbrot_deep/spiral_4_fire.jpg)

A **minibrot** is a small copy of the Mandelbrot set inside itself. This page finds one whose size is about 10⁻¹⁰⁴⁸ and draws it. The methods used are known ones (Newton's method for the nucleus, perturbation of one high-precision orbit, rebasing); nothing new is claimed about them. What is here is a point, its coordinates and the programs.

The files are in `scripts/mandelbrot_deep/`. They need `gmpy2`, NumPy, Matplotlib and a C++17 compiler (`CXX`).

## Step 1: find the point

```bash
python beside.py 1000
```

It starts from a point on the boundary near −0.1011 + 0.9563i. At each level it looks for a minibrot just beside the previous one, finds its period and refines its centre with Newton's method, doubling the number of digits. Eleven levels reach a size of 10⁻¹⁰⁴⁸ in 101 s on an Intel i5-8250U.

| quantity | value |
|---|---|
| period | 74486 |
| size | about 10⁻¹⁰⁴⁸ |
| digits kept | 2126 |

The full coordinates are in `point_1048.txt`: `re` and `im` are the centre, `size_re` and `size_im` give the scale and orientation. `point_155.txt` is a shallower point of size about 10⁻¹⁵⁵, found the same way. `python check.py point_1048.txt` recomputes the orbit with 300 more digits: the distance from the centre of the minibrot is about 10⁻²¹⁴¹.

## Step 2: draw it

One orbit, the one of the centre, is computed in high precision. It repeats after 74486 steps, so one period is enough. Each pixel follows only its difference from that orbit, in double precision with a separate exponent, because numbers like 10⁻¹⁰⁴⁸ are far below what a double can hold.

```bash
python gallery.py
```

## Step 3: the check

`python verify.py` takes the pixel that escapes first in a 16×16 image at 10⁻¹⁰⁴⁸ and iterates it directly in high precision, without the orbit of the centre. The program that draws gives 853550.06 steps, the direct iteration 853550.05.

## At 10⁻¹⁰⁴⁸

![Minibrot of size 1e-1048 with rings around it, blue and yellow](assets/mandelbrot_deep/1e-1048_corona_oro.jpg)

![The same view in another palette](assets/mandelbrot_deep/1e-1048_corona_ghiaccio.jpg)

## At 10⁻¹⁵⁵

![The minibrot](assets/mandelbrot_deep/1e-155_minibrot_fuoco.jpg)

![The minibrot, another palette](assets/mandelbrot_deep/1e-155_minibrot_ghiaccio.jpg)

![Rings around the minibrot](assets/mandelbrot_deep/1e-155_corona_ghiaccio.jpg)

![Rings, another palette](assets/mandelbrot_deep/1e-155_corona_oro.jpg)

![Wider view with the fine structure](assets/mandelbrot_deep/1e-155_ricami_arcobaleno.jpg)

![Fine structure, another palette](assets/mandelbrot_deep/1e-155_ricami_fuoco.jpg)

![Widest view](assets/mandelbrot_deep/1e-155_galassia_fuoco.jpg)

![Widest view, another palette](assets/mandelbrot_deep/1e-155_galassia_ghiaccio.jpg)

## Tentacles and stars: stop on the way down

The most varied shapes are not on the minibrot but on the way to it. Keep the centre on its nucleus and draw a view much wider than the minibrot, but still tiny: halfway down or three quarters of the way down, counted in the number of zeros.

```bash
python morph.py
```

| view | half width of the image | steps to escape |
|---|---|---|
| halfway | 4.345e-78 | 2861 to 2971 |
| three quarters | 1.053e-116 | 5727 to 5874 |

These need only a few thousand steps and draw in under a minute.

![Three quarters of the way down: a star of branching arms, orange on purple](assets/mandelbrot_deep/1e-155_three_quarters_fire.jpg)

![The same view in another palette](assets/mandelbrot_deep/1e-155_three_quarters_ice.jpg)

![Halfway down: branching tentacles](assets/mandelbrot_deep/1e-155_halfway_fire.jpg)

![The same view in another palette](assets/mandelbrot_deep/1e-155_halfway_ice.jpg)

## Spirals: start in the seahorse valley

The shapes depend on where the descent starts. Starting from a small minibrot in the **seahorse valley** and repeating the step "go down to a decoration, then stop on the way" adds one more round of spirals at each level.

```bash
python spirals.py
```

The first point is the minibrot near −0.74539836 + 0.11250463i. Each next one is found next to the previous, at the distance where its decorations are.

| level | period | size | digits |
|---:|---:|---|---:|
| 1 | 101 | about 10⁻¹²·⁴ | 54 |
| 2 | 336 | about 10⁻²³ | 75 |
| 3 | 1068 | about 10⁻⁴¹·⁹ | 113 |
| 4 | 3260 | about 10⁻⁷⁵ | 180 |

The picture at the top of the page is level 4, about 10⁻⁷⁵. It and the images below are squares centred on the nucleus, with half width equal to the size to the power 0.875, computed with four samples per pixel. The coordinates are in `spiral_2.txt` to `spiral_4.txt`.

![Spirals at level 4, in grey](assets/mandelbrot_deep/spiral_4_grey.jpg)

![Spirals at level 3, in the palette from black to yellow](assets/mandelbrot_deep/spiral_3_fire.jpg)

![Spirals at level 3, in grey](assets/mandelbrot_deep/spiral_3_grey.jpg)

![Spirals at level 2, in the palette from black to yellow](assets/mandelbrot_deep/spiral_2_fire.jpg)

![Spirals at level 2, in grey](assets/mandelbrot_deep/spiral_2_grey.jpg)

## Times

Eight threads of an Intel i5-8250U, clang (through zig) at `-O3`.

| size | view | pixels | time |
|---|---|---|---:|
| 10⁻¹⁵⁵ | minibrot | 1600×1600 | 285 s |
| 10⁻¹⁵⁵ | rings | 1920×1080 | 122 s |
| 10⁻¹⁵⁵ | fine structure | 1920×1080 | 94 s |
| 10⁻¹⁵⁵ | widest | 1920×1080 | 89 s |
| 10⁻¹⁰⁴⁸ | rings | 960×540 | 826 s |

## Limits

1. The point is one of a family built by the same rule, so the views at different depths look alike.
2. Only one pixel was checked by direct iteration.
3. Pixels not escaped after 40 periods are drawn black.
4. No series or linear approximation is used to skip steps.
5. The references for the methods were not read for this page.
