import csv
import os

import numpy as np

from deep import build, colour, escapes, here, prepare

assets = os.path.join(here, "..", "..", "docs", "assets", "mandelbrot_deep")
PALETTES = {"fuoco": ("inferno", 3, 0.15), "ghiaccio": ("twilight_shifted", 2, 0.1), "oro": ("cividis", 5, 0.0),
            "arcobaleno": ("turbo", 4, 0.05)}
SHOTS = [
    ("1e-155", "point_155.txt", "minibrot", 1.6, 1600, 1600, ("fuoco", "ghiaccio")),
    ("1e-155", "point_155.txt", "corona", 6.0, 1920, 1080, ("ghiaccio", "oro")),
    ("1e-155", "point_155.txt", "ricami", 25.0, 1920, 1080, ("arcobaleno", "fuoco")),
    ("1e-155", "point_155.txt", "galassia", 200.0, 1920, 1080, ("fuoco", "ghiaccio")),
    ("1e-1048", "point_1048.txt", "corona", 6.0, 960, 540, ("ghiaccio", "oro")),
    ("1e-1048", "point_1048.txt", "minibrot", 1.6, 1000, 1000, ("fuoco", "ghiaccio")),
    ("1e-1048", "point_1048.txt", "galassia", 200.0, 1280, 720, ("fuoco", "arcobaleno")),
]


def main():
    build()
    infos, rows = {}, []
    for depth, point, name, half, width, height, palettes in SHOTS:
        if point not in infos:
            infos[point] = prepare(point)
        val, seconds = escapes(infos[point], (-0.5, 0.0), half, width, height)
        for pal in palettes:
            colour(val, *PALETTES[pal], os.path.join(assets, f"{depth}_{name}_{pal}.jpg"))
        ok = np.isfinite(val)
        rows.append([depth, name, half, width, height, f"{seconds:.0f}", f"{np.mean(~ok):.3f}"])
        print(*rows[-1], flush=True)
    with open(os.path.join(here, "gallery.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["size", "view", "half_width", "width", "height", "seconds", "inside"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
