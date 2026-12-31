import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

g = np.fromfile(sys.argv[1], dtype=complex).reshape(2161, 3840)
size = 1400
y, z = np.meshgrid(np.linspace(-1, 1, size), np.linspace(1, -1, size))
inside = y * y + z * z <= 1
x = np.sqrt(np.clip(1 - y * y - z * z, 0, None))
turn, tilt = np.arctan2(1.1, 1.7), np.arctan2(0.6, np.hypot(1.7, 1.1)) + 0.35
xr, zr = x * np.cos(tilt) - z * np.sin(tilt), x * np.sin(tilt) + z * np.cos(tilt)
px, py = xr * np.cos(turn) - y * np.sin(turn), xr * np.sin(turn) + y * np.cos(turn)
row = np.rint(np.arccos(np.clip(zr, -1, 1)) / np.pi * 2160).astype(int)
column = np.rint(np.mod(np.arctan2(py, px), 2 * np.pi) / (2 * np.pi) * 3840).astype(int) % 3840
ball = g[row, column]

fig, axes = plt.subplots(1, 2, figsize=(12, 5.6), dpi=130)
for ax, values, name, cmap in ((axes[0], np.angle(ball), "phase (radians)", "twilight"),
                               (axes[1], np.abs(ball), "amplitude", "viridis")):
    image = ax.imshow(np.ma.masked_where(~inside, values), cmap=cmap, interpolation="antialiased")
    ax.set_title(name)
    ax.axis("off")
    fig.colorbar(image, ax=ax, shrink=0.8)
fig.suptitle("Point source at 1 kHz on a sphere of radius 0.5 m: interpolant at 3970 nodes, on a 2161 x 3840 grid")
fig.tight_layout()
fig.savefig("../../docs/assets/spherical_lissajous/grid_field.png")
