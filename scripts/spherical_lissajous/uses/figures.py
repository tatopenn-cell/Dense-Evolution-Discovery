import sys

import matplotlib
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

matplotlib.use("Agg")
import matplotlib.pyplot as plt

module, out = sys.argv[1], sys.argv[2]
sys.argv = [sys.argv[0], module]


def load(name, stop):
    space = {}
    exec(open(name, encoding="utf-8").read().split(stop)[0], space)
    return space


uses = load("uses_test.py", "for name, run in")
mri = load("mri_rotation.py", "small = ")

lon = np.linspace(-180, 180, 361)
lat = np.linspace(90, -90, 181)
phi_grid, theta_grid = np.meshgrid(np.radians(lon), np.radians(90 - lat))
theta, phi = theta_grid.ravel(), phi_grid.ravel()


def direction(u):
    return np.degrees(np.arctan2(u[1], u[0])), np.degrees(np.arcsin(np.clip(u[2], -1, 1)))


def draw(name, title, panels, marks=()):
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.6), constrained_layout=True)
    for ax, (label, field, cmap, low, high) in zip(axes, panels):
        im = ax.imshow(field.reshape(theta_grid.shape), extent=(-180, 180, -90, 90), cmap=cmap, vmin=low, vmax=high)
        ax.set_title(label, fontsize=10)
        ax.set_xlabel("longitude (degrees)")
        ax.set_xticks(range(-180, 181, 90))
        ax.set_yticks(range(-90, 91, 45))
        fig.colorbar(im, ax=ax, shrink=0.8)
        for x, y, marker, text in marks:
            ax.plot(x, y, marker, color="white", markeredgecolor="black", markersize=9, label=text)
    axes[0].set_ylabel("latitude (degrees)")
    if marks:
        axes[1].legend(loc="lower right", fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.savefig(out + "/" + name, dpi=110)
    plt.close(fig)


ka = 2 * np.pi * 8000 * 0.0875 / 343
values = uses["noisy"](uses["ear"](uses["vectors"](*uses["points"]("lissajous", 31, 32)), ka), 0.01)
rebuilt = 20 * np.log10(np.abs(uses["surrogate"]("lissajous", 31, 32, values)(theta, phi)))
exact = 20 * np.log10(np.abs(uses["ear"](uses["vectors"](theta, phi), ka)))
low, high = exact.min(), exact.max()
draw("uses_audio.png", "Level at the left ear of a rigid-sphere head, 8 kHz, for every source direction",
     [("exact (dB)", exact, "magma", low, high),
      ("rebuilt from 962 points, noise 1 % (dB)", rebuilt, "magma", low, high),
      ("difference (dB)", rebuilt - exact, "coolwarm", -0.5, 0.5)])
print("audio median", np.median(np.abs(rebuilt - exact)), "max", np.abs(rebuilt - exact).max())

uses["rng"] = np.random.default_rng(7)
field = uses["array"](1.5)
pts = uses["vectors"](*uses["points"]("lissajous", 19, 20))
g = uses["surrogate"]("lissajous", 19, 20, np.abs(uses["noisy"](field(pts), 0.01)) ** 2)
truth = uses["peak"](lambda t, p: np.abs(field(uses["vectors"](t, p))) ** 2)
found = uses["peak"](lambda t, p: np.real(g(t, p)))
power = np.abs(field(uses["vectors"](theta, phi))) ** 2
model = np.real(g(theta, phi))
top = power.max()
draw("uses_antennas.png", "Power radiated by 16 dipoles in every direction",
     [("exact", power / top, "viridis", 0, 1),
      ("rebuilt from 362 points, noise 1 %", model / top, "viridis", 0, 1),
      ("difference", (model - power) / top, "coolwarm", -0.05, 0.05)],
     marks=[(*direction(truth), "o", "strongest, exact"), (*direction(found), "x", "strongest, rebuilt")])
print("antenna error", uses["between"](truth, found))

mri["rng"] = np.random.default_rng(7)
points, f = mri["model"]("lissajous", 19, 20, 8, 0.01)
turn = np.radians(10) * np.array([1.0, 1.0, 1.0]) / np.sqrt(3)
data = mri["noisy"](mri["signal"](8 * points @ Rotation.from_rotvec(turn).as_matrix()), 0.01)
fit = least_squares(lambda w: f(*mri["angles"](points @ Rotation.from_rotvec(w).as_matrix())) - data,
                    np.zeros(3), x_scale=0.05).x
error = np.degrees((Rotation.from_rotvec(fit) * Rotation.from_rotvec(turn).inv()).magnitude())
u = mri["vectors"](theta, phi)
before = np.abs(mri["signal"](8 * u))
after = np.abs(mri["signal"](8 * u @ Rotation.from_rotvec(turn).as_matrix()))
top = before.max()
draw("uses_rotation.png", "Signal of a simulated object on a sphere, before and after a turn of 10 degrees",
     [("before the turn", before / top, "cividis", 0, 1),
      ("after the turn", after / top, "cividis", 0, 1),
      ("difference", (after - before) / top, "coolwarm", -0.3, 0.3)])
print("rotation found", np.degrees(np.linalg.norm(fit)), "error", error)
