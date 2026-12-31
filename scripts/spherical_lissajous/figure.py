import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

m1, m2 = 7, 6

def curve(t):
    return np.array([np.sin(m2 * t) * np.cos(m1 * t), np.sin(m2 * t) * np.sin(m1 * t), np.cos(m2 * t)])

t = np.linspace(0, 2 * np.pi, 3000)
line = curve(t)
all_nodes = curve(np.arange(2 * m1 * m2) * np.pi / (m1 * m2)).T
nodes = np.unique(np.round(all_nodes, 9) + 0.0, axis=0)
assert len(nodes) == m2 * (m1 - 1) + 2

view = np.array([np.cos(np.radians(22)) * np.cos(np.radians(35)), np.cos(np.radians(22)) * np.sin(np.radians(35)), np.sin(np.radians(22))])
front = view @ line >= 0
fig = plt.figure(figsize=(11, 5.6))
ax = fig.add_subplot(1, 2, 1, projection="3d")
u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 60), np.linspace(0, np.pi, 30))
ax.plot_surface(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v), np.cos(v), color="#dddddd", alpha=0.15, linewidth=0)
ax.plot(*np.where(front, line, np.nan), color="#1f5fbf", lw=1.6)
ax.plot(*np.where(front, np.nan, line), color="#1f5fbf", lw=0.8, alpha=0.3)
near = nodes @ view >= 0
ax.scatter(*nodes[near].T, color="#c8361f", s=34, depthshade=False)
ax.scatter(*nodes[~near].T, color="#c8361f", s=16, alpha=0.35, depthshade=False)
ax.view_init(22, 35)
ax.set_box_aspect((1, 1, 1), zoom=1.55)
ax.set_axis_off()
ax.set_title("One closed line on the sphere")

bx = fig.add_subplot(1, 2, 2)
theta = np.degrees(np.arccos(np.clip(line[2], -1, 1)))
phi = np.degrees(np.arctan2(line[1], line[0])) % 360
jump = np.r_[False, np.abs(np.diff(phi)) > 30]
bx.plot(np.where(jump, np.nan, phi), theta, color="#1f5fbf", lw=1)
a = np.arange(m1 + 1)
pts = np.array([(b * 180 / m2, i * 180 / m1) for i in a for b in range(2 * m2) if (i + b) % 2 == 0])
bx.scatter(*pts.T, color="#c8361f", s=30, zorder=3, clip_on=False)
bx.set_xlim(0, 360)
bx.set_ylim(180, 0)
bx.set_xticks(range(0, 361, 60))
bx.set_yticks([0, 45, 90, 135, 180])
bx.set_xlabel("longitude (degrees)")
bx.set_ylabel("angle from the north pole (degrees)")
bx.set_title("The same line, unrolled")
fig.suptitle(f"m1 = {m1}, m2 = {m2}: {len(nodes)} nodes")
fig.tight_layout()
fig.savefig("../../docs/assets/spherical_lissajous/curve.png", dpi=140)
