import os
import shlex
import subprocess
import sys
import tempfile

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")
import matplotlib.pyplot as plt

here = os.path.dirname(os.path.abspath(__file__))
assets = os.path.join(here, "..", "..", "docs", "assets", "mellin_table")
ALPHA, VIEW, STEPS = 0.6, (1.1905, 2.5815, 0.02), 300


def main(side):
    with tempfile.TemporaryDirectory() as folder:
        exe, out = os.path.join(folder, "cloud.exe"), os.path.join(folder, "field.bin")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O3", "-march=native", "-pthread", os.path.join(here, "cloud.cpp"), "-o", exe], check=True)
        args = [exe, "draw", repr(ALPHA), str(side)] + [repr(v) for v in VIEW] + [out, "1", "0", "1"]
        subprocess.run(args, check=True, env=dict(os.environ, LIMIT=str(STEPS)))
        val = np.fromfile(out, np.float32).reshape(side, side).astype(float)
    rgb = plt.get_cmap("magma")(np.log(np.where(val > 0, val, 1)) / np.log(STEPS + 1), bytes=True)[..., :3]
    rgb[val < 0] = 0
    Image.fromarray(rgb).save(os.path.join(assets, f"cloud_{side}.png"), optimize=True)
    print(f"escaped {int((val > 0).sum())} of {val.size}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 600)
