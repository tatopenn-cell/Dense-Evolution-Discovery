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
assets = os.path.join(here, "..", "..", "docs", "assets", "mittag_leffler_fractal")
ALPHA, VIEW = 0.6, (1.6, 2.2, 0.7)


def main(side):
    with tempfile.TemporaryDirectory() as folder:
        exe, out = os.path.join(folder, "zoom.exe"), os.path.join(folder, "field.bin")
        cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
        subprocess.run(cxx + ["-std=c++17", "-O3", "-march=native", "-pthread", os.path.join(here, "zoom.cpp"), "-o", exe], check=True)
        subprocess.run([exe, "draw", repr(ALPHA), str(side)] + [repr(v) for v in VIEW] + [out, "1", "0", "1"], check=True)
        val = np.fromfile(out, np.float32).reshape(side, side).astype(float)
    rgb = plt.get_cmap("magma")(np.log(np.where(val > 0, val, 1)) / np.log(61), bytes=True)[..., :3]
    rgb[val < 0] = 0
    image = Image.fromarray(rgb)
    image.save(os.path.join(assets, f"zoom_{side}.png"), optimize=True)
    image.resize((side * 2 // 5, side * 2 // 5), Image.LANCZOS).save(os.path.join(assets, "zoom_preview.png"), optimize=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 4000)
