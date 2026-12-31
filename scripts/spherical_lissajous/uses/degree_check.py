import sys

import numpy as np

sys.argv = [sys.argv[0], sys.argv[1], "small"]
source = open("uses_test.py", encoding="utf-8").read().split("for name, run in")[0]
exec(source)

test = spread(3000)
for f, m1, m2 in ((8000, 19, 20), (16000, 31, 32)):
    ka = 2 * np.pi * f * 0.0875 / 343
    exact = ear(vectors(*test), ka)
    for method in ("harmonics_nodes", "harmonics_spread"):
        theta, phi = points(method, m1, m2)
        values = ear(vectors(theta, phi), ka)
        chosen = int(np.sqrt(len(theta) / 1.5)) - 1
        errors = []
        for degree in range(chosen, int(np.sqrt(len(theta)))):
            coef = np.linalg.lstsq(harmonics(degree, theta, phi), values, rcond=None)[0]
            errors.append((np.linalg.norm(harmonics(degree, *test) @ coef - exact) / np.linalg.norm(exact), degree))
        print(f, len(theta), method, "chosen", chosen, f"{errors[0][0]:.2e}", "best", min(errors)[1], f"{min(errors)[0]:.2e}")
