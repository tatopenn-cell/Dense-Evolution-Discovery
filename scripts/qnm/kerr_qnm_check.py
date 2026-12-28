import csv
import io
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from flint import ctx

from kerr_qnm import mode, track

here = os.path.dirname(os.path.abspath(__file__))
URL = "https://blackholes.tecnico.ulisboa.pt/Webpagecodes/l2.tar.gz"
NAMES = {2: "n1l2m2.dat", 1: "n1l2m1.dat", 0: "n1l2m0.dat", -1: "n1l2mm1.dat", -2: "n1l2mm2.dat"}


def published(path):
    data = open(path, "rb").read() if path else urllib.request.urlopen(URL, timeout=300).read()
    out = {}
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        for m, name in NAMES.items():
            rows = [[float(x) for x in line.split()[:5]] for line in tar.extractfile(name).read().decode("ascii").splitlines() if line.split()]
            out[m] = [r for r in rows if r[0] <= 0.98]
    return out


def build(folder):
    exe = os.path.join(folder, "kerr.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    src = os.path.join(here, "kerr_qnm_cli.cpp")
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", src, "-o", exe], check=True)
    return exe


def run(exe, cases):
    text = "".join(f"{a!r} {m} {d}\n" for a, m, d in cases)
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    res = []
    for line in out:
        x = line.split()
        assert int(x[4]) == 1 and int(x[6]) == 0
        res.append((complex(float(x[0]), float(x[1])), complex(float(x[2]), float(x[3])), float(x[5])))
    assert len(res) == len(cases)
    return res


def median(x):
    return sorted(x)[len(x) // 2]


def main():
    ctx.prec = 200
    table = published(sys.argv[1] if len(sys.argv) > 1 else None)
    rows, figure_data = [], {}
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for m in (2, 1, 0, -1, -2):
            ref = table[m]
            res = run(exe, [(r[0], m, 600) for r in ref])
            dw = [abs(w - complex(r[1], r[2])) for (w, _, _), r in zip(res, ref)]
            da = [abs(sep - complex(r[3], r[4])) for (_, sep, _), r in zip(res, ref)]
            worst = ref[dw.index(max(dw))][0]
            rows.append(["table", m, len(ref), f"{min(r[0] for r in ref):g}", f"{max(r[0] for r in ref):g}",
                         f"{median(dw):.1e}", f"{max(dw):.1e}", f"{worst:g}", f"{max(da):.1e}"])
            print(*rows[-1], sep=" | ", flush=True)
            figure_data[m] = (ref, [w for w, _, _ in res])
        sample = [(a, m) for m in (2, 1, 0, -1, -2) for a in (0.0, 0.3, 0.5, 0.7, 0.9, 0.98)]
        base = run(exe, [(a, m, 600) for a, m in sample])
        deep = run(exe, [(a, m, 4000) for a, m in sample])
        arb = []
        for (a, m), (w, sep, _) in zip(sample, base):
            u, _ = mode(a / 2, 2, m, 0, 2 * w, sep, 600, mp=True)
            arb.append(abs(complex(float(u.real.mid()), float(u.imag.mid())) / 2 - w))
        depth = max(abs(x[0] - y[0]) for x, y in zip(base, deep))
        print(f"depth 600 against 4000: {depth:.1e}")
        print(f"double against Arb, depth 600: {max(arb):.1e}")
        python = max(abs(track(a, 2, m, 0, 600)[0] / 2 - w) for (a, m), (w, _, _) in zip(sample, base))
        print(f"header against python: {python:.1e}")
        timing = []
        for a in (0.0, 0.3, 0.7, 0.98):
            t = median([run(exe, [(a, 2, 600)])[0][2] for _ in range(7)])
            timing.append([a, f"{t * 1e3:.2f}"])
            print(f"a/M={a}: {t * 1e3:.2f} ms")
    with open(os.path.join(here, "kerr_qnm_table.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["check", "m", "points", "a_min", "a_max", "median_diff_Momega", "max_diff_Momega", "a_of_max", "max_diff_A"])
        w.writerows(rows)
    with open(os.path.join(here, "kerr_qnm_timing.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["a_over_M", "milliseconds"])
        w.writerows(timing)
    figure(figure_data)


def figure(data):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for m in (2, 1, 0, -1, -2):
        ref, ours = data[m]
        line = ax.plot([w.real for w in ours], [-w.imag for w in ours], lw=1.5, label=f"m = {m}")[0]
        step = max(1, len(ref) // 12)
        ax.plot([r[1] for r in ref[::step]], [-r[2] for r in ref[::step]], "o", ms=4, mfc="none", color=line.get_color())
    ax.set_xlabel("Re(M omega)")
    ax.set_ylabel("-Im(M omega)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(here, "..", "..", "docs", "assets", "kerr_qnm", "modes.png"), dpi=150)


if __name__ == "__main__":
    main()
