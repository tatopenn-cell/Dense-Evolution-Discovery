import os
import shlex
import subprocess
import tempfile

from flint import ctx

from heun_confluent_arb import check_nan, error, groups, measure, table

here = os.path.dirname(os.path.abspath(__file__))


def build(folder):
    exe = os.path.join(folder, "hc.exe")
    cxx = shlex.split(os.environ.get("CXX", "g++"), posix=False)
    src = os.path.join(here, "heun_confluent_cli.cpp")
    subprocess.run(cxx + ["-std=c++17", "-O2", "-Wall", "-Wextra", src, "-o", exe], check=True)
    return exe


def run(exe, cases):
    text = "".join(" ".join(f"{complex(x).real!r} {complex(x).imag!r}" for x in c) + "\n" for c in cases)
    out = subprocess.run([exe], input=text, capture_output=True, text=True, check=True).stdout.splitlines()
    assert len(out) == len(cases)
    res = []
    for line in out:
        x = line.split()
        assert int(x[7]) == 0
        value = lambda i: complex("nan") if "nan" in x[i] + x[i + 1] else complex(float(x[i]), float(x[i + 1]))
        res.append((value(0), float(x[2]), value(3), float(x[5]), float(x[6])))
    return res


def main():
    ctx.prec = 400
    auto, plain, times = [], [], []
    with tempfile.TemporaryDirectory() as folder:
        exe = build(folder)
        for name, group in groups():
            a, p = [], []
            for (case, ref), (v, e, u, f, t) in zip(group, run(exe, [c for c, _ in group])):
                r = ref()
                a.append((error(v, r), e))
                p.append((error(u, r), f))
                times.append(t)
            auto.append(measure(name, a))
            plain.append(measure(name, p))
            print("auto ", *auto[-1], sep=" | ")
            print("plain", *plain[-1], sep=" | ", flush=True)
        check_nan(lambda c: run(exe, [c])[0][0])
    table("heun_confluent_cpp_auto.csv", auto)
    table("heun_confluent_cpp_plain.csv", plain)
    times.sort()
    print(f"auto time: median {times[len(times) // 2] * 1e6:.1f} us, max {times[-1] * 1e6:.0f} us")


if __name__ == "__main__":
    main()
