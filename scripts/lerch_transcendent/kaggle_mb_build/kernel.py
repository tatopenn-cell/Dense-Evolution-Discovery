"""Compiles lerch_mellin_barnes.hpp (-Wall -Wextra -O2, C++17) and runs test_lerch_mellin_barnes.cpp against
both the abs(z) in [0.72, 0.99] corona points and the abs(z) in [1.01, 3.0] outside points, to confirm the
exponent-cutoff fix (-55 -> -300) in actual compiled code, not just in the Python prototype."""
import shutil
import subprocess
from pathlib import Path

print("=== /kaggle/input ===")
for p in Path("/kaggle/input").rglob("*"):
    print(p)

src = next(p for p in Path("/kaggle/input").rglob("lerch_mellin_barnes.hpp")).parent
work = Path("/kaggle/working")
for name in ("lerch_mellin_barnes.hpp", "test_lerch_mellin_barnes.cpp",
             "lerch_mellin_barnes_points.txt", "lerch_mb_outside_points.txt"):
    shutil.copy(src / name, work / name)

r = subprocess.run(
    ["g++", "-std=c++17", "-Wall", "-Wextra", "-O2",
     str(work / "test_lerch_mellin_barnes.cpp"), "-o", str(work / "test_lerch_mb")],
    cwd=work, capture_output=True, text=True,
)
print("=== compile stdout ===")
print(r.stdout)
print("=== compile stderr (warnings/errors) ===")
print(r.stderr)
print("compile return code:", r.returncode)
if r.returncode != 0:
    raise SystemExit("compile failed")

for pts in ("lerch_mellin_barnes_points.txt", "lerch_mb_outside_points.txt"):
    print(f"=== {pts} ===")
    rr = subprocess.run([str(work / "test_lerch_mb"), str(work / pts)], capture_output=True, text=True)
    print(rr.stdout)
    if rr.returncode != 0:
        print("run stderr:", rr.stderr)
