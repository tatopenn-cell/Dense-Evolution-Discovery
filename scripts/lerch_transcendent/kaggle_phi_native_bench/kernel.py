import subprocess
from pathlib import Path

work = Path("/kaggle/working")

def run(cmd, **kw):
    print("+", " ".join(cmd))
    r = subprocess.run(cmd, cwd=work, capture_output=True, text=True, **kw)
    print(r.stdout[-6000:])
    if r.returncode != 0:
        print(r.stderr[-6000:])
        raise SystemExit(f"failed: {cmd}")
    return r

run(["git", "clone", "--depth", "1", "--branch", "hurwitz-zeta",
     "https://github.com/tatopenn-cell/math.git", "mathfork"])
run(["bash", "-c", "apt-get update -qq && apt-get install -y -qq libboost-dev"])

src = next(p for p in Path("/kaggle/input").rglob("lerch_phi_native.hpp")).parent
for name in ("lerch_phi_native.hpp", "lerch_mellin_barnes.hpp", "test_lerch_phi_native_blind.cpp",
             "test_lerch_phi_native_near_one.cpp", "lerch_phi_native_blind_points.txt", "map_near_one_confirmed.txt"):
    (work / name).write_bytes((src / name).read_bytes())

for exe, cpp in (("test_blind", "test_lerch_phi_native_blind.cpp"), ("test_near_one", "test_lerch_phi_native_near_one.cpp")):
    r = subprocess.run(
        ["g++", "-std=c++17", "-Wall", "-Wextra", "-O2", "-DLERCH_PHI_NATIVE_USE_BOOST",
         "-I", str(work / "mathfork/include"), str(work / cpp), "-o", str(work / exe)],
        cwd=work, capture_output=True, text=True,
    )
    print(f"=== compile {cpp} ===")
    print(r.stdout)
    print(r.stderr)
    print("compile return code:", r.returncode)
    if r.returncode != 0:
        raise SystemExit("compile failed")

import time
t0 = time.time()
rr = subprocess.run([str(work / "test_blind"), str(work / "lerch_phi_native_blind_points.txt")], capture_output=True, text=True)
print("=== blind benchmark (", time.time() - t0, "s ) ===")
print(rr.stdout)
if rr.returncode != 0:
    print("run stderr:", rr.stderr)

t0 = time.time()
rr2 = subprocess.run([str(work / "test_near_one"), str(work / "map_near_one_confirmed.txt")], capture_output=True, text=True)
print("near_one run time:", time.time() - t0, "s")
(work / "near_one_native_result.txt").write_text(rr2.stdout)
print("=== near_one output written, first 5 lines ===")
print("\n".join(rr2.stdout.splitlines()[:5]))
print("total output lines:", len(rr2.stdout.splitlines()))
if rr2.returncode != 0:
    print("run stderr:", rr2.stderr)
