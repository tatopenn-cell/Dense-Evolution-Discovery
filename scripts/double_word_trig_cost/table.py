import csv
import pathlib

here = pathlib.Path(__file__).parent
best, when = {}, ""
for line in (here / "kaggle.txt").read_text(encoding="utf-8").splitlines():
    if line.startswith("==== run"):
        when = line.split()[-1]
    elif line.startswith("cpp_double"):
        kind, x, *ns = line.split(",")
        old = best.get((kind, x, when), [float("inf")] * 3)
        best[kind, x, when] = [min(a, float(b)) for a, b in zip(old, ns)]
rows = []
for kind, x, w in best:
    if w == "before":
        b, a = best[kind, x, "before"], best[kind, x, "after"]
        rows.append([kind, x, *[int(v) for v in b], *[int(v) for v in a], *["%.2f" % (p / q) for p, q in zip(a, b)]])
with open(here / "results.csv", "w", newline="", encoding="utf-8") as out:
    w = csv.writer(out)
    w.writerow(["type", "x"] + ["%s_%s" % (f, s) for s in ("before_ns", "after_ns", "ratio") for f in ("sin", "cos", "tan")])
    w.writerows(rows)
lines = ["| type | x | sin before | sin after | cos before | cos after | tan before | tan after |", "|---|---|---:|---:|---:|---:|---:|---:|"]
for r in rows:
    lines.append("| `%s` | %s | %d | %d | %d | %d | %d | %d |" % (r[0], r[1].replace("..", " to "), r[2], r[5], r[3], r[6], r[4], r[7]))
(here / "table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print(len(rows), "rows")
