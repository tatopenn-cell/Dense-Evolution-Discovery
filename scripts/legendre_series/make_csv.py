import csv
import pathlib
import re

here = pathlib.Path(__file__).parent
text = (here / "gcc_kaggle.txt").read_text(encoding="utf-8").split("==== run c++17 0")[1].split("No errors detected")[0]
rows, kind = [], ""
for line in text.splitlines():
    full = re.match(r"\s+(.+?)\s+size\s+(\d+)\s+value\s+([\d.]+)(?:\s+derivative\s+([\d.]+)\s+primitive\s+([\d.]+))?", line)
    if full:
        rows.append([kind, *[g or "" for g in full.groups()]])
    elif line.strip() and "\x1b" not in line:
        kind = line.strip()
with open(here / "results.csv", "w", newline="", encoding="utf-8") as out:
    w = csv.writer(out)
    w.writerow(["type", "function", "coefficients", "value_eps", "derivative_eps", "primitive_eps"])
    w.writerows(rows)
print(len(rows), "rows")
