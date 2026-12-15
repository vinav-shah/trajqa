"""
Print the README tables from results.csv (mean +- std over seeds).

  python make_table.py [results.csv]
"""
import csv
import sys
from collections import defaultdict

import numpy as np

QUESTIONS = ["crossings", "left", "temperature", "barrier"]

runs = defaultdict(dict)  # (system, variant, split) -> {seed: accs}. a rerun overwrites its row
for row in csv.DictReader(open(sys.argv[1] if len(sys.argv) > 1 else "results.csv")):
    runs[(row["system"], row["variant"], row["split"])][row["seed"]] = [float(row[q]) for q in QUESTIONS]

print("| System | Variant | Split | Seeds | " + " | ".join(q.capitalize() for q in QUESTIONS) + " |")
print("|---|---|---|---|" + "---|" * len(QUESTIONS))
for (system, variant, split), by_seed in runs.items():
    acc = 100 * np.array(list(by_seed.values()))
    cells = [f"{m:.1f} ± {s:.1f}" if len(acc) > 1 else f"{m:.1f}" for m, s in zip(acc.mean(0), acc.std(0))]
    print(f"| {system} | {variant} | {split} | {len(acc)} | " + " | ".join(cells) + " |")
