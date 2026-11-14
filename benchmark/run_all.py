"""Runs the whole offline evaluation: accuracy, latency, plots.

Usage: python benchmark/run_all.py
Datasets are downloaded to datasets/ on first run (ORL via fetch_olivetti_faces,
LFW via fetch_lfw_people). Results go to results/. Seeds are fixed (common.SEED).
Close other heavy programs first: latency numbers depend on CPU load.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)

STEPS = [
    ["select_params.py"],
    ["eval_accuracy.py"],
    ["detector_bench.py"],
    ["eval_latency.py"],
    ["make_plots.py"],
]

for step in STEPS:
    print(f"\n=== {' '.join(step)} ===", flush=True)
    log = os.path.join(ROOT, "results", step[0].replace(".py", "_log.txt"))
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, "-u", os.path.join(HERE, step[0]), *step[1:]],
                             cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in p.stdout:
            print(line, end="")
            f.write(line)
        if p.wait() != 0:
            sys.exit(f"{step[0]} failed (exit {p.returncode}); see {log}")
print("\nDone. See results/.")
