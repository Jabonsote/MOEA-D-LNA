"""
Run all MOEA/D-LNA examples.
"""

import subprocess
import sys
import os

examples_dir = os.path.dirname(__file__)
scripts = [
    "run_dtlz.py",
    "run_idtlz.py",
    "run_comparison.py",
]

for script in scripts:
    path = os.path.join(examples_dir, script)
    if os.path.exists(path):
        print(f"\n{'='*60}")
        print(f"Running {script}...")
        print(f"{'='*60}")
        result = subprocess.run([sys.executable, path],
                                capture_output=False,
                                cwd=examples_dir)
    else:
        print(f"  Skipping {script} (not found)")
