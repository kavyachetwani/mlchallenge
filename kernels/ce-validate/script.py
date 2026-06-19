"""
ce-validate: Run the official validator on ce-sub output files on Kaggle.

Copies validate_submission.py from the dataset, points it at ce-sub's
matching_results.tsv and candidate_pairs.tsv, and the test source files.
"""

import os
import subprocess
import sys
import json
import time

START_TIME = time.time()


def log(*a):
    """Timestamped logger."""
    elapsed = time.time() - START_TIME
    print(f"[{elapsed/60:.1f}m]", *a, flush=True)


INPUT = "/kaggle/input"
WORK = "/kaggle/working"


def find_file(name, root=INPUT):
    """Recursively find a file under root."""
    for dirpath, dirs, files in os.walk(root):
        if name in files:
            return os.path.join(dirpath, name)
    raise FileNotFoundError(f"{name} not found under {root}")


# Locate files
log("=== LOCATING FILES ===")

validator = find_file("validate_submission.py")
log(f"Validator: {validator}")

matching = find_file("matching_results.tsv")
log(f"Matching: {matching}")

candidate = find_file("candidate_pairs.tsv")
log(f"Candidate: {candidate}")

# Find the test directory containing test_source1.tsv
test_s1 = find_file("test_source1.tsv")
test_dir = os.path.dirname(test_s1)
log(f"Test dir: {test_dir}")

# Run the validator
log("=== RUNNING VALIDATOR ===")

cmd = [
    sys.executable, validator,
    "--matching", matching,
    "--candidate", candidate,
    "--test-dir", test_dir,
]
log(f"Command: {' '.join(cmd)}")

result = subprocess.run(cmd, capture_output=True, text=True)
print(result.stdout)
if result.stderr:
    print("STDERR:", result.stderr)
log(f"Exit code: {result.returncode}")

# Write metrics
passed = result.returncode == 0
metrics = {
    "step": "ce-validate",
    "validator_exit_code": result.returncode,
    "passed": passed,
}
with open(f"{WORK}/metrics.json", "w") as f:
    json.dump(metrics, f, indent=2)

# Also save the full validator output
with open(f"{WORK}/validation_report.txt", "w") as f:
    f.write(result.stdout)
    if result.stderr:
        f.write("\nSTDERR:\n")
        f.write(result.stderr)

log(f"\n=== VALIDATION {'PASSED' if passed else 'FAILED'} ===")

sys.exit(result.returncode)
