"""Protocol lock for v4d. No dependencies, so the laptop, the Kaggle uploader and the Kaggle job share the same check.

  python experiments/v4d_lock.py write     hash the plan and every file that decides an answer or a test (refuses to overwrite)
  python experiments/v4d_lock.py check
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = "results/v4d/protocol.sha256"
LOCKED = ["experiments/V4D_PROTOCOL.md", "experiments/v4d_models.py", "experiments/v4d_run.py", "experiments/v4d_analyze.py",
          "experiments/v4d_stats.py", "experiments/v4d_truncation.py",
          "experiments/v4d_kaggle_job.py", "experiments/v4_run.py", "experiments/v4c_run.py", "experiments/v4_analyze.py",
          "experiments/v4c_analyze.py", "uncertainty_rag/generator.py", "uncertainty_rag/controls.py", "uncertainty_rag/metrics.py",
          "results/v4d/questions.jsonl"]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(root=ROOT):
    """Exit unless every locked file is listed and unchanged."""
    lock = root / LOCK
    if not lock.exists():
        sys.exit("The protocol is not locked yet: main questions stay closed.")
    seen = dict(reversed(line.split(maxsplit=1)) for line in lock.read_text(encoding="utf-8").splitlines() if line.strip())
    for name in LOCKED:
        if seen.get(name) != digest(root / name):
            sys.exit(f"{name} is not in the lock or changed after it: main questions stay closed.")


def write(root=ROOT):
    if (root / LOCK).exists():
        sys.exit("Already locked. A lock is never replaced.")
    (root / LOCK).write_text("".join(f"{digest(root / n)}  {n}\n" for n in LOCKED), encoding="utf-8", newline="\n")


if __name__ == "__main__":
    dict(write=write, check=check)[sys.argv[1]]()
    print("lock", sys.argv[1], "ok")
