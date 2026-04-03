"""
Convenience launcher — solves the ModuleNotFoundError on Windows.

Run from the repo root:
    python run_train.py
"""
import subprocess, sys, os

env = os.environ.copy()
env["PYTHONPATH"] = os.path.dirname(os.path.abspath(__file__))

result = subprocess.run(
    [sys.executable, "-m", "src.classification.train"],
    env=env,
    cwd=os.path.dirname(os.path.abspath(__file__)),
)
sys.exit(result.returncode)
