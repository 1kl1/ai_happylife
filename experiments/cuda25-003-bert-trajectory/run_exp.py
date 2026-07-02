import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "experiments", "cuda25-common"))

from runner import run_from_file


if __name__ == "__main__":
    run_from_file(os.path.join(os.path.dirname(__file__), "config.json"))
