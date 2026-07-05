import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
sys.path.append(os.path.join(ROOT, "experiments", "slm26-common"))

from gpu_seqcls_runner import run_from_config


if __name__ == "__main__":
    run_from_config(os.path.join(os.path.dirname(__file__), "config.json"))
