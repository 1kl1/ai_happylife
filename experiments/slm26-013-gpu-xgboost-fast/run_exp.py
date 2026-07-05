import os
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
BASE = ROOT / "experiments" / "slm26-011-gpu-xgboost-tfidf" / "run_exp.py"

os.environ["XGB_OUT_DIR"] = str(OUT_DIR)
os.environ["XGB_N_ESTIMATORS"] = "220"
os.environ["XGB_MAX_LEAVES"] = "64"
os.environ["XGB_LR"] = "0.08"
os.environ["XGB_SUBSAMPLE"] = "0.9"
os.environ["XGB_COLSAMPLE"] = "0.8"

runpy.run_path(str(BASE), run_name="__main__")
