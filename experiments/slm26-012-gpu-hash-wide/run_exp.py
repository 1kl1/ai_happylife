import os
import runpy
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
BASE = ROOT / "experiments" / "slm26-010-gpu-hash-embeddingbag" / "run_exp.py"
CACHE = ROOT / "experiments" / "slm26-010-gpu-hash-embeddingbag" / "hashed_features.npz"

os.environ["HASH_OUT_DIR"] = str(OUT_DIR)
os.environ["HASH_CACHE_PATH"] = str(CACHE)
os.environ["HASH_EMBED_DIM"] = "192"
os.environ["HASH_HIDDEN_DIM"] = "768"
os.environ["HASH_DROPOUT"] = "0.35"
os.environ["HASH_EPOCHS"] = "18"
os.environ["HASH_LR"] = "0.001"
os.environ["HASH_WEIGHT_POWER"] = "0.9"

runpy.run_path(str(BASE), run_name="__main__")
