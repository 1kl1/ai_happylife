# CUDA Setup

This project keeps the default `requirements.txt` small for DACON submission.
Use `requirements-cuda.txt` for local GPU training and Trial 2 experiments.

## Install

```bash
pip install -r requirements-cuda.txt
```

## Verify

```bash
python -c "from src.utils import print_cuda_summary; print_cuda_summary()"
```

Expected on a CUDA machine:

```text
[CUDA] using cuda:0 (...), torch=2.7.1+cu128, cuda=12.8
```

## Runtime Controls

- `CUDA_VISIBLE_DEVICES`: respected if already set; defaults to `0`.
- `AI_USE_CUDA=0`: force project helpers to use CPU.
- `AI_FORCE_CPU=1`: force CPU even when CUDA is visible.
- `AI_CUDA_DEVICE_INDEX`: LightGBM CUDA device id, defaults to `0`.
- `AI_LGBM_MAX_BIN`: optional LightGBM `max_bin` override for GPU speed tests.

## Notes

- `train.py` is still the TF-IDF + LogisticRegression baseline, so it logs CUDA
  status but remains CPU-bound.
- `experiments/exp-03` through `experiments/exp-07` try LightGBM's CUDA backend
  first when CUDA is visible. If the installed LightGBM package was not built
  with CUDA support, they retry on CPU automatically.
