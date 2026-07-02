import os
import random
from typing import Any, Callable, Dict

import numpy as np
import pandas as pd

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")

try:
    import torch
except ImportError:  # pragma: no cover - CPU-only submit environments may omit torch.
    torch = None


def _env_flag(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"0", "false", "no", "off"}


def cuda_enabled() -> bool:
    """Return True when this process should use CUDA and PyTorch can see a GPU."""
    if not _env_flag("AI_USE_CUDA", True) or _env_flag("AI_FORCE_CPU", False):
        return False
    return bool(torch is not None and torch.cuda.is_available())


def get_torch_device():
    """Return a torch.device for model/data placement."""
    if torch is None:
        return "cpu"
    return torch.device("cuda:0" if cuda_enabled() else "cpu")


def cuda_summary() -> Dict[str, Any]:
    """Small, serializable CUDA status snapshot for logs and smoke tests."""
    if torch is None:
        return {
            "torch_available": False,
            "cuda_available": False,
            "device": "cpu",
            "device_name": None,
            "torch_version": None,
            "cuda_version": None,
        }

    is_cuda = cuda_enabled()
    return {
        "torch_available": True,
        "cuda_available": is_cuda,
        "device": "cuda:0" if is_cuda else "cpu",
        "device_name": torch.cuda.get_device_name(0) if is_cuda else None,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def print_cuda_summary(prefix: str = "[CUDA]") -> None:
    info = cuda_summary()
    if info["cuda_available"]:
        print(
            f"{prefix} using {info['device']} ({info['device_name']}), "
            f"torch={info['torch_version']}, cuda={info['cuda_version']}"
        )
    else:
        reason = "torch is not installed" if not info["torch_available"] else "CUDA is not available"
        print(f"{prefix} using CPU ({reason})")


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch when available."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)

    if torch is None:
        return

    torch.manual_seed(seed)
    if cuda_enabled():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic


def lightgbm_cuda_params() -> Dict[str, Any]:
    """Return LightGBM parameters for CUDA tree learning when CUDA is available."""
    if not cuda_enabled():
        return {}

    params: Dict[str, Any] = {
        "device_type": "cuda",
        "gpu_device_id": int(os.environ.get("AI_CUDA_DEVICE_INDEX", "0")),
    }
    max_bin = os.environ.get("AI_LGBM_MAX_BIN")
    if max_bin:
        params["max_bin"] = int(max_bin)
    return params


def _is_lightgbm_accelerator_error(exc: Exception) -> bool:
    message = str(exc).lower()
    needles = ("cuda", "gpu", "device", "opencl", "boost not compiled")
    return any(needle in message for needle in needles)


def fit_lightgbm_with_optional_cuda(
    classifier_factory: Callable[..., Any],
    base_params: Dict[str, Any],
    x_train: Any,
    y_train: Any,
    label: str = "LightGBM",
) -> Any:
    """Fit LightGBM on CUDA when supported, retrying on CPU if the build lacks it."""
    cuda_params = lightgbm_cuda_params()
    if cuda_params:
        print(f"[CUDA] {label}: trying LightGBM CUDA backend")

    model = classifier_factory(**base_params, **cuda_params)
    try:
        model.fit(x_train, y_train)
        return model
    except Exception as exc:
        if not cuda_params or not _is_lightgbm_accelerator_error(exc):
            raise

        print(f"[CUDA] {label}: CUDA backend unavailable ({exc}); retrying on CPU")
        model = classifier_factory(**base_params)
        model.fit(x_train, y_train)
        return model


def load_data(data_dir: str = "data"):
    """
    Load DACON evaluation data from a project data directory.
    """
    test_path = os.path.join(data_dir, "test.csv")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"[!] Data file not found: {test_path}")

    df = pd.read_csv(test_path)
    return df
