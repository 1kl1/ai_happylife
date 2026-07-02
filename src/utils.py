import os
import random
import numpy as np
import pandas as pd
import torch

def seed_everything(seed: int = 42):
    """
    재현성(Reproducibility)을 위한 완벽한 랜덤 시드 고정 유틸리티
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def load_data(data_dir: str = "data"):
    """
    DACON 평가 데이터 디렉토리에서 데이터를 로드하는 헬퍼 함수
    """
    test_path = os.path.join(data_dir, "test.csv")
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"[!] 데이터 파일을 찾을 수 없습니다: {test_path}")
    
    df = pd.read_csv(test_path)
    return df
