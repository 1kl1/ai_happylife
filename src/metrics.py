import numpy as np
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from typing import Union, List

def calculate_macro_f1(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List]) -> float:
    """
    DACON AI Agent 행동(Action) 의사결정 예측 챌린지 공식 평가지표 계산 함수
    
    Args:
        y_true: 실제 타겟 라벨 (1D array or list)
        y_pred: 예측 타겟 라벨 (1D array or list)
        
    Returns:
        float: Macro-averaged F1 Score
    """
    score = f1_score(y_true, y_pred, average='macro', zero_division=0)
    return float(score)

def evaluate_predictions(y_true: Union[np.ndarray, List], y_pred: Union[np.ndarray, List], target_names: List[str] = None) -> dict:
    """
    클래스별 F1 스코어 상세 보고서 생성 유틸리티
    
    Args:
        y_true: 실제 타겟 라벨
        y_pred: 예측 타겟 라벨
        target_names: 14개 클래스 이름 리스트 (선택)
        
    Returns:
        dict: 클래스별 세부 통계 및 전체 Macro-F1
    """
    macro_f1 = calculate_macro_f1(y_true, y_pred)
    report = classification_report(y_true, y_pred, target_names=target_names, output_dict=True, zero_division=0)
    
    print("=" * 60)
    print(f"[*] Total Macro-F1 Score: {macro_f1:.4f}")
    print("=" * 60)
    print(classification_report(y_true, y_pred, target_names=target_names, zero_division=0))
    print("=" * 60)
    
    return {
        "macro_f1": macro_f1,
        "detail_report": report
    }
