"""[Baseline Training & Validation] TF-IDF + 로지스틱 회귀 학습 스크립트 (train.py)

이 스크립트는 유저가 직접 첫 실험(Iteration)을 해볼 수 있도록 구성된 학습 및 로컬 검증 코드입니다.
1. 학습 데이터(`./data/train.jsonl`, `./data/train_labels.csv`) 로드
2. 피처 추출 (현재는 current_prompt 텍스트 추출 베이스라인)
3. Stratified K-Fold (또는 Train/Val Split)를 통한 공식 평가지표(Macro-F1) 로컬 검증
4. 전체 데이터 학습 및 모델 저장(`./model/tfidf_logreg.pkl`)
"""

import json
import os
import sys
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
import joblib

# 공식 평가지표 계산 유틸리티 로드
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from src.metrics import evaluate_predictions
from src.utils import print_cuda_summary, seed_everything

def load_train_data(data_dir="./data"):
    print("[1] 학습 데이터 로드 중...")
    train_jsonl_path = os.path.join(data_dir, "train.jsonl")
    labels_csv_path = os.path.join(data_dir, "train_labels.csv")
    
    # 1. 라벨 CSV 로드
    labels_df = pd.read_csv(labels_csv_path)
    label_map = dict(zip(labels_df["id"], labels_df["action"]))
    
    # 2. JSONL 파싱 및 피처 추출
    ids = []
    texts = []
    actions = []
    
    with open(train_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sample_id = obj.get("id", "")
            if sample_id in label_map:
                ids.append(sample_id)
                # --- [Iterative Experiment Focus] ---
                # 현재는 베이스라인으로 current_prompt만 추출합니다.
                # 다음 Iteration에서 obj.get("history", []) 내용이나 session_meta를 추가해 보실 수 있습니다!
                prompt = obj.get("current_prompt", "")
                texts.append(prompt if isinstance(prompt, str) else "")
                actions.append(label_map[sample_id])
                
    df = pd.DataFrame({"id": ids, "text": texts, "action": actions})
    print(f"    -> 총 {len(df)}개 샘플 로드 완료. 고유 액션 클래스 수: {df['action'].nunique()}개")
    return df

def run_validation_and_train():
    seed_everything(42)
    print_cuda_summary()

    df = load_train_data()
    
    X = df["text"]
    y = df["action"]
    
    # 모델 파이프라인 구성 (TF-IDF + LogisticRegression)
    print("\n[2] 모델 파이프라인 구성 중...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=25000, ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])
    
    # Stratified K-Fold 로컬 검증 (5-Fold 중 1개 Fold로 빠른 검증 수행)
    print("\n[3] 로컬 검증 (Validation) 수행 중 (Stratified K-Fold)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(X, y))
    
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    pipeline.fit(X_train, y_train)
    val_preds = pipeline.predict(X_val)
    
    print("\n" + "="*50)
    print(" 🏆 Local Validation 평가 결과 (Out-Of-Fold Sample)")
    print("="*50)
    evaluate_predictions(y_val, val_preds)
    
    # 최종 제출용 전체 데이터 학습 및 저장
    print("\n[4] 전체 학습 데이터로 최종 모델 학습 중...")
    pipeline.fit(X, y)
    
    os.makedirs("./model", exist_ok=True)
    model_path = "./model/tfidf_logreg.pkl"
    joblib.dump(pipeline, model_path)
    print(f"    -> 최종 모델 저장 완료: {model_path}")
    print("\n✨ 첫 실험 및 모델 학습 완료! 이제 `python script.py`를 실행하여 제출 파일을 생성할 수 있습니다.")

if __name__ == "__main__":
    run_validation_and_train()
