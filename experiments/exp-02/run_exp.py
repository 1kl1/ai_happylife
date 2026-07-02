"""[exp-02] 직전 대화 및 이전 액션 이력(history) 결합 실험

가설: current_prompt 단독으로는 이전 탐색 맥락을 알 수 없어 list_directory, glob_pattern 등 탐색 액션 예측이 불가능하다.
history의 최근 4개 턴(이전 사용자 발화 + 이전 에이전트 액션 이름/요약)을 텍스트로 결합하면 문맥 인식력이 대폭 향상될 것이다.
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

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.metrics import evaluate_predictions

def extract_enriched_text(obj):
    parts = []
    history = obj.get("history", [])
    # 최근 4개 이력 결합
    for h in history[-4:]:
        role = h.get("role", "")
        if role == "user":
            content = h.get("content", "")
            if content:
                parts.append(f"prev_user_say {content}")
        elif role == "assistant_action":
            act_name = h.get("name", "")
            act_res = h.get("result_summary", "")
            parts.append(f"prev_act_was {act_name} {act_res}")
            
    curr = obj.get("current_prompt", "")
    if curr:
        parts.append(f"curr_prompt {curr}")
    return " ".join(parts)

def load_data(data_dir=None):
    if data_dir is None:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
    print(f"[exp-02] 1. 최근 대화/액션 이력 결합 데이터 구성 중... (경로: {data_dir})")
    train_jsonl_path = os.path.join(data_dir, "train.jsonl")
    labels_csv_path = os.path.join(data_dir, "train_labels.csv")
    
    labels_df = pd.read_csv(labels_csv_path)
    label_map = dict(zip(labels_df["id"], labels_df["action"]))
    
    ids, texts, actions = [], [], []
    with open(train_jsonl_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            sample_id = obj.get("id", "")
            if sample_id in label_map:
                ids.append(sample_id)
                texts.append(extract_enriched_text(obj))
                actions.append(label_map[sample_id])
                
    return pd.DataFrame({"id": ids, "text": texts, "action": actions})

def run_exp_02():
    df = load_data()
    X = df["text"]
    y = df["action"]
    
    print("[exp-02] 2. 모델 파이프라인 구성 (TF-IDF 35000 + LogisticRegression)...")
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=35000, ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=1000, class_weight='balanced', random_state=42))
    ])
    
    print("[exp-02] 3. Stratified K-Fold 로컬 검증 수행 중...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(X, y))
    
    X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]
    
    pipeline.fit(X_train, y_train)
    val_preds = pipeline.predict(X_val)
    
    print("\n" + "="*55)
    print(" 🏆 [exp-02] Local Validation 결과 (Enriched History)")
    print("="*55)
    res = evaluate_predictions(y_val, val_preds)
    return res["macro_f1"]

if __name__ == "__main__":
    run_exp_02()
