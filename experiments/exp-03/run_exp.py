"""[exp-03] 세션 메타정보(session_meta) 정형 피처 + 텍스트 피처 결합 LightGBM 하이브리드 모델

가설: CI 실패 여부(last_ci_status), 열린 파일 수/확장자, 턴 인덱스 등 세션 상태 정형 피처를 
이전 이력 텍스트 피처(TF-IDF)와 결합하여 LightGBM 트리 모델로 학습하면, 
정형 조건(예: CI 실패 시 test/lint 분기)과 비정형 텍스트 간 상호작용을 포착하여Macro-F1이 추가 향상될 것이다.
"""

import json
import os
import sys
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import joblib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.metrics import evaluate_predictions
from src.utils import fit_lightgbm_with_optional_cuda, print_cuda_summary, seed_everything

def extract_enriched_text(obj):
    parts = []
    history = obj.get("history", [])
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

def extract_meta_features(obj):
    meta = obj.get("session_meta", {})
    ws = meta.get("workspace", {})
    
    # 1. 수치형 피처
    turn_index = meta.get("turn_index", 0)
    elapsed_sec = meta.get("elapsed_session_sec", 0)
    budget = meta.get("budget_tokens_remaining", 0)
    loc = ws.get("loc", 0)
    git_dirty = int(ws.get("git_dirty", False))
    
    # 2. open_files 피처
    open_files = ws.get("open_files", [])
    num_open_files = len(open_files)
    has_test_file = int(any("test" in f.lower() or "spec" in f.lower() for f in open_files))
    has_py_file = int(any(f.endswith(".py") for f in open_files))
    has_config_file = int(any(f.endswith(".toml") or f.endswith(".yaml") or f.endswith(".json") for f in open_files))
    
    # 3. CI 상태 원핫/이진화
    ci_status = ws.get("last_ci_status", "none")
    ci_failed = int(ci_status == "failed")
    ci_passed = int(ci_status == "passed")
    
    # 4. user_tier 원핫
    tier = meta.get("user_tier", "free")
    is_pro = int(tier == "pro")
    is_ent = int(tier == "enterprise")
    
    return [
        turn_index, elapsed_sec, budget, loc, git_dirty,
        num_open_files, has_test_file, has_py_file, has_config_file,
        ci_failed, ci_passed, is_pro, is_ent
    ]

def load_data(data_dir=None):
    if data_dir is None:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
    print(f"[exp-03] 1. 데이터 로드 및 정형/비정형 피처 가공 중... (경로: {data_dir})")
    train_jsonl_path = os.path.join(data_dir, "train.jsonl")
    labels_csv_path = os.path.join(data_dir, "train_labels.csv")
    
    labels_df = pd.read_csv(labels_csv_path)
    label_map = dict(zip(labels_df["id"], labels_df["action"]))
    
    ids, texts, metas, actions = [], [], [], []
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
                metas.append(extract_meta_features(obj))
                actions.append(label_map[sample_id])
                
    # 액션 라벨 정수 인코딩
    unique_actions = sorted(list(set(actions)))
    action_to_idx = {a: i for i, a in enumerate(unique_actions)}
    y_idx = np.array([action_to_idx[a] for a in actions])
    
    X_meta = np.array(metas, dtype=np.float32)
    return texts, X_meta, y_idx, unique_actions

def run_exp_03():
    seed_everything(42)
    print_cuda_summary()

    texts, X_meta, y_idx, classes = load_data()
    
    print("[exp-03] 2. 텍스트 TF-IDF 벡터화 (Top 10,000 N-gram)...")
    tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_text = tfidf.fit_transform(texts)
    
    print("[exp-03] 3. 정형 피처 + 비정형 희소 행렬 병합...")
    X_comb = hstack([X_text, X_meta]).tocsr()
    print(f"    -> 병합된 피처 행렬 형태: {X_comb.shape}")
    
    print("[exp-03] 4. Stratified K-Fold 로컬 검증 (LightGBM)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(X_comb, y_idx))
    
    X_train, X_val = X_comb[train_idx], X_comb[val_idx]
    y_train, y_val = y_idx[train_idx], y_idx[val_idx]
    
    lgbm_params = dict(
        n_estimators=350,
        learning_rate=0.08,
        num_leaves=63,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
        verbose=-1,
    )
    clf = fit_lightgbm_with_optional_cuda(
        lgb.LGBMClassifier,
        lgbm_params,
        X_train,
        y_train,
        label="exp-03",
    )
    val_preds_idx = clf.predict(X_val)
    
    # 인덱스를 원래 문자열 클래스로 복원
    idx_to_action = {i: a for i, a in enumerate(classes)}
    y_val_str = [idx_to_action[i] for i in y_val]
    val_preds_str = [idx_to_action[i] for i in val_preds_idx]
    
    print("\n" + "="*55)
    print(" 🏆 [exp-03] Local Validation 결과 (LightGBM Hybrid)")
    print("="*55)
    res = evaluate_predictions(y_val_str, val_preds_str, target_names=classes)
    return res["macro_f1"]

if __name__ == "__main__":
    run_exp_03()
