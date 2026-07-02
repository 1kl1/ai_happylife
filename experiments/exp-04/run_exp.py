"""[exp-04] 전체 행동 시퀀스 흐름 및 CI 실패 상호작용 피처 추가 LightGBM

가설: 에이전트의 작업은 '탐색(list/read/grep) -> 수정(edit/patch/write) -> 검증(run_tests/bash)'의 전형적인 흐름을 가진다.
세션 내 모든 과거 액션의 이름 시퀀스를 추출하고, 직전 액션 원핫 피처 및 (CI 실패 x 수정 횟수) 상호작용 피처를 추가하면
작업 단계 전환(Phase Transition)을 포착하여 Macro-F1이 추가 상승할 것이다.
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

ALL_ACTIONS = [
    "apply_patch", "ask_user", "edit_file", "glob_pattern", "grep_search",
    "lint_or_typecheck", "list_directory", "plan_task", "read_file",
    "respond_only", "run_bash", "run_tests", "web_search", "write_file"
]

def extract_enriched_text(obj):
    parts = []
    history = obj.get("history", [])
    
    # 1. 전체 액션 시퀀스 나열
    act_seq = [h.get("name", "") for h in history if h.get("role") == "assistant_action"]
    if act_seq:
        parts.append(f"full_action_trajectory {' '.join(act_seq)}")
        
    # 2. 최근 4개 대화/액션 상세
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
    history = obj.get("history", [])
    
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
    
    # 3. CI 상태
    ci_status = ws.get("last_ci_status", "none")
    ci_failed = int(ci_status == "failed")
    ci_passed = int(ci_status == "passed")
    
    # 4. 과거 액션 통계 및 직전 액션 원핫
    past_actions = [h.get("name") for h in history if h.get("role") == "assistant_action"]
    num_past_acts = len(past_actions)
    
    # 직전 액션 원핫
    last_act = past_actions[-1] if past_actions else "none"
    last_act_onehot = [int(last_act == a) for a in ALL_ACTIONS]
    
    # 카테고리별 누적 액션 수
    num_read_acts = sum(1 for a in past_actions if a in ("read_file", "grep_search", "list_directory", "glob_pattern"))
    num_edit_acts = sum(1 for a in past_actions if a in ("edit_file", "apply_patch", "write_file"))
    num_test_acts = sum(1 for a in past_actions if a in ("run_tests", "run_bash", "lint_or_typecheck"))
    
    # 5. 상호작용 피처
    inter_ci_fail_edit = ci_failed * num_edit_acts
    inter_ci_fail_test = ci_failed * num_test_acts
    
    tier = meta.get("user_tier", "free")
    is_pro = int(tier == "pro")
    is_ent = int(tier == "enterprise")
    
    base_meta = [
        turn_index, elapsed_sec, budget, loc, git_dirty,
        num_open_files, has_test_file, has_py_file, has_config_file,
        ci_failed, ci_passed, is_pro, is_ent,
        num_past_acts, num_read_acts, num_edit_acts, num_test_acts,
        inter_ci_fail_edit, inter_ci_fail_test
    ]
    return base_meta + last_act_onehot

def load_data(data_dir=None):
    if data_dir is None:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
    print(f"[exp-04] 1. 데이터 로드 및 액션 시퀀스/상호작용 피처 가공 중... (경로: {data_dir})")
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
                
    unique_actions = sorted(list(set(actions)))
    action_to_idx = {a: i for i, a in enumerate(unique_actions)}
    y_idx = np.array([action_to_idx[a] for a in actions])
    
    X_meta = np.array(metas, dtype=np.float32)
    return texts, X_meta, y_idx, unique_actions

def run_exp_04():
    seed_everything(42)
    print_cuda_summary()

    texts, X_meta, y_idx, classes = load_data()
    
    print("[exp-04] 2. 텍스트 TF-IDF 벡터화 (Top 12,000 N-gram)...")
    tfidf = TfidfVectorizer(max_features=12000, ngram_range=(1, 2))
    X_text = tfidf.fit_transform(texts)
    
    print("[exp-04] 3. 정형 피처 + 비정형 희소 행렬 병합...")
    X_comb = hstack([X_text, X_meta]).tocsr()
    print(f"    -> 병합된 피처 행렬 형태: {X_comb.shape}")
    
    print("[exp-04] 4. Stratified K-Fold 로컬 검증 (LightGBM)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(X_comb, y_idx))
    
    X_train, X_val = X_comb[train_idx], X_comb[val_idx]
    y_train, y_val = y_idx[train_idx], y_idx[val_idx]
    
    lgbm_params = dict(
        n_estimators=400,
        learning_rate=0.07,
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
        label="exp-04",
    )
    val_preds_idx = clf.predict(X_val)
    
    idx_to_action = {i: a for i, a in enumerate(classes)}
    y_val_str = [idx_to_action[i] for i in y_val]
    val_preds_str = [idx_to_action[i] for i in val_preds_idx]
    
    print("\n" + "="*55)
    print(" 🏆 [exp-04] Local Validation 결과 (Action Trajectory + Interaction)")
    print("="*55)
    res = evaluate_predictions(y_val_str, val_preds_str, target_names=classes)
    return res["macro_f1"]

if __name__ == "__main__":
    run_exp_04()
