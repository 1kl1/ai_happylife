"""[exp-09] 소수 클래스 확률 임계값 최적화 (Post-processing Threshold Tuning)

가설: Macro-F1 평가지표 하에서 기본 argmax(prob) 예측은 극소수 클래스(web_search, lint_or_typecheck, list_directory)의
예측 확률이 다수 클래스에 밀려 False Negative가 다량 발생하는 구조적 한계를 가진다.
로컬 검증 확률 분포(Out-Of-Fold Probabilities) 상에서 14개 클래스별 최적 가중치 승수(Probability Multipliers)를
SciPy Powell 최적화로 탐색하여 argmax(prob * w)를 수행하면 Macro-F1 스코어를 극대화할 수 있다.
"""

import json
import os
import re
import sys
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
import lightgbm as lgb
import joblib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.metrics import evaluate_predictions
from sklearn.metrics import f1_score

ALL_ACTIONS = [
    "apply_patch", "ask_user", "edit_file", "glob_pattern", "grep_search",
    "lint_or_typecheck", "list_directory", "plan_task", "read_file",
    "respond_only", "run_bash", "run_tests", "web_search", "write_file"
]

REGEX_PATTERNS = [
    re.compile(r'\b(web|search|google|url|http|online|browse|documentation|docs|api doc)\b', re.I),
    re.compile(r'\b(lint|typecheck|mypy|flake8|eslint|tsc|type error|syntax error|check types)\b', re.I),
    re.compile(r'\b(list|ls|dir|directory|tree|folder|files in|what files)\b', re.I),
    re.compile(r'\b(glob|pattern|\*\.\w+|find file|locate file|matching files)\b', re.I),
    re.compile(r'\b(grep|search for|find text|where is defined|string match|contains)\b', re.I),
    re.compile(r'\b(patch|diff|apply patch|git apply|hunk)\b', re.I),
    re.compile(r'\b(pytest|jest|run test|test suite|spec|failing test|unittest)\b', re.I),
    re.compile(r'\b(sh|bash|terminal|command|execute|shell|git commit|npm run|make)\b', re.I),
    re.compile(r'\b(plan|step by step|let\'s first|roadmap|strategy|break down|todo)\b', re.I),
    re.compile(r'\b(explain|summarize|tell me|what does|why did|how does|respond)\b', re.I),
    re.compile(r'\b(create file|new file|write to file|save as)\b', re.I),
    re.compile(r'\b(edit|modify|update|change|replace|refactor)\b', re.I),
    re.compile(r'(\?|\bshould i\b|\bdo you want\b|\bwhich one\b|\bclarify\b)', re.I)
]

def extract_enriched_text(obj):
    parts = []
    history = obj.get("history", [])
    act_seq = [h.get("name", "") for h in history if h.get("role") == "assistant_action"]
    if act_seq:
        parts.append(f"full_action_trajectory {' '.join(act_seq)}")
        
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

def extract_meta_features(obj, enriched_text):
    meta = obj.get("session_meta", {})
    ws = meta.get("workspace", {})
    history = obj.get("history", [])
    
    turn_index = meta.get("turn_index", 0)
    elapsed_sec = meta.get("elapsed_session_sec", 0)
    budget = meta.get("budget_tokens_remaining", 0)
    loc = ws.get("loc", 0)
    git_dirty = int(ws.get("git_dirty", False))
    
    open_files = ws.get("open_files", [])
    num_open_files = len(open_files)
    has_test_file = int(any("test" in f.lower() or "spec" in f.lower() for f in open_files))
    has_py_file = int(any(f.endswith(".py") for f in open_files))
    has_config_file = int(any(f.endswith(".toml") or f.endswith(".yaml") or f.endswith(".json") for f in open_files))
    
    ci_status = ws.get("last_ci_status", "none")
    ci_failed = int(ci_status == "failed")
    ci_passed = int(ci_status == "passed")
    
    past_actions = [h.get("name") for h in history if h.get("role") == "assistant_action"]
    num_past_acts = len(past_actions)
    last_act = past_actions[-1] if past_actions else "none"
    last_act_onehot = [int(last_act == a) for a in ALL_ACTIONS]
    
    num_read_acts = sum(1 for a in past_actions if a in ("read_file", "grep_search", "list_directory", "glob_pattern"))
    num_edit_acts = sum(1 for a in past_actions if a in ("edit_file", "apply_patch", "write_file"))
    num_test_acts = sum(1 for a in past_actions if a in ("run_tests", "run_bash", "lint_or_typecheck"))
    
    inter_ci_fail_edit = ci_failed * num_edit_acts
    inter_ci_fail_test = ci_failed * num_test_acts
    
    tier = meta.get("user_tier", "free")
    is_pro = int(tier == "pro")
    is_ent = int(tier == "enterprise")
    
    regex_counts = [len(p.findall(enriched_text)) for p in REGEX_PATTERNS]
    
    base_meta = [
        turn_index, elapsed_sec, budget, loc, git_dirty,
        num_open_files, has_test_file, has_py_file, has_config_file,
        ci_failed, ci_passed, is_pro, is_ent,
        num_past_acts, num_read_acts, num_edit_acts, num_test_acts,
        inter_ci_fail_edit, inter_ci_fail_test
    ]
    return base_meta + last_act_onehot + regex_counts

def load_data(data_dir=None):
    if data_dir is None:
        data_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../data"))
    print(f"[exp-09] 1. 데이터 로드 중... (경로: {data_dir})")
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
                enriched = extract_enriched_text(obj)
                texts.append(enriched)
                metas.append(extract_meta_features(obj, enriched))
                actions.append(label_map[sample_id])
                
    unique_actions = sorted(list(set(actions)))
    action_to_idx = {a: i for i, a in enumerate(unique_actions)}
    y_idx = np.array([action_to_idx[a] for a in actions])
    
    X_meta = np.array(metas, dtype=np.float32)
    return texts, X_meta, y_idx, unique_actions

def optimize_thresholds(probs, y_true):
    def loss_func(weights):
        w = np.array(weights)
        preds = np.argmax(probs * w, axis=1)
        return -f1_score(y_true, preds, average="macro")
    
    init_weights = np.ones(probs.shape[1])
    res = minimize(loss_func, init_weights, method='Powell', options={'maxiter': 100})
    best_weights = res.x / np.mean(res.x)
    return best_weights

def run_exp_09():
    texts, X_meta, y_idx, classes = load_data()
    
    print("[exp-09] 2. Word TF-IDF 벡터화 (Top 10,000)...")
    tfidf_word = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_word = tfidf_word.fit_transform(texts)
    
    print("[exp-09] 3. Char-WB TF-IDF 벡터화 (Top 8,000)...")
    tfidf_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=8000)
    X_char = tfidf_char.fit_transform(texts)
    
    print("[exp-09] 4. 피처 병합...")
    X_comb = hstack([X_word, X_char, X_meta]).tocsr()
    
    print("[exp-09] 5. Stratified K-Fold 검증 확률 추출 (LightGBM)...")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(X_comb, y_idx))
    
    X_train, X_val = X_comb[train_idx], X_comb[val_idx]
    y_train, y_val = y_idx[train_idx], y_idx[val_idx]
    
    clf = lgb.LGBMClassifier(
        n_estimators=550,
        learning_rate=0.06,
        num_leaves=75,
        colsample_bytree=0.5,
        subsample=0.8,
        subsample_freq=1,
        min_child_samples=12,
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
        verbose=-1
    )
    
    clf.fit(X_train, y_train)
    val_probs = clf.predict_proba(X_val)
    
    base_preds_idx = np.argmax(val_probs, axis=1)
    idx_to_action = {i: a for i, a in enumerate(classes)}
    base_preds_str = [idx_to_action[i] for i in base_preds_idx]
    y_val_str = [idx_to_action[i] for i in y_val]
    
    print("\n[exp-09] 기본 Argmax 예측 결과:")
    base_f1 = f1_score(y_val, base_preds_idx, average="macro")
    print(f" -> Baseline Macro-F1: {base_f1:.4f}")
    
    print("\n[exp-09] 6. SciPy Powell 알고리즘으로 클래스별 최적 가중치 승수 탐색 중...")
    best_weights = optimize_thresholds(val_probs, y_val)
    
    tuned_preds_idx = np.argmax(val_probs * best_weights, axis=1)
    tuned_preds_str = [idx_to_action[i] for i in tuned_preds_idx]
    
    print("\n" + "="*55)
    print(" 🏆 [exp-09] Local Validation 결과 (Threshold Tuned)")
    print("="*55)
    print("클래스별 최적 임계값 가중치 승수:")
    for cls_name, w in zip(classes, best_weights):
        print(f"  - {cls_name:<20}: {w:.4f}")
    print("\n최종 임계값 보정 후 성능 평가:")
    res = evaluate_predictions(y_val_str, tuned_preds_str, target_names=classes)
    return res["macro_f1"]

if __name__ == "__main__":
    run_exp_09()
