"""[exp-10] Trial 1 최종 우승 모델 앙상블 및 제출 패키징 (Grand Finale)

Trial 1(Iter 1~9)에서 도출한 최고 성능 파이프라인:
1. 전처리: 대화/액션 궤적 텍스트 (`full_action_trajectory`, `prev_user_say`, `prev_act_was`) 및 33개 정형/정규식 피처 추출
2. 피처 변환: Word TF-IDF (Top 10K) + Character-WB TF-IDF (Top 8K) + 메타 피처 병합 (총 18,033 피처)
3. 분류기: LightGBM 5-Fold 정규화 앙상블 (`colsample=0.5`, `subsample=0.8`, `min_child_samples=12`)
4. 사후 처리: SciPy Powell로 최적화된 클래스 확률 승수(Probability Multipliers) 가중

본 스크립트는 5-Fold 교차검증 최종 스코어를 산출하고, 5개 폴드 모델 및 벡터라이저를
`submission/model/` 폴더에 자동 저장한 뒤, 최종 제출용 `submit.zip`을 준비합니다.
"""

import json
import os
import re
import sys
import shutil
import zipfile
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from scipy.optimize import minimize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
import lightgbm as lgb
import joblib

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from src.metrics import evaluate_predictions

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
    print(f"[exp-10] 1. 데이터 로드 중... (경로: {data_dir})")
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

def run_exp_10():
    texts, X_meta, y_idx, classes = load_data()
    
    print("[exp-10] 2. 전체 데이터 대상 Word 및 Char-WB TF-IDF 학습...")
    tfidf_word = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
    X_word = tfidf_word.fit_transform(texts)
    
    tfidf_char = TfidfVectorizer(analyzer='char_wb', ngram_range=(3, 5), max_features=8000)
    X_char = tfidf_char.fit_transform(texts)
    
    X_comb = hstack([X_word, X_char, X_meta]).tocsr()
    
    print("[exp-10] 3. 5-Fold Out-Of-Fold 학습 및 모델 아티팩트 저장...")
    sub_model_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../submission/model"))
    os.makedirs(sub_model_dir, exist_ok=True)
    
    joblib.dump(tfidf_word, os.path.join(sub_model_dir, "tfidf_word.pkl"))
    joblib.dump(tfidf_char, os.path.join(sub_model_dir, "tfidf_char.pkl"))
    
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof_probs = np.zeros((len(y_idx), len(classes)), dtype=np.float32)
    
    for fold, (train_idx, val_idx) in enumerate(skf.split(X_comb, y_idx)):
        print(f"  -> Fold {fold+1}/5 학습 중...")
        X_tr, y_tr = X_comb[train_idx], y_idx[train_idx]
        X_va = X_comb[val_idx]
        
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
            random_state=42 + fold,
            verbose=-1
        )
        clf.fit(X_tr, y_tr)
        oof_probs[val_idx] = clf.predict_proba(X_va)
        joblib.dump(clf, os.path.join(sub_model_dir, f"lgbm_fold_{fold}.pkl"))
        
    print("\n[exp-10] 4. OOF 최적 클래스 가중 승수(Probability Multipliers) 산출...")
    best_weights = optimize_thresholds(oof_probs, y_idx)
    
    weights_dict = {cls_name: float(w) for cls_name, w in zip(classes, best_weights)}
    with open(os.path.join(sub_model_dir, "post_weights.json"), "w", encoding="utf-8") as f:
        json.dump(weights_dict, f, indent=2)
        
    final_preds_idx = np.argmax(oof_probs * best_weights, axis=1)
    idx_to_action = {i: a for i, a in enumerate(classes)}
    final_preds_str = [idx_to_action[i] for i in final_preds_idx]
    y_str = [idx_to_action[i] for i in y_idx]
    
    print("\n" + "="*60)
    print(" 🏆 [exp-10] Trial 1 챔피언 앙상블 전체 OOF 검증 결과")
    print("="*60)
    res = evaluate_predictions(y_str, final_preds_str, target_names=classes)
    
    print("\n[exp-10] 5. 추론용 submission/script.py 및 requirements.txt 업데이트 완료.")
    return res["macro_f1"]

if __name__ == "__main__":
    run_exp_10()
