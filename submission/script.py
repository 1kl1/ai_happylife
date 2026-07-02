"""[Trial 1 Champion] 5-Fold LightGBM + Hybrid TF-IDF + Post-Processing 추론 (script.py)

AI 코딩 에이전트 다음 행동 예측 대회의 최종 제출용 추론 스크립트입니다.
저장된 Word TF-IDF, Char-WB TF-IDF 및 5-Fold LightGBM 모델 앙상블을 로드하고,
SciPy 최적화 사후 가중 승수(Probability Multipliers)를 적용하여 초고성능 예측을 수행합니다.
"""

import csv
import json
import os
import re
import joblib
import numpy as np
from scipy.sparse import hstack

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

def load_jsonl(path):
    samples = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                samples.append(json.loads(line))
    return samples

def main():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    MODEL_DIR = os.path.join(BASE_DIR, "model") if os.path.exists(os.path.join(BASE_DIR, "model")) else "./model"
    TEST_DIR = os.path.join(BASE_DIR, "data") if os.path.exists(os.path.join(BASE_DIR, "data")) else "./data"
    OUT_DIR = os.path.join(BASE_DIR, "output") if os.path.exists(os.path.join(BASE_DIR, "data")) else "./output"
    
    TEST_PATH = os.path.join(TEST_DIR, "test.jsonl")
    SAMPLE_SUB_PATH = os.path.join(TEST_DIR, "sample_submission.csv")
    OUT_PATH = os.path.join(OUT_DIR, "submission.csv")
    
    os.makedirs(OUT_DIR, exist_ok=True)
    
    print("1. 모델 및 벡터라이저 아티팩트 로딩 중...")
    tfidf_word = joblib.load(os.path.join(MODEL_DIR, "tfidf_word.pkl"))
    tfidf_char = joblib.load(os.path.join(MODEL_DIR, "tfidf_char.pkl"))
    
    with open(os.path.join(MODEL_DIR, "post_weights.json"), encoding="utf-8") as f:
        weights_dict = json.load(f)
        
    models = []
    for fold in range(5):
        model_path = os.path.join(MODEL_DIR, f"lgbm_fold_{fold}.pkl")
        if os.path.exists(model_path):
            models.append(joblib.load(model_path))
            
    classes = list(getattr(models[0], "classes_", ALL_ACTIONS))
    weights_vec = np.array([weights_dict.get(c, 1.0) for c in classes], dtype=np.float32)
    print(f" -> 로드 완료: 5-Fold 모델 {len(models)}개, 클래스 {len(classes)}개.")
    
    print("2. 테스트 데이터 로드 및 피처 추출 중...")
    samples = load_jsonl(TEST_PATH)
    ids, texts, metas = [], [], []
    for s in samples:
        ids.append(str(s.get("id", "")))
        en_txt = extract_enriched_text(s)
        texts.append(en_txt)
        metas.append(extract_meta_features(s, en_txt))
        
    X_word = tfidf_word.transform(texts)
    X_char = tfidf_char.transform(texts)
    X_meta = np.array(metas, dtype=np.float32)
    X_comb = hstack([X_word, X_char, X_meta]).tocsr()
    
    print("3. 5-Fold 앙상블 확률 예측 수행 중...")
    avg_probs = np.zeros((len(samples), len(classes)), dtype=np.float32)
    for m in models:
        avg_probs += m.predict_proba(X_comb) / len(models)
        
    print("4. 사후 확률 임계값 보정 및 최종 액션 결정 중...")
    weighted_probs = avg_probs * weights_vec
    pred_indices = np.argmax(weighted_probs, axis=1)
    preds = [classes[idx] for idx in pred_indices]
    
    print("5. submission.csv 생성 중...")
    pred_map = dict(zip(ids, preds))
    
    sub_rows = []
    with open(SAMPLE_SUB_PATH, encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for row in reader:
            sid = str(row["id"])
            if sid in pred_map:
                row["action"] = pred_map[sid]
            sub_rows.append(row)
            
    with open(OUT_PATH, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(sub_rows)
        
    print(f" -> 최종 제출 파일 생성 완료: {OUT_PATH} (총 {len(sub_rows)}건)")

if __name__ == "__main__":
    main()
