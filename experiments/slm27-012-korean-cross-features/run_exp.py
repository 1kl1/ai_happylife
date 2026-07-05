import importlib.util
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, SGDClassifier
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MaxAbsScaler
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
METRICS_PATH = OUT_DIR / "metrics.json"
CACHE_DIR = ROOT / "experiments" / "slm27-common" / "prob_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"

spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

# Korean + English intent cues per action family. The data is Korean-heavy and the
# original REGEX_PATTERNS were English-only.
KO_PATTERNS = {
    "ko_grep": re.compile(r"(찾아줘|찾아봐|찾아서|검색|뒤져|어디서 (쓰|부르|호출)|어디에 있|어디 있|정의가|호출하는 데|쓰는 데|grep)", re.I),
    "ko_read": re.compile(r"(열어봐|열어 봐|읽어|훑어|살펴봐|까보자|들여다|내용 보|어떻게 (돼|되어) ?있|어떻게 생겼|보자\b|봐줄래|확인해 ?줘)", re.I),
    "ko_list": re.compile(r"(목록|구조|뭐뭐 있|뭐 있는지|폴더|디렉토리|루트에|트리|한눈에|어떤 파일들|파일들이 있)", re.I),
    "ko_glob": re.compile(r"(전부 (찾|긁)|다 긁어|모든 파일|확장자|패턴으로|\*\.\w+|와일드카드)", re.I),
    "ko_web": re.compile(r"(웹에서|온라인|구글|정석|권장 (방식|방법)|요즘 (쓰|간단)|최신 (버전|방식|페이지)|공식 문서|알아봐|찾아봐 ?줄?래?요?|검색해줘|레퍼런스)", re.I),
    "ko_plan": re.compile(r"(계획|단계 (좀 )?짜|순서 (좀 )?짜|로드맵|큰 그림|흐름 먼저|잡자|플랜|어떤 순서로|스텝)", re.I),
    "ko_ask": re.compile(r"(할까\?|갈까|어느 쪽|뭐가 나을|정해줘야|정해야|어떻게 (할|접근하)면 좋을지|추천 좀|어때\?|괜찮아\?|맞아\?)", re.I),
    "ko_lint": re.compile(r"(린트|타입체크|타입 에러|타입 검사|mypy|eslint|tsc\b)", re.I),
    "ko_test": re.compile(r"(테스트 돌려|테스트 실행|테스트부터|스펙 돌려|pytest|jest)", re.I),
    "ko_bash": re.compile(r"(실행해|돌려봐|명령어|커맨드|빌드 (돌려|해)|스크립트 돌려)", re.I),
    "ko_edit": re.compile(r"(고쳐|수정해|바꿔|리팩터|리팩토링|반영해|손보자|손대)", re.I),
    "ko_write": re.compile(r"(만들어줘|새 파일|파일 (하나 )?만들|생성해|작성해줘)", re.I),
    "ko_patch": re.compile(r"(패치|디프|diff|적용해)", re.I),
}

FILE_RE = re.compile(r"[\w/\\.-]*\w\.(?:py|js|ts|tsx|jsx|go|rs|java|rb|php|c|cc|cpp|h|hpp|cs|md|yml|yaml|json|toml|cfg|ini|txt|sh|sql|html|css|scss|gradle|lock|xml|csv)\b", re.I)
SPECIAL_FILES = re.compile(r"\b(Dockerfile|Makefile|README|LICENSE|requirements|package\.json|tsconfig|cargo\.toml|build\.gradle|pom\.xml)\b", re.I)
NUM_RE = re.compile(r"\d+")


def prompt_cross_features(sample, sample_id):
    prompt = base.safe(sample.get("current_prompt", ""))
    hist = sample.get("history", []) or []
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    open_files = [base.safe(p) for p in (ws.get("open_files", []) or [])]
    actions = [h for h in hist if h.get("role") == "assistant_action"]
    last = actions[-1] if actions else None
    last_name = base.safe(last.get("name", "")) if last else "none"
    last_result = base.safe(last.get("result_summary", "")) if last else ""
    last_args = last.get("args", {}) if last else {}
    if not isinstance(last_args, dict):
        last_args = {}

    prompt_files = set(m.group(0).lower() for m in FILE_RE.finditer(prompt))
    prompt_files |= set(m.group(0).lower() for m in SPECIAL_FILES.finditer(prompt))
    open_basenames = set(Path(p).name.lower() for p in open_files)
    hist_arg_text = " ".join(
        base.safe((h.get("args", {}) or {}).get(k, ""))
        for h in actions[-6:]
        for k in ("path", "pattern", "cmd", "query", "scope")
        if isinstance(h.get("args", {}), dict)
    ).lower()

    feats = {}
    feats["x_has_file"] = str(int(bool(prompt_files)))
    feats["x_n_files"] = base.bucket(len(prompt_files), [0, 1, 2])
    feats["x_file_in_open"] = str(int(any(Path(f).name in open_basenames for f in prompt_files)))
    feats["x_file_in_histargs"] = str(int(any(Path(f).name.lower() in hist_arg_text for f in prompt_files)))
    feats["x_has_wildcard"] = str(int("*" in prompt))
    feats["x_has_question"] = str(int(bool(re.search(r"(\?|까\?|나요|을까|ㄹ까)", prompt))))
    feats["x_step0"] = str(int(base.parse_step(sample_id) <= 0))
    feats["x_no_history"] = str(int(len(actions) == 0))
    feats["x_last_result_nums"] = base.bucket(len(NUM_RE.findall(last_result)), [0, 1, 3])
    feats["x_last_had_matches"] = str(int(bool(re.search(r"(match|matches|found|hit|개|건)", last_result, re.I))))
    feats["x_last_action_hasfile"] = f"{last_name}|{int(bool(prompt_files))}"
    for name, pattern in KO_PATTERNS.items():
        feats[f"kx_{name}"] = base.bucket(len(pattern.findall(prompt)), [0, 1, 3])
    return feats


def build_bigram_prior(y, samples, train_idx, n_classes, alpha=4.0):
    def key_of(sample):
        acts = base.assistant_actions(sample)
        last1 = acts[-1] if acts else "none"
        last2 = acts[-2] if len(acts) > 1 else "none"
        return f"{last2}>{last1}"

    global_counts = np.bincount(y[train_idx], minlength=n_classes).astype(np.float64)
    global_dist = global_counts / global_counts.sum()
    table = defaultdict(lambda: np.zeros(n_classes, dtype=np.float64))
    for i in train_idx:
        table[key_of(samples[i])][y[i]] += 1.0

    priors = {}
    for key, counts in table.items():
        priors[key] = (counts + alpha * global_dist) / (counts.sum() + alpha)

    def lookup(sample):
        return priors.get(key_of(sample), global_dist)

    return lookup


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def align_scores(model, x, n_classes):
    if hasattr(model, "predict_proba"):
        raw = model.predict_proba(x)
        out = np.zeros((x.shape[0], n_classes), dtype=np.float32)
        for col, label in enumerate(model.classes_):
            out[:, int(label)] = raw[:, col]
        return out
    raw = model.decision_function(x)
    if raw.ndim == 1:
        raw = np.vstack([-raw, raw]).T
    out = np.zeros((x.shape[0], n_classes), dtype=np.float32)
    for col, label in enumerate(model.classes_):
        out[:, int(label)] = raw[:, col]
    return softmax(out)


def tune_multipliers(scores, y_true, maxiter=90):
    def loss(log_weights):
        weights = np.exp(log_weights)
        preds = np.argmax(scores * weights, axis=1)
        return -f1_score(y_true, preds, average="macro", zero_division=0)

    res = minimize(loss, np.zeros(scores.shape[1]), method="Powell", options={"maxiter": maxiter, "disp": False})
    weights = np.exp(res.x)
    return weights / weights.mean()


def main():
    start = time.time()
    ids, samples, labels = base.load_data()
    classes = base.ALL_ACTIONS
    label_to_id = {label: idx for idx, label in enumerate(classes)}
    y = np.asarray([label_to_id[label] for label in labels], dtype=np.int64)

    texts_current = [base.build_text(sample, "current") for sample in samples]
    texts_rich = [base.build_text(sample, "rich") for sample in samples]
    dicts = [base.dict_features(sample, sample_id, text) for sample, sample_id, text in zip(samples, ids, texts_rich)]
    cross = [prompt_cross_features(sample, sample_id) for sample, sample_id in zip(samples, ids)]
    merged_dicts = [{**d, **c} for d, c in zip(dicts, cross)]

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, val_idx = next(skf.split(np.zeros(len(y)), y))
    y_val = y[val_idx]

    prior_lookup = build_bigram_prior(y, samples, train_idx, len(classes))
    prior_all = np.vstack([prior_lookup(sample) for sample in samples]).astype(np.float32)
    log_prior = np.log(np.maximum(prior_all, 1e-9))

    print("[slm27-012] vectorizing...", flush=True)
    rich_word = TfidfVectorizer(max_features=45000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    rich_char = TfidfVectorizer(max_features=45000, min_df=3, analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
    curr_word = TfidfVectorizer(max_features=25000, min_df=2, ngram_range=(1, 2), sublinear_tf=True)
    dict_vec = DictVectorizer()
    scaler = MaxAbsScaler()
    x_rich_word = rich_word.fit_transform(texts_rich)
    x_rich_char = rich_char.fit_transform(texts_rich)
    x_curr_word = curr_word.fit_transform(texts_current)
    x_dict = scaler.fit_transform(dict_vec.fit_transform(merged_dicts))
    x_prior = csr_matrix(log_prior - log_prior.mean(axis=1, keepdims=True))
    x_full = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict, x_prior], format="csr")
    x_lean = hstack([x_rich_word, x_dict, x_prior], format="csr")
    print(f"[slm27-012] shape={x_full.shape} elapsed={time.time()-start:.0f}s", flush=True)

    result = {
        "experiment_id": "slm27-012",
        "description": "Korean intent regexes, prompt-file cross features, and action-bigram prior added to the linear stack.",
        "feature_shape_full": list(x_full.shape),
        "models": {},
    }

    model_specs = {
        "sgd_log_full_v2": (
            SGDClassifier(
                loss="log_loss", alpha=2e-5, penalty="elasticnet", l1_ratio=0.08,
                class_weight="balanced", max_iter=18, tol=1e-4, random_state=42, n_jobs=-1,
            ),
            x_full,
        ),
        "linear_svc_full_v2": (
            LinearSVC(C=0.72, class_weight="balanced", random_state=42, dual="auto", max_iter=4000),
            x_full,
        ),
        "ridge_lean_v2": (
            RidgeClassifier(alpha=1.2, class_weight="balanced"),
            x_lean,
        ),
    }

    scores = {}
    for name, (model, x_mat) in model_specs.items():
        print(f"[slm27-012] fitting {name}...", flush=True)
        model.fit(x_mat[train_idx], y[train_idx])
        mat = align_scores(model, x_mat[val_idx], len(classes))
        scores[name] = mat
        preds = np.argmax(mat, axis=1)
        macro = float(f1_score(y_val, preds, average="macro", zero_division=0))
        mult = tune_multipliers(mat, y_val)
        tuned = float(f1_score(y_val, np.argmax(mat * mult, axis=1), average="macro", zero_division=0))
        result["models"][name] = {"macro_f1": macro, "tuned_macro_f1": tuned}
        print(f"[slm27-012] {name}: macro={macro:.4f} tuned={tuned:.4f}", flush=True)

    # Prior-multiplied variant of the strongest model.
    best_single = max(scores, key=lambda n: result["models"][n]["tuned_macro_f1"])
    prior_val = prior_all[val_idx]
    prior_sweep = {}
    for alpha in [0.0, 0.15, 0.3, 0.5]:
        mixed = scores[best_single] * np.power(np.maximum(prior_val, 1e-9), alpha)
        mult = tune_multipliers(mixed, y_val)
        macro = float(f1_score(y_val, np.argmax(mixed * mult, axis=1), average="macro", zero_division=0))
        prior_sweep[f"alpha_{alpha}"] = macro
        print(f"[slm27-012] prior alpha={alpha}: {macro:.4f}", flush=True)
    result["prior_sweep_on_" + best_single] = prior_sweep

    # Blend the v2 trio.
    names = list(scores)
    rng = np.random.default_rng(42)
    candidates = [np.ones(len(names), dtype=np.float32)]
    candidates += [np.eye(len(names), dtype=np.float32)[i] for i in range(len(names))]
    candidates += [rng.dirichlet(np.ones(len(names)) * 1.5).astype(np.float32) for _ in range(60)]
    best_blend = {"macro_f1": -1.0}
    for weights in candidates:
        weights = weights / max(float(weights.sum()), 1e-12)
        blend = sum(float(w) * scores[name] for w, name in zip(weights, names))
        macro = float(f1_score(y_val, np.argmax(blend, axis=1), average="macro", zero_division=0))
        if macro > best_blend["macro_f1"]:
            best_blend = {"macro_f1": macro, "model_weights": {name: float(w) for w, name in zip(weights, names)}}
    weights = np.asarray([best_blend["model_weights"][name] for name in names], dtype=np.float32)
    blend = sum(float(w) * scores[name] for w, name in zip(weights, names))
    mult = tune_multipliers(blend, y_val, maxiter=120)
    tuned = float(f1_score(y_val, np.argmax(blend * mult, axis=1), average="macro", zero_division=0))
    best_blend["tuned_macro_f1"] = tuned
    result["best_blend"] = best_blend
    print(f"[slm27-012] blend raw={best_blend['macro_f1']:.4f} tuned={tuned:.4f}", flush=True)

    preds_final = np.argmax(blend * mult, axis=1)
    report = classification_report(
        y_val, preds_final, labels=list(range(len(classes))), target_names=classes,
        output_dict=True, zero_division=0,
    )
    result["best_per_class_f1"] = {label: report[label]["f1-score"] for label in classes}

    np.savez_compressed(
        CACHE_DIR / "fold1_scores_v2.npz",
        val_idx=val_idx,
        y_val=y_val,
        prior_val=prior_val,
        classes=np.asarray(classes),
        **{f"score_{name}": mat for name, mat in scores.items()},
    )

    result["elapsed_sec"] = round(time.time() - start, 2)
    with METRICS_PATH.open("w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(json.dumps({"best_blend": best_blend, "elapsed_sec": result["elapsed_sec"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
