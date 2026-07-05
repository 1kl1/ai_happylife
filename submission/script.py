"""DACON AI Agent Action Prediction - deployment inference script (deploy-v2).

Deployable single-row pipeline (no transductive/future-history logic):
  blend( gen2_l448  [klue-large round-2 distilled student, rich_v4 text, len448],
         student_base_12ep [klue-base round-1 distilled student, rich_v4 text, len288],
         xgb_gpu [reduced TF-IDF features] )
  * per-class multipliers -> argmax

Artifacts are expected under ./model/deploy2 (see experiments/slm27-054-deploy-v2/).
"""
import csv
import json
import os
import re
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np

ALL_ACTIONS = [
    "apply_patch", "ask_user", "edit_file", "glob_pattern", "grep_search",
    "lint_or_typecheck", "list_directory", "plan_task", "read_file",
    "respond_only", "run_bash", "run_tests", "web_search", "write_file",
]
REQUIRED_KEYS = ("id", "session_meta", "history", "current_prompt")

REGEX_PATTERNS = {
    "web": re.compile(r"\b(web|search online|google|url|http|browse|documentation|docs)\b", re.I),
    "lint": re.compile(r"\b(lint|typecheck|mypy|eslint|tsc|type error|check types)\b", re.I),
    "list": re.compile(r"\b(list|ls|dir|directory|tree|folder|what files)\b", re.I),
    "glob": re.compile(r"(\*\.\w+|\bglob\b|\bpattern\b|find files?|matching files?)", re.I),
    "grep": re.compile(r"\b(grep|search for|find text|where is|defined|occurrences?)\b", re.I),
    "patch": re.compile(r"\b(patch|diff|apply patch|hunk)\b", re.I),
    "test": re.compile(r"\b(pytest|jest|test suite|run tests?|spec|failing test)\b", re.I),
    "bash": re.compile(r"\b(bash|shell|terminal|command|execute|npm run|make|build)\b", re.I),
    "plan": re.compile(r"\b(plan|steps?|roadmap|strategy|todo|break down)\b", re.I),
    "respond": re.compile(r"\b(explain|summari[sz]e|tell me|what does|why|how does)\b", re.I),
    "write": re.compile(r"\b(create file|new file|write file|overwrite|save as)\b", re.I),
    "edit": re.compile(r"\b(edit|modify|update|change|replace|refactor|fix|patch it)\b", re.I),
    "ask": re.compile(r"(\?|\bshould i\b|\bdo you want\b|\bwhich one\b|\bclarify\b)", re.I),
}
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
FILE_RE = re.compile(
    r"[\w/\\.-]*\w\.(?:py|js|ts|tsx|jsx|go|rs|java|rb|php|c|cc|cpp|h|hpp|cs|md|yml|yaml|json|toml|cfg|ini|txt|sh|sql|html|css|scss|gradle|lock|xml|csv)\b",
    re.I,
)
SPECIAL_FILES = re.compile(r"\b(Dockerfile|Makefile|README|LICENSE|requirements|package\.json|tsconfig|cargo\.toml|build\.gradle|pom\.xml)\b", re.I)
NUM_RE = re.compile(r"\d+")


def safe(value):
    if value is None:
        return ""
    return value if isinstance(value, str) else str(value)


def load_jsonl(path):
    samples = []
    with open(path, encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                samples.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{line_no} JSON parse failed: {exc}")
    return samples


def parse_step(sample_id):
    match = re.search(r"-step_(\d+)$", str(sample_id))
    return int(match.group(1)) if match else -1


def assistant_actions(sample):
    return [
        safe(item.get("name", ""))
        for item in (sample.get("history", []) or [])
        if item.get("role") == "assistant_action"
    ]


def compact_args(args):
    if not isinstance(args, dict):
        return ""
    pieces = []
    for key in ("path", "scope", "pattern", "cmd", "command", "file", "query"):
        if key in args:
            pieces.append(f"{key}={safe(args.get(key))}")
    return " ".join(pieces)


def meta_tokens_v1(sample):
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    open_files = ws.get("open_files", []) or []
    lang_mix = ws.get("language_mix", {}) or {}
    suffixes = [Path(safe(p)).suffix.lower() or Path(safe(p)).name.lower() for p in open_files[:10]]
    return " ".join(
        [
            f"user_tier={safe(meta.get('user_tier', 'unknown'))}",
            f"language_pref={safe(meta.get('language_pref', 'unknown'))}",
            f"ci={safe(ws.get('last_ci_status', 'none'))}",
            f"dirty={int(bool(ws.get('git_dirty', False)))}",
            "open_suffixes=" + " ".join(suffixes),
            "lang_mix=" + " ".join(sorted(lang_mix.keys())[:8]),
        ]
    )


def history_text_v1(sample, last_n=10):
    parts = []
    for item in (sample.get("history", []) or [])[-last_n:]:
        role = item.get("role", "")
        if role == "user":
            parts.append("prev_user " + safe(item.get("content", "")))
        elif role == "assistant_action":
            parts.append(
                "prev_action "
                + safe(item.get("name", ""))
                + " "
                + compact_args(item.get("args", {}))
                + " result "
                + safe(item.get("result_summary", ""))
            )
    return " ".join(parts)


def build_text_v1(sample, mode):
    current = "current " + safe(sample.get("current_prompt", ""))
    actions = assistant_actions(sample)
    trajectory = "trajectory " + " ".join(actions) if actions else "trajectory none"
    if mode == "current":
        return current
    if mode == "rich":
        return " ".join([meta_tokens_v1(sample), trajectory, history_text_v1(sample, 10), current])
    raise ValueError(mode)


def bucket(value, bounds):
    try:
        value = int(value or 0)
    except Exception:
        value = 0
    for bound in bounds:
        if value <= bound:
            return f"le_{bound}"
    return f"gt_{bounds[-1]}"


def dict_features_v1(sample, sample_id, rich_text):
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    hist = sample.get("history", []) or []
    actions = assistant_actions(sample)
    open_files = ws.get("open_files", []) or []
    last_action = actions[-1] if actions else "none"
    feats = {
        "step": f"s{parse_step(sample_id)}",
        "turn": bucket(meta.get("turn_index", 0), [1, 2, 3, 5, 8, 12, 18]),
        "elapsed": bucket(meta.get("elapsed_session_sec", 0), [90, 180, 360, 720, 1400]),
        "budget": bucket(meta.get("budget_tokens_remaining", 0), [10000, 50000, 100000, 150000]),
        "loc": bucket(ws.get("loc", 0), [1000, 5000, 15000, 40000, 100000]),
        "tier": safe(meta.get("user_tier", "unknown")),
        "lang": safe(meta.get("language_pref", "unknown")),
        "ci": safe(ws.get("last_ci_status", "none")),
        "dirty": str(int(bool(ws.get("git_dirty", False)))),
        "last_action": last_action,
        "n_history": bucket(len(hist), [0, 2, 4, 8, 12, 20]),
        "n_actions": bucket(len(actions), [0, 1, 2, 4, 6, 10]),
        "n_open": bucket(len(open_files), [0, 1, 2, 4, 8]),
    }
    for action in ALL_ACTIONS:
        feats[f"cnt_{action}"] = bucket(actions.count(action), [0, 1, 2, 4])
    for name, pattern in REGEX_PATTERNS.items():
        feats[f"rx_{name}"] = bucket(len(pattern.findall(rich_text)), [0, 1, 2, 4])
    for path in open_files[:6]:
        suffix = Path(safe(path)).suffix.lower()
        if suffix:
            feats[f"open_suffix_{suffix}"] = "1"
    return feats


def prompt_cross_features(sample, sample_id):
    prompt = safe(sample.get("current_prompt", ""))
    hist = sample.get("history", []) or []
    meta = sample.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    open_files = [safe(p) for p in (ws.get("open_files", []) or [])]
    actions = [h for h in hist if h.get("role") == "assistant_action"]
    last = actions[-1] if actions else None
    last_name = safe(last.get("name", "")) if last else "none"
    last_result = safe(last.get("result_summary", "")) if last else ""

    prompt_files = set(m.group(0).lower() for m in FILE_RE.finditer(prompt))
    prompt_files |= set(m.group(0).lower() for m in SPECIAL_FILES.finditer(prompt))
    open_basenames = set(Path(p).name.lower() for p in open_files)
    hist_arg_text = " ".join(
        safe((h.get("args", {}) or {}).get(k, ""))
        for h in actions[-6:]
        for k in ("path", "pattern", "cmd", "query", "scope")
        if isinstance(h.get("args", {}), dict)
    ).lower()

    feats = {}
    feats["x_has_file"] = str(int(bool(prompt_files)))
    feats["x_n_files"] = bucket(len(prompt_files), [0, 1, 2])
    feats["x_file_in_open"] = str(int(any(Path(f).name in open_basenames for f in prompt_files)))
    feats["x_file_in_histargs"] = str(int(any(Path(f).name.lower() in hist_arg_text for f in prompt_files)))
    feats["x_has_wildcard"] = str(int("*" in prompt))
    feats["x_has_question"] = str(int(bool(re.search(r"(\?|까\?|나요|을까|ㄹ까)", prompt))))
    feats["x_step0"] = str(int(parse_step(sample_id) <= 0))
    feats["x_no_history"] = str(int(len(actions) == 0))
    feats["x_last_result_nums"] = bucket(len(NUM_RE.findall(last_result)), [0, 1, 3])
    feats["x_last_had_matches"] = str(int(bool(re.search(r"(match|matches|found|hit|개|건)", last_result, re.I))))
    feats["x_last_action_hasfile"] = f"{last_name}|{int(bool(prompt_files))}"
    for name, pattern in KO_PATTERNS.items():
        feats[f"kx_{name}"] = bucket(len(pattern.findall(prompt)), [0, 1, 3])
    return feats


def meta_tokens_v4(obj):
    meta = obj.get("session_meta", {}) or {}
    ws = meta.get("workspace", {}) or {}
    lang_mix = ws.get("language_mix", {}) or {}
    open_files = ws.get("open_files", []) or []

    def bucket_int(value, bins):
        last = None
        for bound in bins:
            last = bound
            if value <= bound:
                return f"le_{bound}"
        return "gt_" + str(last)

    parts = [
        f"user_tier={safe(meta.get('user_tier', 'unknown'))}",
        f"language_pref={safe(meta.get('language_pref', 'unknown'))}",
        f"ci={safe(ws.get('last_ci_status', 'none'))}",
        f"git_dirty={int(bool(ws.get('git_dirty', False)))}",
        f"turn={bucket_int(int(meta.get('turn_index', 0) or 0), [2, 5, 10, 20])}",
        f"elapsed={bucket_int(int(meta.get('elapsed_session_sec', 0) or 0), [120, 300, 600, 1200])}",
        f"budget={bucket_int(int(meta.get('budget_tokens_remaining', 0) or 0), [25000, 75000, 125000, 175000])}",
        f"loc={bucket_int(int(ws.get('loc', 0) or 0), [2000, 10000, 30000, 80000])}",
    ]
    if open_files:
        suffixes = [Path(f).suffix.lower() or Path(f).name.lower() for f in open_files[:8]]
        parts.append("open_files=" + " ".join(suffixes))
    if lang_mix:
        parts.append("language_mix=" + " ".join(sorted(lang_mix.keys())[:8]))
    return " ".join(parts)


def build_text_v4(obj):
    prompt = "current_prompt: " + safe(obj.get("current_prompt", ""))
    actions = assistant_actions(obj)
    trajectory = "action_trajectory: " + " ".join(actions) if actions else "action_trajectory: none"
    parts = []
    for item in reversed((obj.get("history", []) or [])[-8:]):
        role = item.get("role", "")
        if role == "user":
            parts.append("prev_user: " + safe(item.get("content", "")))
        elif role == "assistant_action":
            args = item.get("args", {}) or {}
            arg_bits = []
            if isinstance(args, dict):
                for key in ("path", "scope", "pattern", "cmd", "command", "query"):
                    if key in args:
                        arg_bits.append(f"{key}={safe(args.get(key, ''))}")
            parts.append(
                "prev_action: " + safe(item.get("name", ""))
                + " args: " + " ".join(arg_bits)
                + " result: " + safe(item.get("result_summary", ""))
            )
    return " ".join([prompt, trajectory, meta_tokens_v4(obj), " ".join(parts)]).strip()


def bigram_prior_rows(samples, prior_data):
    global_dist = np.asarray(prior_data["global"], dtype=np.float64)
    table = prior_data["table"]
    rows = []
    for sample in samples:
        acts = assistant_actions(sample)
        last1 = acts[-1] if acts else "none"
        last2 = acts[-2] if len(acts) > 1 else "none"
        rows.append(np.asarray(table.get(f"{last2}>{last1}", global_dist), dtype=np.float64))
    return np.vstack(rows)


def normalize_rows(mat):
    mat = np.maximum(mat.astype(np.float64), 1e-9)
    return (mat / mat.sum(axis=1, keepdims=True)).astype(np.float32)


def svm_scores_to_probs(margins):
    margins = margins - margins.max(axis=1, keepdims=True)
    exp = np.exp(margins)
    return exp / np.maximum(exp.sum(axis=1, keepdims=True), 1e-12)


def predict_classical(samples, ids, deploy_dir, wanted=None):
    from scipy.sparse import csr_matrix, hstack

    bundle = joblib.load(os.path.join(deploy_dir, "classical.joblib"))

    def is_wanted(name):
        return wanted is None or name in wanted

    texts_current = [build_text_v1(s, "current") for s in samples]
    texts_rich = [build_text_v1(s, "rich") for s in samples]
    dicts = [dict_features_v1(s, sid, t) for s, sid, t in zip(samples, ids, texts_rich)]

    x_rich_word = bundle["rich_word"].transform(texts_rich)
    x_dict_v1 = bundle["scaler_v1"].transform(bundle["dict_vec_v1"].transform(dicts))

    scores = {}
    if is_wanted("ridge_lean_v2") or is_wanted("linear_svc_full_v2"):
        prior_data = json.loads(Path(deploy_dir, "bigram_prior.json").read_text(encoding="utf-8"))
        cross = [prompt_cross_features(s, sid) for s, sid in zip(samples, ids)]
        merged = [{**d, **c} for d, c in zip(dicts, cross)]
        x_rich_char = bundle["rich_char"].transform(texts_rich)
        x_curr_word = bundle["curr_word"].transform(texts_current)
        x_dict = bundle["scaler"].transform(bundle["dict_vec"].transform(merged))
        prior = bigram_prior_rows(samples, prior_data)
        log_prior = np.log(np.maximum(prior, 1e-9))
        x_prior = csr_matrix(log_prior - log_prior.mean(axis=1, keepdims=True))
        if is_wanted("ridge_lean_v2"):
            x_lean_v2 = hstack([x_rich_word, x_dict, x_prior], format="csr")
            scores["ridge_lean_v2"] = svm_scores_to_probs(bundle["ridge_lean_v2"].decision_function(x_lean_v2))
        if is_wanted("linear_svc_full_v2"):
            x_full_v2 = hstack([x_rich_word, x_rich_char, x_curr_word, x_dict, x_prior], format="csr")
            scores["linear_svc_full_v2"] = svm_scores_to_probs(bundle["linear_svc_full_v2"].decision_function(x_full_v2))
    if is_wanted("ridge_lean") and "ridge_lean" in bundle:
        x_lean_v1 = hstack([x_rich_word, x_dict_v1], format="csr")
        scores["ridge_lean"] = svm_scores_to_probs(bundle["ridge_lean"].decision_function(x_lean_v1))

    if is_wanted("xgb_gpu"):
        import xgboost as xgb_lib

        x_xgb = hstack(
            [
                bundle["xgb_word"].transform(texts_rich),
                bundle["xgb_char"].transform(texts_rich),
                bundle["xgb_curr"].transform(texts_current),
                x_dict_v1,
            ],
            format="csr",
        )
        booster = xgb_lib.Booster()
        booster.load_model(os.path.join(deploy_dir, "xgb_model.ubj"))
        dmat = xgb_lib.DMatrix(x_xgb)
        scores["xgb_gpu"] = booster.predict(dmat).astype(np.float32)
    return scores


def predict_transformers(samples, deploy_dir, member_config):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    texts = [build_text_v4(s) for s in samples]
    out = {}
    for name, cfg in member_config.items():
        mdir = os.path.join(deploy_dir, cfg.get("dir", name))
        max_length = int(cfg.get("max_length", 288))
        if not os.path.isdir(mdir):
            print(f"Warning: transformer dir missing: {mdir}")
            continue
        tokenizer = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(
            mdir, local_files_only=True, torch_dtype=torch.float16 if device.type == "cuda" else torch.float32
        )
        model.to(device)
        model.eval()
        batch_size = (48 if max_length > 320 else 96) if device.type == "cuda" else 16
        probs = []
        with torch.no_grad():
            for i in range(0, len(texts), batch_size):
                batch = tokenizer(
                    texts[i : i + batch_size], max_length=max_length, truncation=True,
                    padding=True, return_tensors="pt",
                ).to(device)
                logits = model(**batch).logits.float()
                probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        out[name] = np.concatenate(probs, axis=0).astype(np.float32)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"Transformer {name} done ({len(texts)} rows, max_length={max_length}).")
    return out


def main():
    test_dir = "./data"
    model_dir = "./model"
    out_dir = "./output"
    deploy_dir = os.path.join(model_dir, "deploy2")
    test_path = os.path.join(test_dir, "test.jsonl")
    out_path = os.path.join(out_dir, "submission.csv")
    os.makedirs(out_dir, exist_ok=True)

    samples = load_jsonl(test_path)
    n_bad = sum(1 for s in samples if any(k not in s for k in REQUIRED_KEYS))
    if n_bad:
        print(f"Warning: {n_bad} samples missing required keys")
    ids = [safe(s.get("id", "")) for s in samples]
    print(f"Loaded {len(samples)} test samples.")

    recipe = json.loads(Path(deploy_dir, "recipe.json").read_text(encoding="utf-8"))
    weights = dict(recipe["weights"])
    multipliers = np.asarray([recipe["multipliers"][a] for a in ALL_ACTIONS], dtype=np.float32)
    member_config = recipe.get("member_config", {})

    scores = {}
    classical_wanted = [m for m in weights if m not in member_config]
    if classical_wanted:
        try:
            scores.update(predict_classical(samples, ids, deploy_dir, wanted=set(classical_wanted)))
        except Exception as exc:
            print(f"Warning: classical members failed ({exc}).")

    try:
        scores.update(predict_transformers(samples, deploy_dir, member_config))
    except Exception as exc:
        print(f"Warning: transformer members failed ({exc}).")

    active = {name: w for name, w in weights.items() if name in scores and w > 0}
    if not active:
        raise SystemExit("No ensemble members produced predictions; cannot continue.")
    wsum = sum(active.values())
    blend = sum((w / wsum) * normalize_rows(scores[name]) for name, w in active.items())
    print(f"Blending members: { {k: round(v / wsum, 3) for k, v in active.items()} }")

    preds = np.argmax(blend * multipliers, axis=1)
    actions = [ALL_ACTIONS[int(p)] for p in preds]

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "action"])
        writer.writerows(zip(ids, actions))
    print(f"Wrote {out_path} ({len(ids)} rows).")


if __name__ == "__main__":
    main()
