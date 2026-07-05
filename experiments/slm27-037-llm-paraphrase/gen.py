"""Generate LLM paraphrases of minority-class prompts with local Qwen2.5-0.5B-Instruct.

Output: paraphrases.jsonl with {"orig_id", "action", "orig", "paraphrase"} rows.
Only fold-1 TRAIN rows are paraphrased (val stays untouched).
"""
import importlib.util
import json
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import StratifiedKFold
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
OUT_PATH = OUT_DIR / "paraphrases.jsonl"
BASE_PATH = ROOT / "experiments" / "slm27-001-fast-linear-stack" / "run_exp.py"
spec = importlib.util.spec_from_file_location("slm27_fast_linear", BASE_PATH)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)

MODEL_PATH = ROOT / "hf_models" / "Qwen__Qwen2.5-0.5B-Instruct"
AUG_PLAN = {
    "web_search": 3,
    "ask_user": 2,
    "plan_task": 2,
    "lint_or_typecheck": 2,
    "list_directory": 2,
}
BATCH = 48
MAX_NEW = 120

SYSTEM = "너는 문장 스타일 변환기다. 사용자가 준 문장을 의미와 의도를 100% 유지하면서 말투/어순만 자연스럽게 바꿔 쓴다. 파일명, 함수명, 명령어, 라이브러리 이름 같은 기술 용어는 절대 바꾸지 않는다. 바꾼 문장 하나만 출력한다."


def main():
    start = time.time()
    device = torch.device("cuda:0")
    ids, samples, labels = base.load_data()
    label_to_id = {a: i for i, a in enumerate(base.ALL_ACTIONS)}
    y = np.asarray([label_to_id[l] for l in labels])
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    train_idx, _ = next(skf.split(np.zeros(len(y)), y))

    jobs = []
    for i in train_idx:
        copies = AUG_PLAN.get(labels[i], 0)
        prompt = (samples[i].get("current_prompt") or "").strip()
        if not prompt or len(prompt) > 600:
            continue
        for c in range(copies):
            jobs.append((ids[i], labels[i], prompt, c))
    print(f"[llm-gen] paraphrase jobs={len(jobs)}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL_PATH, local_files_only=True, dtype=torch.float16)
    model.to(device)
    model.eval()

    done = 0
    with OUT_PATH.open("w", encoding="utf-8") as out:
        for s in range(0, len(jobs), BATCH):
            chunk = jobs[s : s + BATCH]
            texts = [
                tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"문장: {prompt}\n바꾼 문장:"},
                    ],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                for _, _, prompt, _ in chunk
            ]
            enc = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=640).to(device)
            with torch.no_grad():
                gen = model.generate(
                    **enc,
                    max_new_tokens=MAX_NEW,
                    do_sample=True,
                    temperature=0.9,
                    top_p=0.92,
                    pad_token_id=tokenizer.pad_token_id,
                )
            outputs = tokenizer.batch_decode(gen[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
            for (orig_id, action, prompt, copy_idx), text in zip(chunk, outputs):
                para = text.strip().split("\n")[0].strip().strip('"')
                if len(para) < 5:
                    continue
                out.write(json.dumps({
                    "orig_id": orig_id, "action": action, "copy": copy_idx,
                    "orig": prompt, "paraphrase": para,
                }, ensure_ascii=False) + "\n")
            done += len(chunk)
            if (s // BATCH) % 20 == 0:
                rate = done / max(1e-9, time.time() - start)
                eta = (len(jobs) - done) / max(rate, 1e-9)
                print(f"[llm-gen] {done}/{len(jobs)} eta={eta/60:.1f}m", flush=True)

    print(f"[llm-gen] wrote {OUT_PATH} in {time.time()-start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
