"""Label-preserving surface augmentation for agent-action rows (Korean/English mixed prompts)."""
import random
import re
from collections import defaultdict

FILE_RE = re.compile(
    r"[\w/\\.-]*\w\.(?:py|js|ts|tsx|jsx|go|rs|java|rb|php|cc|cpp|hpp|cs|md|yml|yaml|json|toml|cfg|ini|txt|sh|sql|html|css|scss|gradle|xml|csv)\b"
)
NUM_RE = re.compile(r"\b\d{1,4}\b")

FILLERS = ["아 ", "음 ", "혹시 ", "그니까 ", "근데 ", "일단 ", "참고로 ", "우선 ", "그리고 ", "btw "]
ENDING_SWAPS = [
    ("봐줘", "봐줄래요"), ("봐줄래", "봐줘"), ("해줘", "해줄래요"), ("해줄래", "해줘"),
    ("보자", "봅시다"), ("하자", "합시다"), ("줘요", "줘"), ("주세요", "줘"),
    ("있어?", "있나요?"), ("있나요?", "있어?"), ("할까?", "할까요?"), ("할까요?", "할까?"),
    ("어때?", "어떨까요?"), ("궁금한데", "궁금해서 그런데"), ("모르겠어", "모르겠네요"),
    ("싶어", "싶은데"), ("싶은데", "싶어서"), ("좀 ", ""), ("한번 ", "한 번 "),
    ("빨리 ", ""), ("지금 ", ""), ("이제 ", ""),
]


def build_path_pool(samples):
    """Collect real file paths from the corpus, grouped by extension."""
    pool = defaultdict(set)
    for sample in samples:
        blobs = [sample.get("current_prompt") or ""]
        ws = (sample.get("session_meta", {}) or {}).get("workspace", {}) or {}
        blobs.extend(str(p) for p in (ws.get("open_files") or []))
        for item in sample.get("history", []) or []:
            if item.get("role") == "assistant_action":
                args = item.get("args", {}) or {}
                if isinstance(args, dict):
                    blobs.extend(str(v) for v in args.values())
        for blob in blobs:
            for m in FILE_RE.finditer(blob):
                path = m.group(0)
                ext = path.rsplit(".", 1)[-1].lower()
                if 3 <= len(path) <= 60:
                    pool[ext].add(path)
    return {ext: sorted(paths) for ext, paths in pool.items() if len(paths) >= 5}


def _swap_files(text, rng, path_pool, rename_map):
    def repl(m):
        path = m.group(0)
        if path in rename_map:
            return rename_map[path]
        ext = path.rsplit(".", 1)[-1].lower()
        candidates = path_pool.get(ext)
        if not candidates:
            return path
        new = rng.choice(candidates)
        rename_map[path] = new
        return new

    return FILE_RE.sub(repl, text)


def _jitter_numbers(text, rng):
    def repl(m):
        try:
            value = int(m.group(0))
        except ValueError:
            return m.group(0)
        if value <= 1:
            return m.group(0)
        delta = max(1, int(value * 0.3))
        return str(max(1, value + rng.randint(-delta, delta)))

    return NUM_RE.sub(repl, text)


def _swap_endings(text, rng, max_swaps=2):
    order = list(range(len(ENDING_SWAPS)))
    rng.shuffle(order)
    done = 0
    for idx in order:
        old, new = ENDING_SWAPS[idx]
        if old in text:
            text = text.replace(old, new, 1)
            done += 1
            if done >= max_swaps:
                break
    return text


def augment_sample(sample, rng, path_pool):
    """Return a mutated copy: prompt fillers/endings/file renames/number jitter.

    File renames are applied consistently to the prompt; history/meta stay intact
    (the model mostly keys on the prompt, and partial renames still read naturally).
    """
    new_sample = dict(sample)
    prompt = sample.get("current_prompt") or ""
    rename_map = {}
    ops = rng.sample(["filler", "endings", "files", "numbers"], k=rng.randint(2, 3))
    if "files" in ops:
        prompt = _swap_files(prompt, rng, path_pool, rename_map)
    if "numbers" in ops:
        prompt = _jitter_numbers(prompt, rng)
    if "endings" in ops:
        prompt = _swap_endings(prompt, rng)
    if "filler" in ops and rng.random() < 0.9:
        prompt = rng.choice(FILLERS) + prompt
    new_sample["current_prompt"] = prompt
    return new_sample
