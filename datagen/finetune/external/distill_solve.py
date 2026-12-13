"""Distill bước 3: DeepSeek giải các yêu cầu mới bằng harness baseline (Agent, ToolEnv của đúng mẫu nền), ghi usage token.

Chạy từ thư mục baseline (cần src/ và configs/), ZAIC_DATA_ROOT trỏ tới data train:
    set -a; . ../.env; set +a
    python -X utf8 /path/finetune/external/distill_solve.py --config configs/deepseek.yaml \
        --inp req_pilot.jsonl --out runs/r1/out.jsonl --workers 4 [--temperature 0.6 --seed 4321] [--budget 5]

Khác `src.main --subset`: load_samples lấy mẫu gốc của train.jsonl theo id (audio_text cũ), nên ở đây truyền thẳng
mẫu của --inp vào src.main.run. Traces ở <out dir>/traces/train/<id>.json, usage từng request ở <out dir>/usage.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import os
import sys
import threading

sys.path.insert(0, os.getcwd())
import src.main  # noqa: E402
from src.config import load_config  # noqa: E402
from src.data import read_jsonl  # noqa: E402
from src.main import make_agent, run  # noqa: E402

PRICE = {"input": .10, "output": .35, "cache": .003}  # USD / 1M token


def cost(u: dict) -> float:
    cached = u.get("cached") or 0
    return ((u["prompt"] - cached) * PRICE["input"] + cached * PRICE["cache"] + u["completion"] * PRICE["output"]) / 1e6


def track_usage(llm, path, budget):
    """Bọc client.chat.completions.create (client dùng chung cho mọi clone): ghi usage, dừng khi vượt ngân sách."""
    comp, lock, total = llm.client.chat.completions, threading.Lock(), [0.0]
    orig = comp.create
    f = open(path, "a", encoding="utf-8")

    def create(*args, **kw):
        if total[0] > budget:
            raise RuntimeError(f"vượt ngân sách ${budget}")
        for attempt in range(8):  # client max_retries=0: 429 của provider làm hỏng cả mẫu, nên thử lại có giãn cách ở đây
            try:
                r = orig(*args, **kw)
                break
            except Exception as e:  # noqa: BLE001
                if "429" not in str(e) or attempt == 7:
                    raise
                time.sleep(min(60, 3 * 2 ** attempt) + random.random() * 3)
        u = r.usage
        if u is None:  # provider đôi khi trả response không kèm usage: không tính được, bỏ qua
            return r
        d = getattr(u, "prompt_tokens_details", None)
        rec = {"prompt": u.prompt_tokens, "completion": u.completion_tokens,
               "cached": (d.get("cached_tokens") if isinstance(d, dict) else getattr(d, "cached_tokens", None)) or 0}
        with lock:
            total[0] += cost(rec)
            f.write(json.dumps(rec) + "\n")
            f.flush()
        return r

    comp.create = create
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--temperature", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--budget", type=float, default=5.0, help="USD, tính riêng cho lần chạy này")
    ap.add_argument("--hints", help="json {id: chỉ dẫn sửa của meta-reviewer}; chỉ nối vào system prompt lúc giải, "
                                    "không vào data (mẫu dựng từ trace call)")
    a = ap.parse_args()
    if a.hints:
        from src.prompt import PromptBuilder  # không `import src.prompt`: biến src thành biến cục bộ của main
        hints, orig_build = json.load(open(a.hints, encoding="utf-8")), PromptBuilder.build

        def build(self, sample, *args, **kw):
            msgs, tools = orig_build(self, sample, *args, **kw)
            if sample.get("id") in hints:
                msgs[0] = {**msgs[0], "content": msgs[0]["content"] + "\n\nLưu ý khi giải: " + hints[sample["id"]]}
            return msgs, tools
        PromptBuilder.build = build
    cfg = load_config(a.config)
    for k in ("temperature", "seed"):
        if getattr(a, k) is not None:
            cfg["llm"][k] = getattr(a, k)
    samples = read_jsonl(a.inp)
    # biến thể (id `<id nền>_b`, `_v3`, `_u`: distill_gen.py) dùng ToolEnv của mẫu nền
    orig_open = src.main.open_env
    split = os.environ.get("ZAIC_SPLIT", "train")  # c4: public_test, env tự sinh mỗi id 1 thư mục
    src.main.open_env = lambda root, sp, sid: orig_open(root, sp, (re.match(r"train_\d+", sid) or re.match(r".+", sid)).group(0))
    agent = make_agent(cfg, split, mode="text_oracle")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    total = track_usage(agent.llm, os.path.join(os.path.dirname(a.out) or ".", "usage.jsonl"), a.budget)
    run(cfg, split, samples, a.out, agent, workers=a.workers)
    print(f"chi phí ước ${total[0]:.4f}", flush=True)


if __name__ == "__main__":
    main()
