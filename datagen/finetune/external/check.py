"""Kiểm mọi dòng external: tokenize_with_mask chạy được, có token để học, mọi call có tool tương ứng, và độ dài.

    python -X utf8 external/check.py data/ext/*.jsonl
"""
from __future__ import annotations

import json
import sys
from collections import Counter

from common import FT  # noqa: F401  (đặt sys.path tới finetune/ và baseline/)
from sft_format import tokenize_with_mask

BASE = "Qwen/Qwen3-4B-Instruct-2507"
MAX_LEN = 10240  # giống train_lora.py


def check(path, tok):
    bad, lens = Counter(), []
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        names = {t["function"]["name"] for t in r["tools"]}
        for m in r["messages"][r["train_from"]:]:
            for c in m.get("tool_calls") or []:
                if c["function"]["name"] not in names:
                    bad["call_without_tool"] += 1
        try:
            ids, labels = tokenize_with_mask(tok, r["messages"], r["tools"], r["train_from"])
        except AssertionError:
            bad["template"] += 1
            continue
        if all(x == -100 for x in labels):
            bad["no_label"] += 1
        lens.append(len(ids))
        if len(ids) > MAX_LEN:
            bad["too_long"] += 1
    lens.sort()
    q = lambda p: lens[int(p * (len(lens) - 1))] if lens else 0  # noqa: E731
    print(f"{path}: {len(lens)} dòng, token p50 {q(.5)} p90 {q(.9)} max {q(1)}, lỗi {dict(bad) or 'không'}")
    return not bad.get("template") and not bad.get("call_without_tool") and not bad.get("no_label")


if __name__ == "__main__":
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(BASE)
    ok = all([check(p, tok) for p in sys.argv[1:]])
    sys.exit(0 if ok else 1)
