"""In gọn mẫu để Claude QC: python -X utf8 qc_view.py <file> [n] [seed] [offset]"""
import json
import random
import sys
from datetime import datetime

rows = [json.loads(x) for x in open(sys.argv[1], encoding="utf-8")]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
rng = random.Random(sys.argv[3] if len(sys.argv) > 3 else "qc")
rng.shuffle(rows)
off = int(sys.argv[4]) if len(sys.argv) > 4 else 0
W = ["T2", "T3", "T4", "T5", "T6", "T7", "CN"]


def short(r, k=110):
    t = json.dumps(r, ensure_ascii=False, separators=(",", ":"))
    return t if len(t) <= k else t[:k] + "…"


for s in rows[off:off + n]:
    t = datetime.fromisoformat(s["context"]["current_time"])
    p = s["context"]["user_profile"]
    print(f"## {s['distill']['base_id']} {s['context']['current_time'][:16]} {W[t.weekday()]} | {p.get('city')} | nhà: {p.get('home_address')}")
    for h in s["history"]:
        if h["role"] == "user":
            print("  H.user:", h["audio_text"])
        else:
            print("  H.asst:", h.get("text"), [c["name"] + json.dumps(c["arguments"], ensure_ascii=False) for c in h.get("tool_calls") or []])
    print("  U:", s["audio_text"])
    for c, r in zip(s["label"]["tool_calls"], s["label"]["tool_results"]):
        print("   ", c["name"], json.dumps(c["arguments"], ensure_ascii=False), "->", short(r))
