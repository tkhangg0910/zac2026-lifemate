"""c5 lọc phần (c) / (d): lần giải của DeepSeek trên câu viết lại phải qua lọc máy (distill_filter.mech_reason) và ra
ĐÚNG state hash của gold bản gốc (mọi lần giải có). Không cần giám khảo: gold gốc đã được kiểm.

    (d) ZAIC_DATA_ROOT=<TRAIN root> ZAIC_SPLIT=train       python -X utf8 c5_check.py d
    (c) ZAIC_DATA_ROOT=c5/root      ZAIC_SPLIT=public_test python -X utf8 c5_check.py n

(d): label giữ nguyên TRAIN. (c): label = quỹ đạo lần 1 trên câu nhiễu (tra lại tên), hash = gold bản sạch.
Ra distill_<tag>.jsonl, filter_<tag>.jsonl.
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "external"))
from distill_filter import mech_reason, to_sample, trace_of  # noqa: E402
from synth import Base  # noqa: E402

ROOT, SPLIT = Path(os.environ["ZAIC_DATA_ROOT"]), os.environ["ZAIC_SPLIT"]
sys.path.insert(0, str(ROOT / SPLIT))
from zaic_tools import ToolEnv  # noqa: E402


def gold_hash(env_id, calls):
    env = ToolEnv(SPLIT, env_id, root=ROOT)
    for c in calls:
        env.call(c["name"], c["arguments"])
    return env.get_state_hash()


def main():
    tag = sys.argv[1]
    base = Base()
    reqs = [json.loads(x) for x in open(HERE / f"req_{tag}.jsonl", encoding="utf-8")]
    runs = [d for d in (HERE / tag / "r1", HERE / tag / "r2") if (d / "out.jsonl").exists()]
    why, out, log = Counter(), [], []
    for req in reqs:
        d = req["distill"]
        env_id = re.match(r"train_\d+", req["id"]).group(0) if tag.startswith("d") else d["base_id"]
        calls = req["label"]["tool_calls"] if tag.startswith("d") else d["src_calls"]
        try:
            ts = [trace_of(r, req["id"]) for r in runs]
        except FileNotFoundError:
            why["thiếu trace"] += 1
            continue
        t1, t2 = ts[0], ts[-1]
        r = mech_reason(base, req, t1, t2)
        target = gold_hash(env_id, calls)
        if not r and any(t["state_hash"] != target for t in ts):
            r = "khác hash gold"
        why[r or "giữ"] += 1
        log.append({"id": req["id"], "reason": r})
        if r:
            continue
        s = req if tag.startswith("d") else to_sample(req, t1)
        s = {**s, "distill": {**s["distill"], "state_hash": target}}
        out.append(s)
    with open(HERE / f"distill_{tag}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in out)
    with open(HERE / f"filter_{tag}.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in log)
    print(f"{len(reqs)} yêu cầu, {len(runs)} lần giải -> giữ {len(out)}", dict(why))


if __name__ == "__main__":
    main()
