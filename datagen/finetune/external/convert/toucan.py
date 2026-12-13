"""Toucan-1.5M (SFT): tool MCP thật, kết quả tool thật. Chỉ lấy mẫu 1 lượt user.
- subset irrelevant (assistant không gọi tool) -> oos, giới hạn số lượng.
- còn lại -> exec: các call theo thứ tự, kết quả dạng text được bọc {"ok": true, "result": ...}.
Câu trung gian và câu chốt của assistant bỏ, câu chốt thay bằng DONE_TEXT trong build_row.
"""
from __future__ import annotations

import ast
import json

from common import RAW, fn, snake

TARGET = {"exec": 1700, "oos": 150}
DROP_KEYS = {"$schema", "additionalProperties", "title"}
MAX_RESULT = 1500


def clean(x):
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items() if k not in DROP_KEYS}
    if isinstance(x, list):
        return [clean(v) for v in x]
    return x


def convert(rng):
    import pyarrow.parquet as pq

    rows = []
    for p in sorted((RAW / "toucan").glob("sft*.parquet")):
        rows += pq.read_table(p, columns=["uuid", "subset_name", "tools", "messages"]).to_pylist()
    rng.shuffle(rows)
    out, n = [], dict.fromkeys(TARGET, 0)
    for r in rows:
        cls = "oos" if r["subset_name"] == "irrelevant" else "exec"
        if n[cls] >= TARGET[cls]:
            if all(n[k] >= TARGET[k] for k in TARGET):
                break
            continue
        msgs = json.loads(r["messages"])
        if sum(m["role"] == "user" for m in msgs) != 1 or msgs[0]["role"] != "user":
            continue
        raw = [t["function"] for t in json.loads(r["tools"])]
        names = {t["name"]: f"ext.{snake(t['name'])}" for t in raw}
        tools = [fn(names[t["name"]], t.get("description", ""), clean(t.get("parameters") or {"type": "object"}))
                 for t in raw]
        calls, results = [], []
        try:
            for m in msgs[1:]:
                if m["role"] == "tool_call":
                    c = ast.literal_eval(m["content"])
                    a = c.get("arguments") or "{}"
                    calls.append((names[c["name"]], json.loads(a) if isinstance(a, str) else a))
                elif m["role"] == "tool_response":
                    results.append({"ok": True, "result": m["content"][:MAX_RESULT]})
        except (ValueError, SyntaxError, KeyError, json.JSONDecodeError):
            continue
        if (cls == "oos") != (not calls) or len(results) != len(calls):
            continue
        steps = [("oos",)] if cls == "oos" else [("call", c, a, res) for (c, a), res in zip(calls, results)]
        n[cls] += 1
        out.append({"id": f"toucan_{r['uuid']}", "source": "toucan", "lang": "en", "apps": {"ext": "Tiện ích"},
                    "tools": tools, "history": [], "user": msgs[0]["content"], "steps": steps})
    return out
