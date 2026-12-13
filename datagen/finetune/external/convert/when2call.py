"""When2Call (bản train_sft): chỉ có 2 loại nhãn, đều là câu tự do của assistant.
- từ chối -> oos.
- hỏi lại -> ask. Chỉ giữ khi suy ra được đúng 1 tham số thiếu: có 1 tool và tool đó có đúng 1 tham số bắt buộc.
"""
from __future__ import annotations

import json

from common import RAW, REFUSE, ext_tools

TARGET = {"ask": 1800, "oos": 500}


def convert(rng):
    rows = [json.loads(line) for line in open(RAW / "when2call" / "train_sft.jsonl", encoding="utf-8")]
    rng.shuffle(rows)
    out, n = [], {"ask": 0, "oos": 0}
    for i, x in enumerate(rows):
        tools, _ = ext_tools([json.loads(t) for t in x["tools"]])
        user, ans = x["messages"][0]["content"], x["messages"][-1]["content"]
        if REFUSE.search(ans) and "?" not in ans:
            cls, steps = "oos", [("oos",)]
        elif "?" in ans and len(tools) == 1 and len(tools[0]["function"]["parameters"]["required"]) == 1:
            cls, steps = "ask", [("ask", tools[0]["function"]["name"], tools[0]["function"]["parameters"]["required"][0])]
        else:
            continue
        if n[cls] >= TARGET[cls]:
            continue
        n[cls] += 1
        out.append({"id": f"when2call_{i}", "source": "when2call", "lang": "en", "apps": {"ext": "Tiện ích"},
                    "tools": tools, "history": [], "user": user, "steps": steps})
    return out
