"""ToolACE: hội thoại nhiều lượt, call viết dạng [Tên Tool(a=1, b="x"), ...], kết quả tool là JSON.
Mỗi hội thoại lấy 1 mẫu: một lượt user mà assistant gọi tool ngay sau đó. Các lượt trước làm lịch sử.
Lượt user đầu mà assistant từ chối thì thành oos.
"""
from __future__ import annotations

import ast
import json

from common import RAW, REFUSE, ext_tools, history_turn

TARGET = {"exec": 2600, "oos": 400}


def split_calls(text: str):
    """'[A(x=1), B C(y="s")]' -> [("A", "x=1"), ("B C", 'y="s"')]. Trả None nếu không phải dạng call."""
    t = text.strip()
    if not (t.startswith("[") and t.endswith("]")):
        return None
    t, calls, i = t[1:-1], [], 0
    while i < len(t):
        j = t.find("(", i)
        if j < 0:
            return None if t[i:].strip(" ,") else calls
        name, depth, q, k = t[i:j].strip(" ,"), 0, None, j
        while k < len(t):
            c = t[k]
            if q:
                q = None if c == q and t[k - 1] != "\\" else q
            elif c in "\"'":
                q = c
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    break
            k += 1
        calls.append((name, t[j + 1:k]))
        i = k + 1
    return calls


def parse_args(s: str) -> dict | None:
    try:
        node = ast.parse(f"f({s})", mode="eval").body
        return {kw.arg: ast.literal_eval(kw.value) for kw in node.keywords if kw.arg}
    except (SyntaxError, ValueError):
        return None


def tools_of(system: str):
    i = system.find("[{")
    if i < 0:
        return []
    try:
        return json.JSONDecoder().raw_decode(system[i:])[0]
    except json.JSONDecodeError:
        return []


def calls_of(msg, names):
    parsed = split_calls(msg["value"]) if msg["from"] == "assistant" else None
    if not parsed:
        return None
    calls = []
    for name, a in parsed:
        args = parse_args(a)
        if name not in names or args is None:
            return []
        calls.append((names[name], args))
    return calls


def results_of(msg, k):
    try:
        res = json.loads(msg["value"])
        res = [r.get("results", r) if isinstance(r, dict) else r for r in res]
    except (json.JSONDecodeError, TypeError, AttributeError):
        res = []
    return (res + [{"ok": True}] * k)[:k]


def convert(rng):
    data = json.load(open(RAW / "toolace" / "data.json", encoding="utf-8"))
    rng.shuffle(data)
    out, n = [], dict.fromkeys(TARGET, 0)
    for d_i, d in enumerate(data):
        tools, names = ext_tools(tools_of(d["system"]))
        conv = d["conversations"]
        # khoảng 14% mẫu dồn cả lịch sử vào 1 lượt user ("Role definition: Inquirer..."): không phải hội thoại thật,
        # và khi dịch, model trả lời luôn thay vì dịch
        if not tools or not conv or any("Role definition" in m["value"] for m in conv if m["from"] == "user"):
            continue
        # chọn ngẫu nhiên một lượt user đứng ngay trước một lượt gọi tool
        cands = [u for u in range(len(conv) - 1) if conv[u]["from"] == "user" and calls_of(conv[u + 1], names)]
        if not cands:
            if (n["oos"] < TARGET["oos"] and len(conv) >= 2 and conv[0]["from"] == "user"
                    and REFUSE.search(conv[1]["value"]) and not split_calls(conv[1]["value"])):
                n["oos"] += 1
                out.append({"id": f"toolace_{d_i}", "source": "toolace", "lang": "en", "apps": {"ext": "Tiện ích"},
                            "tools": tools, "history": [], "user": conv[0]["value"], "steps": [("oos",)]})
            continue
        if n["exec"] >= TARGET["exec"]:
            continue
        u = rng.choice(cands)
        history, k = [], 0
        while k < u:
            m = conv[k]
            calls = calls_of(m, names)
            if calls == []:  # call trong lịch sử không parse được: bỏ cả mẫu
                break
            if m["from"] == "user":
                history.append({"role": "user", "content": m["value"]})
            elif calls:
                nxt = conv[k + 1] if k + 1 < u and conv[k + 1]["from"] == "tool" else None
                history += history_turn(k, "", calls, results_of(nxt, len(calls)) if nxt else [{"ok": True}] * len(calls))
                k += 1 if nxt else 0
            elif calls is None and m["from"] == "assistant":
                history.append({"role": "assistant", "content": m["value"]})
            k += 1
        if k < u:
            continue
        steps, k = [], u + 1
        while k < len(conv) and (calls := calls_of(conv[k], names)):
            nxt = conv[k + 1] if k + 1 < len(conv) and conv[k + 1]["from"] == "tool" else None
            steps += [("call", c, a, r) for (c, a), r in zip(calls, results_of(nxt, len(calls)) if nxt else
                                                           [{"ok": True}] * len(calls))]
            k += 2 if nxt else 1
        n["exec"] += 1
        out.append({"id": f"toolace_{d_i}", "source": "toolace", "lang": "en", "apps": {"ext": "Tiện ích"},
                    "tools": tools, "history": history, "user": conv[u]["value"], "steps": steps})
    return out
