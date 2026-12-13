"""Glaive function calling v2: system liệt kê function dạng JSON, chat là chuỗi "USER: / ASSISTANT: / FUNCTION RESPONSE:".
Call viết '<functioncall> {"name": "x", "arguments": \'{"a": 1}\'}', arguments thường là chuỗi JSON trong nháy đơn.

Mỗi hội thoại lấy 1 mẫu, như toolace:
- exec: một lượt user mà assistant gọi function ngay sau đó, các lượt trước làm lịch sử.
- oos: lượt user đầu mà assistant từ chối (có function nhưng không làm được việc user hỏi). Glaive chỉ có khoảng
  210 câu từ chối khác nhau, phần lớn là đặt vé máy bay và gọi pizza, nên thực tế được khoảng 200.
Bỏ hội thoại không có function. Câu user trùng nhau (Glaive lặp nhiều) chỉ giữ 1.
"""
from __future__ import annotations

import json
import re

from common import RAW, REFUSE, ext_tools, history_turn

TARGET = {"exec": 1500, "oos": 300}
TURN = re.compile(r"(USER|ASSISTANT|FUNCTION RESPONSE):\s*")


def functions_of(system: str) -> list[dict]:
    """Các object JSON nối tiếp nhau sau dấu "-" của câu system."""
    i, out, dec = system.find("{"), [], json.JSONDecoder()
    while 0 <= i < len(system):
        try:
            obj, end = dec.raw_decode(system, i)
        except json.JSONDecodeError:
            break
        if isinstance(obj, dict):
            out.append(obj)
        i = system.find("{", end)
    return out


def turns_of(chat: str) -> list[tuple[str, str]]:
    parts = TURN.split(chat)
    return [(parts[k], parts[k + 1].replace("<|endoftext|>", "").strip()) for k in range(1, len(parts) - 1, 2)]


def call_of(text: str):
    """'<functioncall> {...}' -> (name, args) | None nếu không phải call | False nếu call hỏng."""
    if not text.startswith("<functioncall>"):
        return None
    m = re.search(r'"name"\s*:\s*"([^"]+)"', text)
    a = re.search(r'"arguments"\s*:\s*(\'(.*)\'|(\{.*\}))\s*\}\s*$', text, re.S)
    if not m:
        return False
    try:
        args = json.loads(a.group(2) if a and a.group(2) is not None else a.group(3)) if a else {}
    except json.JSONDecodeError:
        return False
    return (m.group(1), args) if isinstance(args, dict) else False


def result_of(text: str):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return {"ok": True, "result": text[:1500]}


def norm(s: str) -> str:
    return re.sub(r"\W+", " ", s.lower()).strip()


def convert(rng):
    data = json.load(open(RAW / "glaive" / "data.json", encoding="utf-8"))
    order = list(range(len(data)))
    rng.shuffle(order)
    out, n, seen = [], dict.fromkeys(TARGET, 0), set()
    for d_i in order:
        if all(n[k] >= TARGET[k] for k in TARGET):
            break
        tools, names = ext_tools(functions_of(data[d_i]["system"]))
        conv = turns_of(data[d_i]["chat"])
        if not tools or len(conv) < 2 or conv[0][0] != "USER":
            continue
        calls = [call_of(t) if r == "ASSISTANT" else None for r, t in conv]
        if False in calls or any(c and c[0] not in names for c in calls):
            continue
        cands = [u for u in range(len(conv) - 1) if conv[u][0] == "USER" and calls[u + 1]]
        if not cands:
            if (n["oos"] < TARGET["oos"] and conv[1][0] == "ASSISTANT" and REFUSE.search(conv[1][1])
                    and norm(conv[0][1]) not in seen):
                seen.add(norm(conv[0][1]))
                n["oos"] += 1
                out.append({"id": f"glaive_{d_i}", "source": "glaive", "lang": "en", "apps": {"ext": "Tiện ích"},
                            "tools": tools, "history": [], "user": conv[0][1], "steps": [("oos",)]})
            continue
        u = rng.choice(cands)
        if n["exec"] >= TARGET["exec"] or norm(conv[u][1]) in seen:
            continue
        history, k = [], 0
        while k < u:
            role, text = conv[k]
            if role == "USER":
                history.append({"role": "user", "content": text})
            elif calls[k]:
                res = conv[k + 1] if k + 1 < u and conv[k + 1][0] == "FUNCTION RESPONSE" else None
                history += history_turn(k, "", [(names[calls[k][0]], calls[k][1])],
                                        [result_of(res[1]) if res else {"ok": True}])
                k += 1 if res else 0
            elif role == "ASSISTANT":
                history.append({"role": "assistant", "content": text})
            k += 1
        name, args = calls[u + 1]
        res = conv[u + 2][1] if u + 2 < len(conv) and conv[u + 2][0] == "FUNCTION RESPONSE" else None
        seen.add(norm(conv[u][1]))
        n["exec"] += 1
        out.append({"id": f"glaive_{d_i}", "source": "glaive", "lang": "en", "apps": {"ext": "Tiện ích"},
                    "tools": tools, "history": history, "user": conv[u][1],
                    "steps": [("call", names[name], args, result_of(res) if res else {"ok": True})]})
    return out
