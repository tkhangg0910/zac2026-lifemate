"""xLAM-60k qua bản của 5CD-AI: mỗi dòng có cả câu và tool tiếng Anh gốc lẫn bản dịch Google tiếng Việt.
- xlam_vi: câu và tool tiếng Việt. Tham số vẫn là chữ gốc, nên chỉ giữ mẫu mà mọi giá trị chuỗi
  đều có trong câu tiếng Việt, để model không học bịa giá trị.
- xlam_en: câu và tool tiếng Anh gốc, dòng khác với xlam_vi.
- irrelevance: lấy mẫu tiếng Việt, gỡ mọi tool được gọi khỏi danh sách, nhãn thành từ chối.
Bộ gốc chỉ có call, không có kết quả, nên kết quả mỗi call là {"ok": true}.
"""
from __future__ import annotations

import json

from common import RAW, ext_tools

TARGET = {"xlam_vi": 6000, "xlam_en": 2000, "irrelevance": 700}


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, list):
        for x in v:
            yield from strings(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)


def grounded(args: dict, query: str) -> bool:
    q = query.lower()
    return all(s.lower() in q for s in strings(args) if len(s) >= 2)


def make(x, lang, query, tools_raw):
    tools, names = ext_tools(json.loads(tools_raw))
    calls = json.loads(x["answers"])
    if not calls or any(c["name"] not in names for c in calls):
        return None, tools, calls
    if not all(grounded(c.get("arguments") or {}, query) for c in calls):
        return None, tools, calls
    steps = [("call", names[c["name"]], c.get("arguments") or {}, {"ok": True}) for c in calls]
    return {"apps": {"ext": "Tiện ích"}, "tools": tools, "history": [], "user": query, "steps": steps, "lang": lang}, \
        tools, calls


def convert(rng):
    rows = json.load(open(RAW / "xlam_vi" / "xlam_vi.json", encoding="utf-8"))
    rng.shuffle(rows)
    out, n = [], dict.fromkeys(TARGET, 0)
    for x in rows:
        if n["xlam_en"] < TARGET["xlam_en"] and rng.random() < 0.25:
            m, _, _ = make(x, "en", x["query_en"], x["tools_en"])
            if m:
                n["xlam_en"] += 1
                out.append({**m, "id": f"xlam_en_{x['id']}", "source": "xlam_en"})
            continue
        m, tools, calls = make(x, "vi", x["query_vi"], x["tools_vi"])
        if not m:
            continue
        if n["irrelevance"] < TARGET["irrelevance"] and rng.random() < 0.2:
            called = {s[1] for s in m["steps"]}
            rest = [t for t in tools if t["function"]["name"] not in called]
            if rest:
                n["irrelevance"] += 1
                out.append({**m, "id": f"irrelevance_{x['id']}", "source": "irrelevance", "tools": rest,
                            "steps": [("oos",)]})
            continue
        if n["xlam_vi"] < TARGET["xlam_vi"]:
            n["xlam_vi"] += 1
            out.append({**m, "id": f"xlam_vi_{x['id']}", "source": "xlam_vi"})
        if all(n[k] >= TARGET[k] for k in TARGET):
            break
    return out
