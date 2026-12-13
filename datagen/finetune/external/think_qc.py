"""QC think đã gắn (think_label.py): đánh dấu lượt nghi sai để đọc tay, áp quyết định sửa.

    python -X utf8 external/think_qc.py flag data/distill/think/distill_full_think.jsonl ... > flags.jsonl
    python -X utf8 external/think_qc.py apply --decisions qc_think.json data/distill/think/*_think.jsonl

Cờ:
  off_call   think không nhắc tới tool của nhãn (tên, app) lẫn giá trị tham số nào: hay gặp khi thầy gọi song song,
             think bàn việc khác còn lượt này là call khác trong nhóm.
  id_clash   think nhắc ID cùng loại với ID trong nhãn nhưng không nhắc ID của nhãn.
  ask_clash  think chốt hỏi lại mà nhãn không hỏi, hoặc nhãn hỏi mà think không nhắc hỏi/thiếu.
  markup     có thẻ <tool_call>, <function, <think>, </think>.
  script     có chữ Hán/Nhật/Hàn.
  long       dài hơn 2000 ký tự (đọc thấy hầu hết là lật qua lật lại).
  meta       đoán ý đề/bài chấm, hoặc tự nhận lượt trước bịa.
decisions: {"<id hàng>#<chỉ số message>": "drop" | "<think mới>"}; drop = bỏ think lượt đó (lượt thành think rỗng).
"""
from __future__ import annotations

import json
import re
import sys

ASK = "sys.ask_missing_info"
ID = re.compile(r"\b([a-z]+(?:_[a-z]+)*)_(\d[\w]*)\b")
META = re.compile(r"\b(benchmark|the eval|evaluat\w+|the test|test (?:case|intends|expects|wants)|grader|"
                  r"fabricat\w+|hallucinat\w+|I (?:said|claimed|told) .{0,40}earlier)\b", re.I)
CJK = re.compile(r"[぀-ヿ㐀-鿿가-힯]")


def label_of(m):
    tc = m.get("tool_calls")
    if not tc:
        return None, {}
    f = tc[0]["function"]
    return f["name"], (json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]) or {}


def values(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from values(v)
    elif isinstance(x, list):
        for v in x:
            yield from values(v)
    elif x is not None and not isinstance(x, bool):
        yield str(x)


def flags(think: str, m: dict) -> list[str]:
    name, args = label_of(m)
    t, out = think.casefold(), []
    if name:
        app, fn = name.split(".", 1)
        keys = {name, fn, fn.replace("_", " "), app, app.replace("_", " ")}
        vals = {v.casefold() for v in values(args) if 2 <= len(v) <= 40}
        if not any(k.casefold() in t for k in keys) and not any(v in t for v in vals):
            out.append("off_call")
        lab_ids = {(p, p + "_" + s) for p, s in ID.findall(" ".join(values(args)))}
        th_ids = {(p, p + "_" + s) for p, s in ID.findall(think)}
        for p, full in lab_ids:
            same = {f for q, f in th_ids if q == p}
            if same and full not in same:
                out.append("id_clash")
                break
    tail = t[-250:]
    asks = "ask" in tail or "missing" in tail or "hỏi" in tail
    if name == ASK and not ("ask" in t or "missing" in t or "hỏi" in t or "clarif" in t):
        out.append("ask_clash")
    if name and name != ASK and re.search(r"\b(need to|should|must|so|let's|then) ask\b|ask_missing_info", tail):
        out.append("ask_clash")
    if any(x in think for x in ("<tool_call>", "<function", "<think>", "</think>")):
        out.append("markup")
    if CJK.search(think):
        out.append("script")
    if len(think) > 2000:
        out.append("long")
    if META.search(think):
        out.append("meta")
    return out


def cmd_flag(paths):
    from collections import Counter
    c, n = Counter(), 0
    for p in paths:
        for l in open(p, encoding="utf-8"):
            r = json.loads(l)
            for k, m in enumerate(r["messages"]):
                if not m.get("reasoning_content"):
                    continue
                n += 1
                f = flags(m["reasoning_content"], m)
                c.update(f)
                if f:
                    name, args = label_of(m)
                    print(json.dumps({"key": f"{r['id']}#{k}", "flags": f, "label": [name, args] if name else m["content"],
                                      "think": m["reasoning_content"]}, ensure_ascii=False))
    print(f"{n} lượt think, cờ: {dict(c)}", file=sys.stderr)


def cmd_apply(dec_path, paths):
    dec = json.load(open(dec_path, encoding="utf-8"))
    used = set()
    for p in paths:
        rows = [json.loads(l) for l in open(p, encoding="utf-8")]
        for r in rows:
            for k, m in enumerate(r["messages"]):
                d = dec.get(f"{r['id']}#{k}")
                if d is None:
                    continue
                used.add(f"{r['id']}#{k}")
                if d == "drop":
                    m.pop("reasoning_content", None)
                else:
                    m["reasoning_content"] = d
                r.setdefault("think_qc", []).append(k)
        with open(p, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    missing = set(dec) - used
    assert not missing, f"khoá không có trong data: {sorted(missing)[:5]}"
    print(f"áp {len(used)} quyết định")


if __name__ == "__main__":
    if sys.argv[1] == "flag":
        cmd_flag(sys.argv[2:])
    else:
        cmd_apply(sys.argv[3], sys.argv[4:])
