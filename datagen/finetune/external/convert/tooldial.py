"""ToolDial: hội thoại nhiều lượt, hệ thống hỏi dần tham số thiếu rồi gọi API. Dialogue là text có cấu trúc:
"User: ..." và "System:" kèm các dòng "- Action:", "- API documentations:", "- Call result:", "- Message:",
"- Dialogue State:" (giá trị là dict Python).
Mỗi hội thoại lấy tối đa 2 mẫu:
- ask: lần đầu hệ thống hỏi tham số (action request), hỏi tham số bắt buộc đầu tiên còn trống.
- exec: lượt user ngay trước các call, tham số lấy từ Dialogue State, kết quả lấy từ Call result.
Tool là các API có tài liệu trong hội thoại. Câu hỏi và trả lời của hệ thống ở lượt trước giữ làm lịch sử.
"""
from __future__ import annotations

import ast
import json
import re

from common import RAW, fn, history_turn, snake

TARGET = {"ask": 1800, "exec": 1200}
FIELD = re.compile(r"^- (Thought|Action|Retriever status|API documentations|Call result|Message|Dialogue State):",
                   re.M)


def lit(s):
    try:
        return ast.literal_eval(s.strip())
    except (ValueError, SyntaxError):
        return None


def parse(dialogue: str):
    """-> list các lượt: ("user", text) hoặc ("system", [substep {action, docs, result, message, state}])."""
    turns = []
    for part in re.split(r"^(?=User: |System:)", dialogue, flags=re.M):
        if part.startswith("User: "):
            turns.append(("user", part[6:].strip()))
        elif part.startswith("System:"):
            steps, cur = [], {}
            pieces = FIELD.split(part)
            for key, val in zip(pieces[1::2], pieces[2::2]):
                val = val.strip()
                if key == "Action":
                    cur = {"action": val, "state": cur.get("state")}
                    steps.append(cur)
                elif key == "API documentations":
                    cur["docs"] = lit(val)
                elif key == "Call result":
                    cur["result"] = lit(val)
                elif key == "Message":
                    cur["message"] = val
                elif key == "Dialogue State":
                    cur["state"] = lit(val)
                    if not steps:
                        steps.append(cur)
            turns.append(("system", steps))
    return turns


def tool_name(api: str) -> str:
    parts = api.split("|")
    app = snake(parts[1] if len(parts) > 1 else "ext")
    return f"{app}.{re.sub(r'_json$', '', snake(parts[-1]))}"


def tools_of(turns):
    tools, req = {}, {}
    for kind, steps in turns:
        for s in steps if kind == "system" else []:
            d = s.get("docs")
            if not isinstance(d, dict) or "api_name" not in d:
                continue
            name = tool_name(d["api_name"])
            r = [p["input_parameter_name"] for p in d.get("required_parameters") or []]
            o = [p["input_parameter_name"] for p in d.get("optional_parameters") or []]
            desc = {p["input_parameter_name"]: p.get("description", "")
                    for p in (d.get("required_parameters") or []) + (d.get("optional_parameters") or [])}
            tools[d["api_name"]] = fn(name, d.get("api_description", "").strip(), {
                "type": "object", "required": r,
                "properties": {p: {"type": "string", "description": desc[p]} for p in r + o}})
            req[d["api_name"]] = r
    return tools, req


def call_of(s, tools):
    st = (s.get("state") or {}).get("api_status")
    res = s.get("result")
    if not isinstance(st, dict) or st.get("api_name") not in tools:
        return None
    args = {k: v for g in ("required_parameters", "optional_parameters") for k, v in (st.get(g) or {}).items()
            if v not in ("", None)}
    out = res.get("result", res) if isinstance(res, dict) else res
    out = out.get("response", out) if isinstance(out, dict) else out
    return tools[st["api_name"]]["function"]["name"], args, out if isinstance(out, dict) else {"ok": True, "result": out}


def convert(rng):
    dialogues = []
    for f in ("train_dialogue.json", "val_dialogue.json"):
        p = RAW / "tooldial" / f
        if p.exists():
            dialogues += json.load(open(p, encoding="utf-8"))
    rng.shuffle(dialogues)
    out, n = [], dict.fromkeys(TARGET, 0)
    for d_i, d in enumerate(dialogues):
        turns = parse(d["dialogue"])
        tools, req = tools_of(turns)
        if not tools:
            continue
        apps = {t["function"]["name"].split(".")[0]: api.split("|")[1] if "|" in api else "ext"
                for api, t in tools.items()}
        history, last_user, done = [], None, set()
        for k, (kind, steps) in enumerate(turns):
            if kind == "user":
                if last_user is not None:  # 2 lượt user liền nhau: lượt trước vào lịch sử
                    history.append({"role": "user", "content": last_user})
                last_user = steps
                continue
            if last_user is None:
                continue
            calls = [c for s in steps if s.get("action") == "call" and (c := call_of(s, tools))]
            asks = [s for s in steps if s.get("action") == "request"]
            base = {"source": "tooldial", "lang": "en", "apps": apps, "tools": list(tools.values()),
                    "history": list(history), "user": last_user}
            if asks and "ask" not in done and n["ask"] < TARGET["ask"]:
                st = (asks[0].get("state") or {}).get("api_status")
                api = st.get("api_name") if isinstance(st, dict) else None
                empty = [p for p, v in (st.get("required_parameters") or {}).items() if v in ("", None)] if api else []
                missing = [p for p in req.get(api, []) if p in empty]
                if missing:
                    done.add("ask")
                    n["ask"] += 1
                    out.append({**base, "id": f"tooldial_{d_i}_ask",
                                "steps": [("ask", tools[api]["function"]["name"], missing[0])]})
            if calls and "exec" not in done and n["exec"] < TARGET["exec"]:
                done.add("exec")
                n["exec"] += 1
                out.append({**base, "id": f"tooldial_{d_i}_exec", "steps": [("call", *c) for c in calls]})
            msg = " ".join(s.get("message", "") for s in steps if s.get("message")).strip()
            history.append({"role": "user", "content": last_user})
            history += history_turn(k, msg, [(c[0], c[1]) for c in calls], [c[2] for c in calls])
            last_user = None
        if all(n[t] >= TARGET[t] for t in TARGET):
            break
    return out
