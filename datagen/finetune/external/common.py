"""Phần dùng chung cho các converter external: dựng system prompt, tool schema, và hội thoại cùng format build_sft.

Mỗi converter trả về các mẫu ở dạng trung gian:
    {"id", "source", "lang", "apps": {app_id: tên}, "tools": [openai tool], "history": [messages], "user": str,
     "steps": [("call", name, args, result) | ("ask", tool_name, param) | ("oos",)]}
rồi build_row() đổi thành dòng giống build_sft.py: {id, class, messages, tools, train_from, source, lang}.
"""
from __future__ import annotations

import json
import os
import random
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

FT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(FT))
from sft_format import ASK, BASELINE, DONE_TEXT, MAX_LIVE_ITEMS, OOS_TEXT  # noqa: E402

sys.path.insert(0, str(BASELINE))
from src.data import catalog_tools, load_catalog, read_jsonl  # noqa: E402
from src.prompt import SYSTEM, dumps, shorten, tool_schema  # noqa: E402

RAW = FT / "data" / "ext" / "raw"
MAX_CHARS = 24000  # khoảng 8K token: mẫu dài hơn thì bỏ, tool result quá dài không có ích

TYPE_MAP = {"str": "string", "string": "string", "int": "integer", "integer": "integer", "float": "number",
            "number": "number", "bool": "boolean", "boolean": "boolean", "list": "array", "array": "array",
            "dict": "object", "object": "object", "tuple": "array", "set": "array"}


class Zaic:
    """Lấy từ data ZAIC: schema của sys.ask_missing_info và các ngữ cảnh người dùng thật để ghép vào mẫu ngoài."""

    def __init__(self):
        root = os.environ.get("ZAIC_DATA_ROOT")
        if not root:
            sys.exit("Thiếu ZAIC_DATA_ROOT")
        self.ask_tool = tool_schema(catalog_tools(load_catalog(root, "train"))[ASK])
        self.contexts = [s["context"] for s in read_jsonl(BASELINE / "splits" / "train_sft.jsonl")]

    def context(self, rng: random.Random, apps: dict) -> dict:
        c = rng.choice(self.contexts)
        t = datetime(2026, 11, 1, 6) + timedelta(days=rng.randrange(90), minutes=10 * rng.randrange(96))
        return {"current_time": t.strftime("%Y-%m-%dT%H:%M:00+07:00"), "timezone": c.get("timezone"),
                "location": c.get("location"), "user_profile": c.get("user_profile"), "installed_apps": apps}


def snake(s: str) -> str:
    return re.sub(r"[^0-9a-zA-Z]+", "_", s).strip("_").lower() or "x"


def json_schema(params, required=None) -> dict:
    """Đổi schema kiểu xLAM/ToolACE ({"type": "dict", "properties": {...}} hoặc {tên: {type, description}})
    về JSON Schema OpenAI. Kiểu "str, optional" hay "List[int]" được rút về kiểu gốc."""
    params = params or {}
    if "properties" in params:
        props, req = params.get("properties") or {}, params.get("required") or required or []
    else:
        props, req = params, required or []
    out, opt = {}, []
    for k, v in props.items():
        v = dict(v) if isinstance(v, dict) else {"description": str(v)}
        raw = str(v.get("type", "string")).lower()
        if "optional" in raw:
            opt.append(k)
        base = re.split(r"[\[,\s]", raw.replace("typing.", ""))[0]
        v["type"] = TYPE_MAP.get(base, "string")
        if v["type"] == "array" and not isinstance(v.get("items"), dict):
            v.pop("items", None)
        v.pop("default", None) if v.get("default") in ("", None) else None
        out[k] = v
    req = [r for r in req if r in out and r not in opt] if isinstance(req, list) else []
    return {"type": "object", "properties": out, "required": req}


def fn(name: str, description: str, parameters: dict) -> dict:
    return {"type": "function", "function": {"name": name, "description": description or "", "parameters": parameters}}


REFUSE = re.compile(r"\b(unable|cannot|can't|can not|don't have (access|the ability)|not able|apologi[sz]e|sorry)\b", re.I)


def ext_tools(raw: list[dict], app: str = "ext") -> tuple[list[dict], dict]:
    """Tool kiểu xLAM/ToolACE -> (tool OpenAI tên app.snake_name, {tên gốc: tên mới})."""
    tools, names = [], {}
    for t in raw:
        if not isinstance(t, dict) or not t.get("name"):
            continue
        name = f"{app}.{snake(t['name'])}"
        if name in names.values():
            continue
        names[t["name"]] = name
        tools.append(fn(name, t.get("description", ""), json_schema(t.get("parameters"), t.get("required"))))
    return tools, names


def required_of(tool: dict) -> list[str]:
    return tool["function"]["parameters"].get("required") or []


def assistant_calls(calls: list[tuple[str, dict]], ids: list[str], text: str = "") -> dict:
    return {"role": "assistant", "content": text, "tool_calls": [
        {"id": i, "type": "function", "function": {"name": n, "arguments": dumps(a)}} for i, (n, a) in zip(ids, calls)]}


def tool_msg(cid: str, result) -> dict:
    return {"role": "tool", "tool_call_id": cid, "content": dumps(shorten(result, MAX_LIVE_ITEMS, filter_items=False))}


def history_turn(k: int, text: str, calls: list[tuple[str, dict]], results: list) -> list[dict]:
    """Một lượt assistant trong lịch sử, giống PromptBuilder.history: mọi call gom 1 message, kết quả theo sau."""
    ids = [f"h{k}_{j}" for j in range(len(calls))]
    if not calls:
        return [{"role": "assistant", "content": text}]
    return [assistant_calls(calls, ids, text), *[tool_msg(i, r) for i, r in zip(ids, results)]]


def iso_dates_ok(user: str, steps) -> bool:
    """Bỏ mẫu mà call chứa ngày ISO không có trong câu user: ngày đó tính từ "hôm nay" của bộ gốc,
    lệch với current_time giả lập, học vào sẽ sai cách tính ngày của ZAIC."""
    for s in steps:
        if s[0] == "call":
            for d in re.findall(r"\d{4}-\d{2}-\d{2}", json.dumps(s[2])):
                if d not in user:
                    return False
    return True


def build_row(m: dict, zaic: Zaic, rng: random.Random) -> dict | None:
    names = {t["function"]["name"] for t in m["tools"]}
    for s in m["steps"]:
        if s[0] == "call" and s[1] not in names:
            return None
        if s[0] == "ask" and (s[1] not in names or not s[2]):
            return None
    if not iso_dates_ok(m["user"], m["steps"]):
        return None
    props = {t["function"]["name"]: t["function"]["parameters"].get("properties") or {} for t in m["tools"]}
    for s in m["steps"]:  # bộ gốc đôi khi điền giá trị ngoài enum (Toucan: "python3"): học vào là học sai mã
        if s[0] == "call":
            for k, v in s[2].items():
                enum = (props[s[1]].get(k) or {}).get("enum") if isinstance(props[s[1]].get(k), dict) else None
                if enum and any(x not in enum for x in (v if isinstance(v, list) else [v])):
                    return None
    tools = [t for t in m["tools"] if t["function"]["name"] != ASK] + [zaic.ask_tool]
    messages = [{"role": "system", "content": SYSTEM + dumps(zaic.context(rng, m["apps"]))},
                *m["history"], {"role": "user", "content": m["user"]}]
    train_from = len(messages)
    cls = "exec"
    for j, s in enumerate(m["steps"]):
        cid = f"call_{j + 1}"
        if s[0] == "oos":
            messages.append({"role": "assistant", "content": OOS_TEXT})
            cls = "oos"
            break
        if s[0] == "ask":
            messages.append(assistant_calls([(ASK, {"tool_name": s[1], "params": [s[2]]})], [cid]))
            cls = "ask"
            break
        messages.append(assistant_calls([(s[1], s[2])], [cid]))
        messages.append(tool_msg(cid, s[3]))
    else:
        messages.append({"role": "assistant", "content": DONE_TEXT})
    row = {"id": m["id"], "class": cls, "messages": messages, "tools": tools, "train_from": train_from,
           "source": m["source"], "lang": m["lang"]}
    if len(json.dumps(row, ensure_ascii=False)) > MAX_CHARS:
        return None
    return row
