"""Ép kiểu tham số theo JSON Schema của tool (spec 5.4). Chỉ đổi dạng, không đổi giá trị ngữ nghĩa."""
from __future__ import annotations

import json
import re
import unicodedata

EMPTY = (None, "", [], {})
_INT = re.compile(r"^[+-]?\d{1,3}([.,]\d{3})+$|^[+-]?\d+$")
_NUM = re.compile(r"^[+-]?\d+([.,]\d+)?$")
_DT = re.compile(r"^(\d{4}-\d{2}-\d{2})[T ](\d{1,2}):(\d{2})(?::(\d{2}))?(\.\d+)?(Z|[+-]\d{2}:?\d{2})?$")
_TIME = re.compile(r"^(\d{1,2}):(\d{2})(?::\d{2})?$")
BOOLS = {"true": True, "yes": True, "1": True, "false": False, "no": False, "0": False}


def _fold(s: str) -> str:
    s = unicodedata.normalize("NFD", str(s).lower().strip()).replace("đ", "d")
    return "".join(ch for ch in s if unicodedata.category(ch) != "Mn")


def _datetime(v: str) -> str:
    m = _DT.match(v.strip())
    if not m:
        return v
    off = m[6] or "+07:00"
    if off == "Z":
        off = "+00:00"
    elif ":" not in off:
        off = off[:3] + ":" + off[3:]
    return f"{m[1]}T{int(m[2]):02d}:{m[3]}:{m[4] or '00'}{off}"


def coerce_value(v, p: dict):
    t = p.get("type")
    if t == "integer":
        if isinstance(v, str) and _INT.match(v.strip()):
            return int(re.sub(r"[.,]", "", v.strip()))
        if isinstance(v, float) and v.is_integer():
            return int(v)
    elif t == "number":
        if isinstance(v, str) and _NUM.match(v.strip()):
            x = float(v.strip().replace(",", "."))
            return int(x) if x.is_integer() else x
    elif t == "boolean":
        if isinstance(v, str) and v.strip().lower() in BOOLS:
            return BOOLS[v.strip().lower()]
    elif t == "array":
        if isinstance(v, str):
            try:
                x = json.loads(v)
                v = x if isinstance(x, list) else [x]
            except ValueError:
                v = [s.strip() for s in v.split(",") if s.strip()]
        elif not isinstance(v, list):
            v = [v]
        if isinstance(p.get("items"), dict):
            v = [coerce_value(x, p["items"]) for x in v]
    elif t == "string":
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            v = str(v)
    if p.get("enum") and v not in p["enum"]:
        hit = [e for e in p["enum"] if isinstance(e, str) and isinstance(v, str) and _fold(e) == _fold(v)]
        if hit:
            v = hit[0]
    fmt = p.get("format")
    if isinstance(v, str):
        if fmt == "date-time":
            v = _datetime(v)
        elif fmt == "date" and re.match(r"^\d{4}-\d{2}-\d{2}[T ]", v):
            v = v[:10]
        elif fmt == "time":
            m = _TIME.match(v.strip())
            if m:
                v = f"{int(m[1]):02d}:{m[2]}"
    return v


def coerce_args(args: dict, spec: dict) -> dict:
    """Bỏ tham số lạ và giá trị rỗng, ép kiểu từng tham số theo `parameters.properties` của tool."""
    props = ((spec or {}).get("parameters") or {}).get("properties")
    if not isinstance(args, dict):
        return {}
    out = {}
    for k, v in args.items():
        if props is not None and k not in props:
            continue
        if v in EMPTY:
            continue
        out[k] = coerce_value(v, (props or {}).get(k) or {})
    return out


def repair(args: dict, error: str, spec: dict) -> dict:
    """Sửa một lần sau khi validate lỗi: ép kiểu lại, rồi bỏ tham số *không bắt buộc* bị báo sai."""
    params = (spec or {}).get("parameters") or {}
    required = set(params.get("required") or []) | {k for g in params.get("x-one-of") or [] for k in g}
    out = coerce_args(args, spec)
    if error and error.startswith("sai tham số"):
        bad = {m for m in re.findall(r"(\w+)(?:\[\])? phải", error)}
        out = {k: v for k, v in out.items() if k not in bad or k in required}
    return out
