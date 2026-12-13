"""Dựng messages + tools theo OpenAI chat cho một mẫu (spec 5.2)."""
from __future__ import annotations

import datetime as dt
import json

from src.data import catalog_tools
from src.normaliser import dedup_code_reading

SYSTEM = """Bạn là trợ lý giọng nói. Người dùng nói tiếng Việt; bạn hoàn thành yêu cầu bằng cách gọi tool.
Quy tắc:
1. Chỉ gọi tool có trong danh sách. Không bịa ID; ID (device_id, contact_id, event_id, bill_id...) phải lấy từ kết quả tool đọc.
2. Thiếu tham số bắt buộc mà không suy ra được, hoặc có nhiều liên hệ cùng tên: gọi sys.ask_missing_info với tool_name và đúng một tham số thiếu, sau khi đã làm xong các việc khác.
3. Nếu không app nào làm được, hoặc người dùng rút lại yêu cầu, hoặc điều kiện họ nêu đã biết là không xảy ra: không gọi tool, trả lời ngắn.
4. Số tiền là số nguyên VND. Thời điểm dạng YYYY-MM-DDTHH:MM:SS+07:00, tính từ current_time trong Ngữ cảnh (không dùng ngày hệ thống). Ngày dạng YYYY-MM-DD.
5. "nhà" là home_address, "công ty" là work_address trong hồ sơ.
6. Câu có điều kiện ("nếu... thì..., không thì..."): gọi tool đọc để kiểm tra điều kiện trước. Chỉ đọc và ghi cho nhánh thật sự được thực hiện; không tra cứu trước (danh bạ, số dư...) cho nhánh không chạy.
7. Chỉ truyền tham số bắt buộc và tham số người dùng nói rõ; không tự thêm tham số tuỳ chọn (repeat, label, note, type, khoảng ngày lọc...). Nội dung tin nhắn, nhắc việc, ghi chú: ngắn, giữ đúng ý người dùng nói, không thêm lời chào.
8. Xong việc thì trả lời một câu ngắn, không gọi thêm tool.

Ngữ cảnh: """

ASK = "sys.ask_missing_info"
HISTORY_PLACEHOLDER = "[lượt nói trước, không có transcript]"
KEEP_TOP = {"ok", "done", "message", "error"}
KEEP_ITEM = {"id", "name", "title", "time", "start", "end", "phone", "amount", "balance", "status", "room", "type",
             "power"}


def shorten(result, max_items: int, filter_items: bool = True):
    """Rút gọn kết quả tool: list giữ tối đa max_items phần tử; với filter_items, phần tử dict chỉ giữ KEEP_ITEM
    (giữ nguyên nếu lọc xong rỗng). Khoá scalar ở mức trên cùng được giữ hết."""
    if not isinstance(result, dict):
        return result
    out = {}
    for k, v in result.items():
        if isinstance(v, list):
            items = v[:max_items]
            if filter_items:
                items = [({a: b for a, b in x.items() if a in KEEP_ITEM} or x) if isinstance(x, dict) else x
                         for x in items]
            out[k] = items
            if len(v) > max_items:
                out[f"{k}_total"] = len(v)
        elif isinstance(v, dict) and k not in KEEP_TOP:
            out[k] = shorten(v, max_items, filter_items)
        else:
            out[k] = v
    return out


def tool_schema(spec: dict) -> dict:
    return {"type": "function", "function": {
        "name": spec["name"], "description": f"{spec.get('description', '')} [{spec.get('kind', '')}]",
        "parameters": spec.get("parameters") or {"type": "object", "properties": {}}}}


def dumps(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


WEEKDAYS = ["thứ hai", "thứ ba", "thứ tư", "thứ năm", "thứ sáu", "thứ bảy", "chủ nhật"]
WEEKS = {-1: "tuần trước", 0: "tuần này", 1: "tuần sau", 2: "2 tuần sau"}
NEAR = {-1: "hôm qua", 0: "hôm nay", 1: "ngày mai", 2: "ngày kia"}


def date_table(current_time: str, before: int = 7, after: int = 13) -> dict:
    """{"2026-10-06": "thứ ba, tuần sau"}: model khỏi tự tính thứ -> ngày. Tuần bắt đầu từ thứ hai, như gold."""
    today = dt.datetime.fromisoformat(current_time).date()
    monday = today - dt.timedelta(days=today.weekday())
    out = {}
    for k in range(-before, after + 1):
        d = today + dt.timedelta(days=k)
        tags = [WEEKDAYS[d.weekday()], WEEKS.get((d - monday).days // 7, "")] + ([NEAR[k]] if k in NEAR else [])
        out[d.isoformat()] = ", ".join(t for t in tags if t)
    return out


class PromptBuilder:
    def __init__(self, history_mode: str = "public", max_result_items: int = 10, date_table: bool = False,
                 dedup_codes: bool = False, **_):
        """date_table: thêm bảng ngày quanh current_time vào context (mặc định tắt, như lúc train).
        dedup_codes: bỏ phần đọc lặp sau mã trong lời user (lỗi splice ASR, normaliser.dedup_code_reading)."""
        self.history_mode, self.max_result_items, self.date_table = history_mode, max_result_items, date_table
        self.dedup = dedup_code_reading if dedup_codes else (lambda t: t)

    def context(self, sample: dict, catalog: dict) -> dict:
        names = {a["id"]: a.get("name_vi", a["id"]) for a in catalog["apps"]}
        ctx = sample["context"]
        out = {"current_time": ctx["current_time"], "timezone": ctx.get("timezone"), "location": ctx.get("location"),
               "user_profile": ctx.get("user_profile"),
               "installed_apps": {a: names.get(a, a) for a in ctx["installed_apps"]}}
        if self.date_table:
            out["dates"] = date_table(ctx["current_time"])
        return out

    def tools(self, sample: dict, catalog: dict) -> list[dict]:
        specs = catalog_tools(catalog)
        names = [t for a in sample["context"]["installed_apps"].values() for t in a.get("tools", [])]
        if ASK not in names:
            names.append(ASK)
        return [tool_schema(specs[n]) for n in names if n in specs]

    def history(self, sample: dict, history_mode: str) -> list[dict]:
        msgs = []
        for i, turn in enumerate(sample.get("history") or []):
            if turn["role"] == "user":
                # public: placeholder; train_text: transcript gold (chỉ train); asr: transcript ASR của audio lượt đó
                # (src.main.attach_history_text gán turn["asr_text"]), thiếu thì placeholder
                text = {"train_text": turn.get("audio_text"), "asr": turn.get("asr_text")}.get(history_mode)
                msgs.append({"role": "user", "content": self.dedup(text) if text else HISTORY_PLACEHOLDER})
                continue
            calls = turn.get("tool_calls") or []
            m = {"role": "assistant", "content": turn.get("text") or ""}
            if calls:
                m["tool_calls"] = [{"id": f"h{i}_{j}", "type": "function",
                                    "function": {"name": c["name"], "arguments": dumps(c.get("arguments") or {})}}
                                   for j, c in enumerate(calls)]
            msgs.append(m)
            for j, r in enumerate((turn.get("tool_results") or [])[:len(calls)]):
                msgs.append({"role": "tool", "tool_call_id": f"h{i}_{j}",
                             "content": dumps(shorten(r, self.max_result_items))})
        return msgs

    def build(self, sample: dict, catalog: dict, hyps: list[str], history_mode: str | None = None):
        """-> (messages theo OpenAI chat, tools theo OpenAI function schema)"""
        history_mode = history_mode or self.history_mode
        last = self.dedup(hyps[0]) if hyps else ""
        if len(hyps) > 1:
            last += "\nCác cách nghe khác: " + " | ".join(hyps[1:])
        messages = [{"role": "system", "content": SYSTEM + dumps(self.context(sample, catalog))},
                    *self.history(sample, history_mode), {"role": "user", "content": last}]
        return messages, self.tools(sample, catalog)
