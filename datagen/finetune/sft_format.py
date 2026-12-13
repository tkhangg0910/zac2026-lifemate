"""Dựng hội thoại SFT từ một mẫu train và tokenize kèm mask chỉ học phần trả lời của assistant.

Prompt dựng bằng chính PromptBuilder của baseline (import, không sửa) để lúc train và lúc chạy giống hệt nhau.
Mỗi call gold là một lượt assistant riêng, theo sau là kết quả tool (rút gọn như agent làm lúc chạy).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

BASELINE = Path(__file__).resolve().parent.parent / "baseline"
sys.path.insert(0, str(BASELINE))

from src.prompt import PromptBuilder, dumps, shorten  # noqa: E402

ASK = "sys.ask_missing_info"
MAX_LIVE_ITEMS = 20          # giống Agent.max_live_items
DONE_TEXT = "Dạ, em đã làm xong."
OOS_TEXT = "Dạ, việc này em không thực hiện ạ."


def build_conversation(sample: dict, catalog: dict, transcript: str, history_texts: dict | None = None,
                       date_table: bool = False):
    """-> (messages, tools, train_from). Lượt từ chỉ số train_from trở đi là phần model phải sinh.
    date_table: bảng ngày trong context, phải khớp prompt.date_table của config chấm."""
    s = json.loads(json.dumps(sample))  # không sửa mẫu gốc
    for i, turn in enumerate(s.get("history") or []):
        if turn["role"] == "user":
            key = f"{s['id']}#{i}"
            turn["asr_text"] = (history_texts or {}).get(key) or turn.get("audio_text")
    messages, tools = PromptBuilder(history_mode="asr", date_table=date_table).build(s, catalog, [transcript])
    train_from = len(messages)
    calls = s["label"]["tool_calls"]
    results = s["label"].get("tool_results") or []
    if not calls:
        messages.append({"role": "assistant", "content": OOS_TEXT})
        return messages, tools, train_from
    for j, call in enumerate(calls):
        cid = f"call_{j + 1}"
        messages.append({"role": "assistant", "content": "", "tool_calls": [{
            "id": cid, "type": "function",
            "function": {"name": call["name"], "arguments": dumps(call.get("arguments") or {})}}]})
        if call["name"] == ASK:  # agent dừng ngay sau ask: không có kết quả, không có câu chốt
            return messages, tools, train_from
        res = results[j] if j < len(results) else {"ok": True}
        messages.append({"role": "tool", "tool_call_id": cid,
                         "content": dumps(shorten(res, MAX_LIVE_ITEMS, filter_items=False))})
    messages.append({"role": "assistant", "content": DONE_TEXT})
    return messages, tools, train_from


ASSISTANT_HEAD = "<|im_start|>assistant\n"


EMPTY_THINK = "<think>\n\n</think>\n\n"  # Qwen3.5 tắt thinking: template chèn sẵn, lúc chạy nằm trong prompt
THINK_OPEN = "<think>\n"  # Qwen3.5 bật thinking: generation prompt dừng ở đây


def dict_arguments(messages: list[dict]) -> list[dict]:
    """Template kiểu <function=...> (Qwen3.5) chỉ in arguments dạng dict, chuỗi JSON thì mất hết tham số.
    vLLM cũng parse arguments thành dict trước khi render, nên lúc train làm giống."""
    out = []
    for m in messages:
        if m.get("tool_calls"):
            m = {**m, "tool_calls": [{**c, "function": {**c["function"], "arguments": json.loads(
                c["function"]["arguments"] or "{}") if isinstance(c["function"]["arguments"], str)
                else c["function"]["arguments"]}} for c in m["tool_calls"]]}
        out.append(m)
    return out


def tokenize_with_mask(tokenizer, messages: list[dict], tools: list[dict], train_from: int):
    """-> (input_ids, labels). labels = -100 trừ các lượt assistant từ train_from trở đi (kể cả <|im_end|>).
    Khối think rỗng của Qwen3.5 không học: lúc chạy với enable_thinking=False nó đã nằm sẵn trong prompt.
    Hàng có reasoning_content (external/think_label.py) học cả think: lúc chạy enable_thinking=True prompt chỉ có THINK_OPEN,
    model sinh phần nghĩ (có thể rỗng) rồi `</think>`."""
    think = any(m.get("reasoning_content") for m in messages[train_from:])
    if "<function=" in (tokenizer.chat_template or ""):
        messages = dict_arguments(messages)
    render = lambda msgs: tokenizer.apply_chat_template(msgs, tools=tools, tokenize=False)  # noqa: E731
    spans = []
    prev = render(messages[:train_from])
    for k in range(train_from, len(messages)):
        cur = render(messages[:k + 1])
        assert cur.startswith(prev), "chat template không ổn định theo tiền tố"
        if messages[k]["role"] == "assistant":
            assert cur[len(prev):].startswith(ASSISTANT_HEAD) and cur.endswith("\n")
            start = len(prev) + len(ASSISTANT_HEAD)
            if think:
                assert cur.startswith(THINK_OPEN, start)
                start += len(THINK_OPEN)
            elif cur.startswith(EMPTY_THINK, start):
                start += len(EMPTY_THINK)
            spans.append((start, len(cur) - 1))
        prev = cur
    if think:
        # tokenize từng đoạn, cắt tại ranh giới mask: như lúc chạy (prompt dừng ở `<think>\n`, model tự sinh phần sau).
        # Tokenize cả chuỗi thì `<think>\n\n</think>` gộp `\n\n` thành 1 token vắt qua ranh giới.
        ids, labels, pos = [], [], 0
        for a, b in spans:
            for seg, learn in ((prev[pos:a], False), (prev[a:b], True)):
                t = tokenizer(seg, add_special_tokens=False)["input_ids"] if seg else []
                ids += t
                labels += t if learn else [-100] * len(t)
            pos = b
        t = tokenizer(prev[pos:], add_special_tokens=False)["input_ids"] if prev[pos:] else []
        return ids + t, labels + [-100] * len(t)
    enc = tokenizer(prev, add_special_tokens=False, return_offsets_mapping=True)
    labels = [tid if any(a <= st < b for a, b in spans) else -100
              for tid, (st, _) in zip(enc["input_ids"], enc["offset_mapping"])]
    return enc["input_ids"], labels
