"""Claude QC: ghi qc_fixes.json (c4_final.py đọc). Luật chung + sửa tay sau khi đọc mẫu.

    python -X utf8 finetune/data/distill/c4/qc_fix.py distill_p.jsonl distill_a.jsonl distill_b.jsonl

Luật translator: simulator trả nguyên văn khi câu không có trong từ điển nên DeepSeek hay gọi lại translate lần 2 kèm
from_lang="vi". Gold chỉ cần 1 call: bỏ call translate trùng text, bỏ from_lang (người dùng không nói ngôn ngữ nguồn).
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ASK = "sys.ask_missing_info"
MANUAL_DROP = {
    "public_c4_0033": "câu lạ ('dịch thêm bản nữa'), hỏi to_lang vô lý",
}
MANUAL = {
    # yêu cầu đặt lịch làm được nhưng thầy hỏi lại translate trước khi làm: thêm call ghi trước ask
    "public_c4_0605": (lambda calls: [{"name": "calendar.create_event",
                                       "arguments": {"title": "Gọi cô giáo", "start": "2026-09-26T09:00:00+07:00"}}] + calls,
                       "thiếu calendar.create_event trước ask"),
    # đọc thừa sms.read_recent, phone.recent_calls để dò số Lê Minh
    "public_c4_0947": (lambda calls: [c for c in calls if c["name"] not in ("sms.read_recent", "phone.recent_calls")],
                       "bỏ 2 call đọc thừa"),
    # lượt 1 chỉ thêm vào giỏ; lượt 2 user chỉ chọn loại gạo, không bảo đặt hàng
    "public_c4_0751_t2": (lambda calls: [c for c in calls if c["name"] != "grocery.checkout"], "bỏ checkout tự ý"),
    "public_c4_0877_t2": (lambda calls: [c for c in calls if c["name"] != "recipes.get"], "bỏ recipes.get đọc thừa"),
}


def translator_rule(calls):
    out, seen = [], set()
    for c in calls:
        if c["name"] == "translator.translate":
            a = {k: v for k, v in c["arguments"].items() if k != "from_lang"}
            key = (a.get("text"), a.get("to_lang"))
            if key in seen:
                continue
            seen.add(key)
            c = {**c, "arguments": a}
        out.append(c)
    return out


def main():
    p = HERE / "qc_fixes.json"
    fixes = json.load(open(p, encoding="utf-8")) if p.exists() else {}
    for f in sys.argv[1:]:
        for s in map(json.loads, open(HERE / f, encoding="utf-8")):
            rid, calls = s["distill"]["base_id"], s["label"]["tool_calls"]
            if rid in MANUAL_DROP:
                fixes[rid] = "drop"
                continue
            new, notes = calls, []
            if rid in MANUAL:
                fn, note = MANUAL[rid]
                new, notes = fn(new), [note]
            t = translator_rule(new)
            if t != new:
                new, notes = t, notes + ["translator: bỏ call trùng / from_lang"]
            if new != calls:
                fixes[rid] = {"tool_calls": new, "note": "; ".join(notes)}
    json.dump(fixes, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(len(fixes), "sửa/loại ->", p)


if __name__ == "__main__":
    main()
