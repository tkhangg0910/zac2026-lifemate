"""Viết lại câu user của synth_<in>.jsonl cho giống giọng train ZAIC, giữ nguyên gold.

    set -a; . ../.env; set +a
    python3 -X utf8 external/synth_rewrite.py --inp v1 --out v2

Persona mỗi mẫu lấy từ 1 câu train ngẫu nhiên có cùng số call (cắt ở 5): xưng hô, mở đầu "Em", từ đệm, giọng vùng,
kiểu số, độ dài của câu đó. Vậy phân bố persona bám đúng train. Câu train đưa cho LLM làm văn mẫu giọng, không lấy nội dung.
Chỉ đổi audio_text và audio_text các lượt user trong history. Kiểm: giá trị chuỗi của call và tên riêng có trong câu cũ
phải còn trong câu mới; LLM so nghĩa câu cũ/mới; giám khảo của synth.py chấm lại gold với câu mới.
Mẫu nào hỏng thì giữ câu cũ. Ra data/synth/synth_<out>.jsonl; data/synth/rewrite_<out>.jsonl ghi từng lần thử để chạy tiếp.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from synth import ASK, JUDGE_SYS, OUT, Api, Base, fold, judge_prompt, parse_json, strings
from translate import HAN

PRON = ["tôi", "tui", "tớ", "mình", "anh", "chị", "em", "con", "cô", "chú", "bác", "cháu", "ông", "bà"]
FILL = ["giùm", "dùm", "hộ", "giúp", "nghen", "hen", "nha", "nhé", "nhá", "với", "ạ", "à", "ờ", "ơi", "đi", "nghe", "nhỉ"]
SOUTH = ["giùm", "dùm", "nghen", "hen", "tui", "coi", "bữa nay", "hông", "nha"]
CENTRAL = ["ni", "rứa", "mô", "chi", "hỉ", "răng", "nớ"]
WORDNUM = r"(một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|trăm|nghìn|ngàn|triệu|rưỡi)"


def has(w, t):
    return re.search(rf"(?<!\w){w}(?!\w)", t) is not None


def style_of(text):
    t = text.lower()
    found = [p for p in PRON if has(p, t)]
    region = "Trung" if any(has(w, t) for w in CENTRAL) else "Nam" if any(has(w, t) for w in SOUTH[:-1]) else "Bắc hoặc trung tính"
    return {"xung": found[:2], "mo_dau_em": bool(re.match(r"\s*em\b", t)), "tu_dem": [w for w in FILL if has(w, t)],
            "vung": region, "chu_so": bool(re.search(r"\d", t)), "so_chu": bool(re.search(rf"(?<!\w){WORDNUM}(?!\w)", t)),
            "do_dai": len(text)}


def persona(st, ref):
    xung = (f"xưng/nhắc tới các đại từ {', '.join(st['xung'])} như câu mẫu" if st["xung"]
            else "không xưng hô gì (không tôi/anh/chị/em), nói thẳng vào việc")
    rules = [
        f"Giọng: {xung}; giọng miền {st['vung']}.",
        "Mở đầu bằng \"Em\" hoặc \"Em ơi\"." if st["mo_dau_em"] else "KHÔNG mở đầu câu bằng \"Em\" hay \"Em ơi\".",
        ("Từ đệm/đuôi câu chỉ dùng trong nhóm: " + ", ".join(st["tu_dem"]) + " (không thêm giùm/dùm/nghen nếu không có trong nhóm)."
         ) if st["tu_dem"] else "Không dùng từ đệm, đuôi câu (không nha, nhé, giùm, nghen...).",
        "Số lượng, giờ, tiền có thể viết bằng chữ số như câu mẫu." if st["chu_so"] else
        "Số lượng, giờ, tiền, ngày ĐỌC THÀNH CHỮ (vd 'ba giờ chiều', 'hai triệu rưỡi', 'mười lăm phút').",
        f"Độ dài câu hiện tại khoảng {st['do_dai']} ký tự; được dài hơn nếu cần để giữ đủ thông tin, nhưng gọn nhất có thể.",
    ]
    return ("Bạn biên tập dữ liệu huấn luyện trợ lý giọng nói tiếng Việt. Viết lại lời người dùng (lời nói vào điện thoại đã "
            "chép ra chữ) theo đúng giọng yêu cầu, như người Việt nói thật.\n" + "\n".join("- " + r for r in rules) +
            "\nCâu mẫu giọng (câu thật, chỉ bắt chước giọng, KHÔNG lấy nội dung): \"" + ref + "\"\n"
            "BẮT BUỘC giữ nguyên ý và mọi thông tin: tên người, tên địa điểm, tên bài/sách/nhóm/app, số lượng, số tiền, giờ, "
            "ngày, điều kiện nếu/không thì, các mục được liệt kê, mức độ cụ thể hay mơ hồ (không thêm chi tiết giúp phân biệt, "
            "không bỏ chi tiết). Tên riêng giữ nguyên văn. Có thể đổi cách xưng hô, từ đệm, trật tự câu. Viết liền mạch như "
            "đang nói: không dấu chấm phẩy, không gạch đầu dòng, không viết hoa giữa câu trừ tên riêng.\n"
            "Đầu vào là JSON {\"user\": câu hiện tại, \"history\": [các câu user trước đó], \"giu_nguyen\": [cụm từ]}. "
            "Mỗi cụm trong giu_nguyen phải còn NGUYÊN VĂN trong câu user mới (trợ lý dùng đúng chữ đó làm tham số). "
            "Trả về đúng 1 JSON {\"user\": ..., \"history\": [...]}, history cùng số phần tử, không giải thích.")


SAME_SYS = ("So hai câu người dùng nói với trợ lý ảo. Câu B là bản viết lại của câu A. Hỏi: B có cùng yêu cầu với A không "
            "(cùng việc, cùng tên, số lượng, số tiền, giờ, ngày, điều kiện, các mục; không thêm hay bớt chi tiết làm đổi cách "
            "trợ lý phải làm, kể cả làm câu rõ hơn hay mơ hồ hơn)? Đổi xưng hô, từ đệm, cách đọc số (5 ↔ năm) là được. "
            "Trả về đúng 1 JSON {\"same\": true/false, \"why\": \"...\"}.")


def choppy(old, new):
    """Câu mới vỡ thành nhiều mảnh hơn câu cũ (vd 'Nhắc tôi nha. Gọi cho mẹ...'): không giống lời nói."""
    n = lambda t: len([x for x in re.split(r"[.!?;]+", t) if x.strip()])  # noqa: E731
    return n(new) > n(old) + 1 or ";" in new


def must_keep(s):
    """Chuỗi giá trị call (không phải mã enum) và tên riêng viết hoa có trong câu cũ."""
    old = fold(s["audio_text"])
    keep = {v for c in s["label"]["tool_calls"] if c["name"] != ASK for v in strings(c["arguments"])
            if len(v) >= 2 and not v.isdigit() and fold(v) in old}
    words = s["audio_text"].split()
    keep |= {re.sub(r"[^\w]", "", w) for i, w in enumerate(words) if i and w[:1].isupper()
             and not words[i - 1].endswith((".", "!", "?")) and re.sub(r"[^\w]", "", w).lower() not in PRON}
    return {k for k in keep if len(k) >= 2}


def run(base, api, s, train_by_n, rng):
    hist_idx = [i for i, t in enumerate(s.get("history") or []) if t["role"] == "user"]
    n = min(len(s["label"]["tool_calls"]), 5)
    ref = rng.choice(train_by_n[n])["audio_text"]
    st = style_of(ref)
    rec = {"id": s["id"], "style": st, "ref": ref, "usage": []}
    keep = must_keep(s)
    payload = {"user": s["audio_text"], "history": [s["history"][i]["audio_text"] for i in hist_idx], "giu_nguyen": sorted(keep)}
    try:
        text, u = api.post(persona(st, ref), json.dumps(payload, ensure_ascii=False), 0.7)
        rec["usage"].append(u)
        o = parse_json(text)
        new, hist = o["user"].strip(), [h.strip() for h in o.get("history") or []]
        if not new or len(hist) != len(hist_idx) or not all(hist) or HAN.search(new + "".join(hist)):
            raise ValueError("sai cấu trúc")
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as e:
        rec["reason"] = f"viết lại hỏng: {type(e).__name__}"
        return rec
    rec["new"], rec["new_history"] = new, hist
    if choppy(s["audio_text"], new):
        rec["reason"] = "vỡ câu"
        return rec
    if miss := [k for k in keep if fold(k) not in fold(new)]:
        rec["reason"] = f"mất giá trị: {miss[:3]}"
        return rec
    s2 = json.loads(json.dumps(s))
    s2["audio_text"] = new
    for i, h in zip(hist_idx, hist):
        s2["history"][i]["audio_text"] = h
    try:
        text, u = api.post(SAME_SYS, json.dumps({"A": s["audio_text"], "B": new}, ensure_ascii=False), 0)
        rec["usage"].append(u)
        rec["same"] = parse_json(text)
        if rec["same"].get("same") is not True:
            rec["reason"] = "đổi nghĩa"
            return rec
        text, u = api.post(JUDGE_SYS, judge_prompt(base, s2), 0)
        rec["usage"].append(u)
        rec["judge"] = parse_json(text)
        if rec["judge"].get("verdict") != "ok":
            rec["reason"] = "giám khảo chê"
    except (ValueError, RuntimeError) as e:
        rec["reason"] = f"chấm lỗi: {type(e).__name__}"
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=3)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--inp", default="v1")
    ap.add_argument("--out", default="v2")
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()

    base = Base()
    train_by_n = {}
    for r in base.rows:
        if r["label"]["tool_calls"]:  # câu oos không có call: không dùng làm mẫu giọng
            train_by_n.setdefault(min(len(r["label"]["tool_calls"]), 5), []).append(r)
    samples = [json.loads(line) for line in open(OUT / f"synth_{a.inp}.jsonl", encoding="utf-8")]
    samples = samples[:a.limit or None]
    log_path = OUT / f"rewrite_{a.out}.jsonl"
    done = {}
    if log_path.exists():
        for line in open(log_path, encoding="utf-8"):
            r = json.loads(line)
            if not str(r.get("reason", "")).startswith(("viết lại hỏng: RuntimeError", "chấm lỗi: RuntimeError")):
                done[r["id"]] = r
    todo = [s for s in samples if s["id"] not in done]
    print(f"{len(todo)} mẫu cần viết lại, {len(done)} đã có", flush=True)
    api, lock = Api(a), threading.Lock()
    with open(log_path, "w", encoding="utf-8") as f:
        for r in done.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for k, rec in enumerate(ex.map(lambda s: run(base, api, s, train_by_n, random.Random(f"rw-{s['id']}")), todo), 1):
                with lock:
                    done[rec["id"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    f.flush()
                if k % 50 == 0:
                    print(f"  {k}/{len(todo)}", flush=True)
    out, why, u = [], Counter(), Counter()
    for s in samples:
        rec = done[s["id"]]
        for x in rec.get("usage", []):
            u.update({k: v for k, v in x.items() if isinstance(v, int)})
        why[(rec.get("reason") or "đạt").split(":")[0]] += 1
        s = json.loads(json.dumps(s))
        if not rec.get("reason") and choppy(s["audio_text"], rec["new"]):  # luật thêm sau lần chạy đầu, không cần gọi lại API
            rec["reason"] = "vỡ câu"
        s["synth"]["rewrite"] = rec.get("reason") or "ok"
        if not rec.get("reason"):
            s["synth"]["old_audio_text"] = s["audio_text"]
            s["audio_text"] = rec["new"]
            for i, h in zip([i for i, t in enumerate(s.get("history") or []) if t["role"] == "user"], rec["new_history"]):
                s["history"][i]["audio_text"] = h
        out.append(s)
    with open(OUT / f"synth_{a.out}.jsonl", "w", encoding="utf-8") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{len(out)} mẫu -> synth_{a.out}.jsonl | {dict(why)} | token {dict(u)}")


if __name__ == "__main__":
    main()
