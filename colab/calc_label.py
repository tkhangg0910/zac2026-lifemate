"""Hướng 2 vòng 7, bước 1: gắn nhãn mẫu TRAIN có call ghi cần tính (CPU, không gửi gì đi).

Một mẫu được gắn khi có call ghi với tham số số / ngày / giờ KHÔNG chép nguyên văn từ lời nói (cả history), kết quả tool
trước đó; hoặc lời nói có điều kiện ("nếu", "trường hợp", ...). Chỗ đặt ghi chú: call ghi đầu tiên có tham số tính, không có
thì call ghi đầu tiên, gold không ghi thì lượt dừng (k = len(calls)).
    python -X utf8 finetune/colab/calc_label.py   -> runs/notes/calc_train.jsonl, runs/notes/val_calc_ids.json
"""
import json
import re
from pathlib import Path

Z = Path(r"E:\Course\Project\ZAIC")
D = Z / r"train+public_test\train+public_test\train"
OUT = Z / r"finetune\runs\notes"
COND = re.compile(r"\bnếu\b|trường hợp|còn không thì|không thì thôi|\bhễ\b|miễn là|\bkhi nào\b.*\bthì\b|\bđủ\b.*\bthì\b|\bdưới\b.*\bthì\b|\btrên\b.*\bthì\b", re.I)
DATE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})(?:T(\d{2}):(\d{2}))?")
TIME = re.compile(r"^(\d{1,2}):(\d{2})")
MULT = {"k": 1000, "nghìn": 1000, "ngàn": 1000, "ngan": 1000, "nghin": 1000, "triệu": 10**6, "trieu": 10**6, "tr": 10**6, "củ": 10**6, "tỷ": 10**9, "tỏi": 10**9}


def numbers(text):
    """Số nói trong câu, kể cả '500 nghìn', '1,5 triệu', '2 triệu rưỡi'."""
    t = re.sub(r"(?<=\d)[.,](?=\d{3}\b)", "", text.lower())
    out = set()
    for m in re.finditer(r"(\d+(?:[.,]\d+)?)\s*(k|nghìn|ngàn|ngan|nghin|triệu|trieu|tr|củ|tỷ|tỏi)?(\s*rưỡi)?", t):
        v = float(m.group(1).replace(",", "."))
        mul = MULT.get(m.group(2) or "", 1)
        out.add(v)
        out.add(v * mul + (mul / 2 if m.group(3) and mul > 1 else 0))
    return out


def hours(text):
    """Giờ:phút nói trong câu ('9 giờ', '9h30', '9 giờ rưỡi', '21:00'); chiều/tối cộng 12."""
    t = text.lower()
    out = set()
    for m in re.finditer(r"(\d{1,2})\s*(?:giờ|h|:)\s*(\d{1,2})?\s*(rưỡi|kém\s*\d+)?\s*(sáng|trưa|chiều|tối|đêm)?", t):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if m.group(3) == "rưỡi":
            mi = 30
        elif m.group(3):
            h, mi = h - 1, 60 - int(re.sub(r"\D", "", m.group(3)))
        out |= {(h % 24, mi), ((h + 12) % 24, mi)}
    return out


def copied(v, prop, said, seen):
    """True khi giá trị chép được từ lời nói (said) hoặc dữ liệu đã thấy (seen: json kết quả + history)."""
    if isinstance(v, bool):
        return True
    if isinstance(v, (int, float)):
        return float(v) in numbers(said) or re.search(rf"(?<![\d.]){re.escape(str(v))}(?![\d])", seen) is not None
    if not isinstance(v, str):
        return True
    m = DATE.match(v)
    if m:
        if v[:16] in seen or v[:10] in seen and not m.group(4):
            return True
        y, mo, d, h, mi = m.groups()
        day_said = re.search(rf"\b(?:ngày\s*)?0?{int(d)}\s*(?:/|tháng\s*)0?{int(mo)}\b", said.lower()) is not None
        if not day_said and v[:10] not in seen:
            return False
        return h is None or (int(h), int(mi)) in hours(said) or f"{h}:{mi}" in seen
    m = TIME.match(v)
    if m:
        return (int(m.group(1)), int(m.group(2))) in hours(said) or v[:5] in seen
    return True   # chuỗi tự do / enum / ID: không thuộc luật


def label(item, specs):
    calls, results = item["label"]["tool_calls"], item["label"]["tool_results"]
    said = " ".join([item["audio_text"], *(t.get("audio_text", "") for t in item["history"])])
    hist = json.dumps(item["history"], ensure_ascii=False)
    first_write, why = None, []
    for k, c in enumerate(calls):
        spec = specs.get(c["name"], {})
        if spec.get("kind") != "write":
            continue
        first_write = k if first_write is None else first_write
        props = (spec.get("parameters") or {}).get("properties", {})
        seen = hist + json.dumps(results[:k], ensure_ascii=False)
        bad = [key for key, v in c["arguments"].items()
               if not props.get(key, {}).get("x-ref") and props.get(key, {}).get("x-match") != "fuzzy"
               and not copied(v, props.get(key, {}), said, seen)]
        if bad:
            return {"k": k, "why": "calc", "args": bad}
    if COND.search(item["audio_text"]):
        return {"k": len(calls) if first_write is None else first_write, "why": "cond", "args": []}
    return None


def main():
    cat = json.loads((D / "train_tools_catalog.json").read_text(encoding="utf-8"))
    specs = {t["name"]: t for a in cat["apps"] for t in a["tools"]}
    val = set(json.loads((Z / r"ZaloAI-Challenge-lifemate\configs\splits\validation_ids.json").read_text()))
    OUT.mkdir(parents=True, exist_ok=True)
    n = {"train": 0, "val": 0}
    hit = {"train": [], "val": []}
    for line in (D / "train.jsonl").open(encoding="utf-8"):
        item = json.loads(line)
        part = "val" if item["id"] in val else "train"
        n[part] += 1
        lab = label(item, specs)
        if lab:
            hit[part].append({"id": item["id"], **lab})
    with (OUT / "calc_train.jsonl").open("w", encoding="utf-8") as f:
        for r in hit["train"]:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "val_calc_ids.json").write_text(json.dumps([r["id"] for r in hit["val"]], indent=1) + "\n")
    for p in n:
        why = {w: sum(r["why"] == w for r in hit[p]) for w in ("calc", "cond")}
        print(p, f"{len(hit[p])}/{n[p]} = {len(hit[p]) / n[p]:.1%}", why)


if __name__ == "__main__":
    main()
