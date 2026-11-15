"""Hướng 2 vòng 7, bước 2: DeepSeek viết 1 dòng `Tính: ... = ...` cho mẫu TRAIN đã gắn (calc_label.py), CHỈ mẫu không thuộc val.
    python -X utf8 finetune/colab/notes_gen.py [--tag a] [--limit 20]  -> runs/notes/notes_<tag>.jsonl (giữ) + raw_<tag>.jsonl
"""
import argparse
import json
import os
import re
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

Z = Path(r"E:\Course\Project\ZAIC")
D = Z / r"train+public_test\train+public_test\train"
OUT = Z / r"finetune\runs\notes"
URL = "https://api-sf1-cdn.deploy.com/api/v1/chat/completions"
MODEL = "deepseek-ai/deepseek-v4.1-flash-1017"

SYSTEM = """Bạn viết ghi chú tính toán ngắn cho trợ lý giọng nói. Trợ lý sắp gọi một tool ghi (hoặc quyết định không làm gì).
Viết ĐÚNG 1 dòng tiếng Việt, dạng: Tính: <phép tính hoặc so sánh ngắn> = <giá trị / kết luận>
- Tối đa 30 từ, một câu, không giải thích thêm, không xuống dòng.
- Chỉ dùng thông tin trợ lý đã có: lời nói, context (current_time, date_reference), lịch sử và các kết quả tool đã nhận.
- Giá trị cuối phải viết ĐÚNG như trong tham số của call sắp gọi (ví dụ 2026-11-29T09:00, 500000, 07:30), không đổi định dạng.
- Có điều kiện thì nêu số liệu so sánh và kết luận (ví dụ: Tính: dự báo mai có mưa → điều kiện đúng = dời 08:00 → 2026-11-29T09:00).
- Nếu trợ lý không làm gì vì điều kiện sai, kết luận phải là "không làm".
Chỉ trả về dòng đó."""


def env():
    for line in (Z / ".env").read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip("'\""))


class Api:
    def __init__(self, rps):
        self.key, self.rps, self.lock, self.slot = os.environ["LLM_API_KEY"], rps, threading.Lock(), [time.monotonic()]

    def post(self, user):
        body = {"model": MODEL, "temperature": 0.2, "max_tokens": 2048, "stream": False,
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]}
        err = None
        for attempt in range(6):
            with self.lock:
                wait = self.slot[0] - time.monotonic()
                self.slot[0] = max(self.slot[0], time.monotonic()) + 1 / self.rps
            if wait > 0:
                time.sleep(wait)
            try:
                req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={
                    "authorization": f"Bearer {self.key}", "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except Exception as e:  # noqa: BLE001  mạng, 429, 5xx: thử lại
                err = f"{type(e).__name__}: {str(e)[:120]}"
                time.sleep(2 ** attempt)
        raise RuntimeError(err)


def prompt(item, lab):
    import sys
    sys.path.insert(0, str(Z / r"ZaloAI-Challenge-lifemate\src"))
    from lifemate.context import date_reference
    calls, results, k = item["label"]["tool_calls"], item["label"]["tool_results"], lab["k"]
    ctx = {"current_time": item["context"]["current_time"], "date_reference": date_reference(item["context"]["current_time"]),
           "user_profile": item["context"].get("user_profile")}
    hist = [{"user": t["audio_text"]} if t.get("role") == "user" else {"assistant_calls": t.get("tool_calls"), "results": t.get("tool_results")}
            for t in item["history"]]
    done = [{"call": c, "result": r} for c, r in zip(calls[:k], results[:k])]
    target = calls[k] if k < len(calls) else "KHÔNG GỌI TOOL NÀO NỮA (dừng)"
    return (f"Lời nói: {item['audio_text']}\nContext: {json.dumps(ctx, ensure_ascii=False)}\n"
            + (f"Lịch sử: {json.dumps(hist, ensure_ascii=False)[:4000]}\n" if hist else "")
            + f"Các call đã làm và kết quả: {json.dumps(done, ensure_ascii=False)[:8000]}\n"
            + f"Call sắp gọi (đáp án đúng): {json.dumps(target, ensure_ascii=False)}\n"
            + (f"Tham số cần tính: {lab['args']}\n" if lab["args"] else "Lý do cần ghi chú: câu có điều kiện.\n")
            + "Viết dòng Tính:")


def values(v):
    """Các dạng chấp nhận của một giá trị gold trong dòng ghi chú."""
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return [str(v), f"{v:,}", f"{v:,}".replace(",", ".")]
    m = re.match(r"^(\d{4}-\d{2}-\d{2})T(\d{2}:\d{2})", str(v))
    if m:
        return [str(v)[:16], f"{m.group(1)} {m.group(2)}"]
    return [str(v)]


def check(line, item, lab):
    """None = giữ; khác None = lý do bỏ."""
    line = line.strip()
    if "\n" in line or not line.startswith("Tính:") or "=" not in line:
        return "format"
    if len(line.split()) > 31:
        return "long"
    if re.search(r"[.!?]\s+[A-ZĐÀ-Ỹ]", line):
        return "multi_sentence"
    calls = item["label"]["tool_calls"]
    if lab["k"] >= len(calls):
        return None if re.search(r"không làm", line, re.I) else "no_stop_conclusion"
    if re.search(r"=\s*không làm\s*$", line, re.I):
        return "says_stop_but_gold_writes"
    for a in lab["args"]:
        if not any(x in line for x in values(calls[lab["k"]]["arguments"][a])):
            return f"missing_{a}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--rps", type=float, default=8)
    a = ap.parse_args()
    env()
    val = set(json.loads((Z / r"ZaloAI-Challenge-lifemate\configs\splits\validation_ids.json").read_text()))
    labs = [json.loads(x) for x in (OUT / "calc_train.jsonl").open(encoding="utf-8")]
    assert not {x["id"] for x in labs} & val, "val id trong danh sách gửi DeepSeek"
    items = {}
    for line in (D / "train.jsonl").open(encoding="utf-8"):
        it = json.loads(line)
        if it["id"] not in val:
            items[it["id"]] = it
    labs = labs[:a.limit] if a.limit else labs
    api = Api(a.rps)

    def one(lab):
        item = items[lab["id"]]   # KeyError nếu id val lọt vào: không bao giờ gửi
        try:
            text = api.post(prompt(item, lab)).strip()
        except RuntimeError as e:
            return {**lab, "note": None, "drop": f"api: {e}"}
        text = re.sub(r"^```\w*\s*|\s*```$", "", text).strip()
        line = text.splitlines()[0].strip() if text else ""
        return {**lab, "note": line, "raw": text, "drop": check(text, item, lab)}

    with ThreadPoolExecutor(a.workers) as ex:
        out = list(ex.map(one, labs))
    kept = [r for r in out if r["drop"] is None]
    with (OUT / f"raw_{a.tag}.jsonl").open("w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with (OUT / f"notes_{a.tag}.jsonl").open("w", encoding="utf-8") as f:
        for r in kept:
            k, calls = r["k"], items[r["id"]]["label"]["tool_calls"]
            f.write(json.dumps({"id": r["id"], "k": k, "call": calls[k] if k < len(calls) else None, "note": r["note"]}, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"kept {len(kept)}/{len(out)} = {len(kept) / max(1, len(out)):.1%}", Counter(str(r["drop"]).split(":")[0] for r in out).most_common())


if __name__ == "__main__":
    main()
