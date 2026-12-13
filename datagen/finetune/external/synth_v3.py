"""Ghép synth_v3.jsonl từ synth_v2 + 2 nhóm mới (đã viết lại giọng) và in số liệu audit. Không gọi API.

    ZAIC_DATA_ROOT=... python -X utf8 external/synth_v3.py --new v3new_rw

- nhieu_ung_vien_hoi của v2: giữ --keep-hoi mẫu hỏi (chọn xoay vòng theo tool ghi bị hỏi cho đa dạng app) + mọi mẫu làm luôn.
- Nhóm mới lấy từ synth_<new>.jsonl, tối đa --n-lam / --n-tra mẫu, giữ tỉ lệ subtype theo SUB của synth.py.
- Kiểm lại cấu trúc nhóm mới, rò rỉ app unseen và trùng nguyên văn câu dev (chỉ so chuỗi tại máy, không gửi đi đâu).
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter

from synth import ASK, OUT, SUB, UNSEEN, BASELINE, Base, dumps, fold, list_lens, validate

NEW = ("lam_truoc_hoi_sau", "tra_ra_mot_lam_luon")


def load(name):
    return [json.loads(line) for line in open(OUT / name, encoding="utf-8")]


def has_ask(s):
    return any(c["name"] == ASK for c in s["label"]["tool_calls"])


def pick_diverse(xs, n):
    """Xoay vòng theo app của tool bị hỏi, rồi theo tool, để n mẫu trải nhiều app nhất."""
    by = {}
    for s in xs:
        by.setdefault(s["label"]["tool_calls"][-1]["arguments"]["tool_name"].split(".")[0], []).append(s)
    out = []
    while len(out) < n and any(by.values()):
        for app in sorted(by, key=lambda a: -len(by[a])):
            if by[app] and len(out) < n:
                out.append(by[app].pop(0))
    return out


def take_sub(xs, g, n):
    want = {s_: round(w * n) for s_, w, _ in SUB[g]}
    got = [x for s_ in want for x in [y for y in xs if y["synth"]["subtype"] == s_][:want[s_]]]
    return got + [x for x in xs if x not in got][:n - len(got)]


def check_new(base, s):
    """Luật riêng nhóm mới (độc lập với validate của synth.py)."""
    calls, res = s["label"]["tool_calls"], s["label"]["tool_results"]
    kinds = ["ask" if c["name"] == ASK else base.kind(c["name"]) for c in calls]
    g = s["synth"]["group"]
    if g == "lam_truoc_hoi_sau":
        ok = kinds[-1] == "ask" and kinds.count("ask") == 1 and "write" in kinds[:-1] \
            and len(calls[-1]["arguments"]["params"]) == 1
        return None if ok else "lam_truoc: cần >=1 ghi trước, đúng 1 ask ở cuối"
    if "ask" in kinds:
        return "tra_ra: có ask"
    w = kinds.index("write") if "write" in kinds else None
    if w is None or "read" not in kinds[:w]:
        return "tra_ra: thiếu đọc trước ghi"
    cur = dumps([r for r, k in zip(res, kinds) if k == "read"])
    for c in calls:
        if base.kind(c["name"]) == "write":
            props = base.specs[c["name"]]["parameters"]["properties"]
            for k, v in c["arguments"].items():
                if "x-ref" in props.get(k, {}) and any(f'"{x}"' not in cur for x in (v if isinstance(v, list) else [v])):
                    return "tra_ra: ID ghi không có trong kết quả đọc"
    return None


VOICE = {
    "mở đầu Em": lambda t: re.match(r"\s*em\b", t) is not None,
    "giùm/dùm": lambda t: re.search(r"\b(giùm|dùm)\b", t) is not None,
    "nghen": lambda t: re.search(r"\bnghen\b", t) is not None,
    "tôi": lambda t: re.search(r"\btôi\b", t) is not None,
    "anh": lambda t: re.search(r"\banh\b", t) is not None,
    "chị": lambda t: re.search(r"\bchị\b", t) is not None,
    "nhé": lambda t: re.search(r"\bnhé\b", t) is not None,
    "nha": lambda t: re.search(r"\bnha\b", t) is not None,
    "có chữ số": lambda t: re.search(r"\d", t) is not None,
}


def voice(rows):
    ts = [r["audio_text"].lower() for r in rows if r["label"]["tool_calls"]]
    v = {k: round(100 * sum(f(t) for t in ts) / len(ts)) for k, f in VOICE.items()}
    v["độ dài TB"] = round(sum(len(t) for t in ts) / len(ts))
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--new", default="v3new_rw")
    ap.add_argument("--keep-hoi", type=int, default=25)
    ap.add_argument("--n-lam", type=int, default=60)
    ap.add_argument("--n-tra", type=int, default=50)
    a = ap.parse_args()
    base = Base()
    v2, new = load("synth_v2.jsonl"), load(f"synth_{a.new}.jsonl")

    hoi = [s for s in v2 if s["synth"]["group"] == "nhieu_ung_vien_hoi" and s["synth"]["subtype"] == "hoi"]
    keep_hoi = {s["id"] for s in pick_diverse(hoi, a.keep_hoi)}
    out = [s for s in v2 if s["synth"]["group"] != "nhieu_ung_vien_hoi" or s["synth"]["subtype"] != "hoi" or s["id"] in keep_hoi]
    for g, n in zip(NEW, (a.n_lam, a.n_tra)):
        xs = [s for s in new if s["synth"]["group"] == g]
        out += take_sub(xs, g, n)

    errs = Counter()
    for s in out:
        if e := validate(base, json.loads(json.dumps(s)), {"group": s["synth"]["group"], "subtype": s["synth"]["subtype"]}):
            errs["validate: " + e.split(":")[0]] += 1
        if s["synth"]["group"] in NEW and (e := check_new(base, s)):
            errs[e] += 1
        if any(c["name"].split(".")[0] in UNSEEN for c in s["label"]["tool_calls"]) or set(s["context"]["installed_apps"]) & UNSEEN:
            errs["app unseen"] += 1
    assert len({s["id"] for s in out}) == len(out), "trùng id"
    dev = {fold(json.loads(line)["audio_text"]) for f in ("dev_seen.jsonl", "dev_unseen.jsonl")
           for line in open(BASELINE / "splits" / f, encoding="utf-8")}
    texts = [t["audio_text"] for s in out for t in [s] + [h for h in s.get("history") or [] if h["role"] == "user"]]
    errs["trùng nguyên văn dev"] = sum(fold(t) in dev for t in texts)

    with open(OUT / "synth_v3.jsonl", "w", encoding="utf-8") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"{len(out)} mẫu -> synth_v3.jsonl | lỗi kiểm: {dict(errs)}")
    print("theo nhóm/subtype:", dict(Counter((s["synth"]["group"], s["synth"]["subtype"]) for s in out)))
    print("vị trí ý mơ hồ (lam_truoc):", dict(Counter((s["synth"].get("n_y"), s["synth"].get("vi_tri")) for s in out
                                                    if s["synth"]["group"] == NEW[0])))
    for name, xs in (("v2", v2), ("v3", out)):
        print(f"tỉ lệ có ask {name}: {sum(map(has_ask, xs))}/{len(xs)} = {100 * sum(map(has_ask, xs)) / len(xs):.1f}%")
    print("app ask của hỏi giữ lại:", dict(Counter(s["label"]["tool_calls"][-1]["arguments"]["tool_name"].split(".")[0]
                                                 for s in out if s["id"] in keep_hoi)))
    for g in NEW:
        xs = [s for s in out if s["synth"]["group"] == g]
        print(g, "app ghi:", dict(Counter(c["name"].split(".")[0] for s in xs for c in s["label"]["tool_calls"]
                                          if c["name"] != ASK and base.kind(c["name"]) == "write").most_common(12)),
              "| rewrite:", dict(Counter(s["synth"].get("rewrite") for s in xs)),
              "| max list:", Counter(max([x for c, r in zip(s["label"]["tool_calls"], s["label"]["tool_results"])
                                          if c["name"] != ASK for x in list_lens(r)] or [0]) for s in xs).most_common(5))
    print("giọng (% câu có call):")
    for name, xs in (("train", base.rows), ("v2", v2), ("v3 mới", [s for s in out if s["synth"]["group"] in NEW]), ("v3", out)):
        print(f"  {name:8s}", voice(xs))


if __name__ == "__main__":
    main()
