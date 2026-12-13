"""Gộp các nguồn external thành 1 bộ: data/ext/<mix>/{train,val}.jsonl, replay.jsonl, stats.md.

    python -X utf8 external/mix.py           # mix_v1
    python -X utf8 external/mix.py mix_v2    # mix_v1 + glaive tự dịch

- Dòng đã có bản dịch <source>_vi.jsonl thì bỏ bản tiếng Anh cùng id.
- Bỏ dòng có câu user trùng dev_seen, dev_unseen, train ZAIC, hoặc trùng nhau, sau khi chuẩn hoá chữ thường và dấu câu.
- val: 500 dòng, chia đều theo nguồn. replay: 300 dòng lấy từ train, ưu tiên ask và oos, cho giai đoạn 2.
- Chỉ có data external. ZAIC train_sft nhân 3 được nối vào lúc train, để không đẩy data cuộc thi lên HF.
"""
from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict

from common import BASELINE, FT

EXT = FT / "data" / "ext"
SOURCES = ["when2call", "tooldial", "massive", "xlam_vi", "xlam_en", "irrelevance", "toolace", "toucan"]
MIXES = {"mix_v1": SOURCES, "mix_v2": SOURCES + ["glaive"]}
VAL, REPLAY = 500, 300
REPLAY_MIX = {"ask": 0.4, "oos": 0.3, "exec": 0.3}


def norm(s: str) -> str:
    return re.sub(r"[^\w]+", " ", s.lower()).strip()


def last_user(r):
    return r["messages"][r["train_from"] - 1]["content"]


def read(path):
    return [json.loads(line) for line in open(path, encoding="utf-8")] if path.exists() else []


def main(name="mix_v1"):
    out = EXT / name
    rng = random.Random(name)
    zaic = {norm(s["audio_text"]) for f in ("dev_seen.jsonl", "dev_unseen.jsonl", "train_sft.jsonl")
            for s in read(BASELINE / "splits" / f)}
    rows, dropped = [], Counter()
    for src in MIXES[name]:
        vi = read(EXT / f"{src}_vi.jsonl")
        done = {r["id"].removesuffix(":vi") for r in vi}
        rows += vi + [r for r in read(EXT / f"{src}.jsonl") if r["id"] not in done]
    seen, kept = set(), []
    for r in rows:
        # trùng nhau xét cả lời user trong lịch sử và lớp: cùng câu mở đầu nhưng khác lịch sử vẫn là mẫu khác
        k = (" | ".join(norm(m["content"]) for m in r["messages"][1:r["train_from"]] if m["role"] == "user"), r["class"])
        if norm(last_user(r)) in zaic:
            dropped["trùng ZAIC"] += 1
        elif k in seen:
            dropped["trùng nhau"] += 1
        else:
            seen.add(k)
            kept.append(r)
    rng.shuffle(kept)

    by_src = defaultdict(list)
    for r in kept:
        by_src[r["source"]].append(r)
    per = VAL // len(by_src)
    val = [r for rs in by_src.values() for r in rs[:per]]
    val_ids = {r["id"] for r in val}
    train = [r for r in kept if r["id"] not in val_ids]
    by_cls = defaultdict(list)
    for r in train:
        by_cls[r["class"]].append(r)
    replay = [r for c, p in REPLAY_MIX.items() for r in rng.sample(by_cls[c], min(len(by_cls[c]), int(REPLAY * p)))]

    out.mkdir(parents=True, exist_ok=True)
    for split, rs in (("train", train), ("val", val), ("replay", replay)):
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    stats(out, train, val, replay, dropped)


def stats(out, train, val, replay, dropped):
    lines = [f"# {out.name}", "", f"train {len(train)}, val {len(val)}, replay {len(replay)}. Bỏ: {dict(dropped)}", "",
             "| nguồn | lang | train | exec | ask | oos | val |", "|---|---|---|---|---|---|---|"]
    vc = Counter(r["source"] for r in val)
    by = defaultdict(list)
    for r in train:
        by[r["source"]].append(r)
    for src in sorted(by):
        c = Counter(r["class"] for r in by[src])
        lines.append(f"| {src} | {by[src][0]['lang']} | {len(by[src])} | {c['exec']} | {c['ask']} | {c['oos']} | {vc[src]} |")
    c, lang = Counter(r["class"] for r in train), Counter(r["lang"] for r in train)
    n = len(train)
    lines += ["", f"Class: " + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in c.most_common()),
              f"Ngôn ngữ: " + ", ".join(f"{k} {v} ({v / n:.0%})" for k, v in lang.most_common()),
              f"Replay class: {dict(Counter(r['class'] for r in replay))}"]
    (out / "stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:2])
