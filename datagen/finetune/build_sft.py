"""Sinh dữ liệu SFT (jsonl hội thoại) từ splits của baseline.

    python -X utf8 build_sft.py --out data/train_sft.jsonl
    python -X utf8 build_sft.py --out data/train_sft.jsonl --hyps hyps_bartpho.jsonl      # thêm bản transcript ASR
    python -X utf8 build_sft.py --subset dev_seen.jsonl --out data/dev_seen.jsonl         # chỉ để đo loss, KHÔNG train

Cần ZAIC_DATA_ROOT trỏ tới thư mục chứa train/ và public_test/.
--hyps: jsonl {id, hyp} (vd. outputs/asr_bench/<model>/hyps.jsonl của baseline). Mỗi mẫu có hyp được sinh thêm
một bản dùng transcript ASR, cùng đáp án gold, để model quen với lỗi nghe.
--hist-hyps: jsonl {id: "<mẫu>#<chỉ số lượt>", hyp} cho lời user các lượt trước; thiếu thì dùng audio_text gold.
--extra: mẫu dạng ZAIC, hoặc hàng hội thoại dựng sẵn {id, class, messages, tools, train_from} (giữ nguyên;
prompt của hàng phải dựng cùng --date-table).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path

from sft_format import BASELINE, build_conversation

sys.path.insert(0, str(BASELINE))
from src.data import load_catalog, read_jsonl, sample_class  # noqa: E402


def read_hyps(path):
    if not path:
        return {}
    return {r["id"]: (r["hyp"][0] if isinstance(r["hyp"], list) else r["hyp"]) for r in read_jsonl(path)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="train_sft.jsonl", help="file trong baseline/splits/")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hyps")
    ap.add_argument("--hist-hyps")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--date-table", action="store_true", help="thêm bảng ngày vào prompt (prompt.date_table)")
    ap.add_argument("--extra", nargs="*", default=[], help="jsonl mẫu dạng ZAIC thêm vào, vd. data tổng hợp synth_v2")
    a = ap.parse_args(argv)

    root = os.environ.get("ZAIC_DATA_ROOT")
    if not root:
        sys.exit("Thiếu ZAIC_DATA_ROOT")
    catalog = load_catalog(root, "train")
    # app chỉ có ở public_test (data distill c4): thêm schema từ catalog public, app chung giống hệt train
    pub = Path(root) / "public_test" / "public_test_tools_catalog.json"
    if pub.exists():
        have = {x["id"] for x in catalog["apps"]}
        catalog["apps"] += [x for x in load_catalog(root, "public_test")["apps"] if x["id"] not in have]
    # --subset "": gold đã dựng sẵn (vd. train_sft_think.jsonl có think) truyền qua --extra
    samples = (read_jsonl(BASELINE / "splits" / a.subset) if a.subset else []) + [s for p in a.extra for s in read_jsonl(p)]
    hyps, hist = read_hyps(a.hyps), read_hyps(a.hist_hyps)

    # hàng đã là hội thoại (vd. external/dagger.py: train_from = điểm lệch, chỉ học phần thầy) thì giữ nguyên
    rows = [s for s in samples if "messages" in s]
    kinds = Counter(prebuilt=len(rows))
    for s in samples:
        if "messages" in s:
            continue
        variants = [("gold", s["audio_text"])]
        if s["id"] in hyps:
            variants.append(("asr", hyps[s["id"]]))
        for kind, text in variants:
            messages, tools, train_from = build_conversation(s, catalog, text, hist, a.date_table)
            rows.append({"id": f"{s['id']}:{kind}", "class": sample_class(s["label"]["tool_calls"]),
                         "messages": messages, "tools": tools, "train_from": train_from})
            kinds[kind] += 1
    random.Random(a.seed).shuffle(rows)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} hội thoại -> {out} | transcript: {dict(kinds)} | lớp: {dict(Counter(r['class'] for r in rows))}")


if __name__ == "__main__":
    main()
