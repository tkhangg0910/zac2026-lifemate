"""Lọc gần trùng cho file req_<tag>.jsonl mới (DAgger vòng 3 trở đi; vòng 2 làm tay cùng ngưỡng).

    python -X utf8 external/distill_dedup.py data/distill/req_dag3a.jsonl ... --out data/distill/req_dag3.jsonl

Bỏ câu có Jaccard 3-gram từ >= 0.5 với câu train_sft, với mọi data/distill/req_*.jsonl khác (trừ file vào và --out),
hoặc với câu đã giữ trước nó. Giữ thứ tự file vào. In số giữ / bỏ theo lý do cho từng file.
--suffix: thêm `_<tên file bỏ "req_dag">` vào id (vd train_1281_v4_3a) để id không trùng giữa các nhóm/đợt;
regex train_NNNN của distill_solve/dagger vẫn ra id nền.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import BASELINE, FT
from distill_filter import grams, jaccard


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--suffix", action="store_true", help="id += _<tag> (các nhóm cùng khung trùng id)")
    a = ap.parse_args()
    skip = {Path(p).resolve() for p in a.inputs + [a.out]}
    load = lambda p: [json.loads(x) for x in open(p, encoding="utf-8")]  # noqa: E731
    old = [grams(r["audio_text"]) for r in load(BASELINE / "splits" / "train_sft.jsonl")]
    old += [grams(r["audio_text"]) for p in sorted((FT / "data" / "distill").glob("req_*.jsonl"))
            if p.resolve() not in skip for r in load(p)]
    old = [g for g in old if g]
    kept, kg = [], []
    for p in a.inputs:
        n = Counter()
        for r in load(p):
            g = grams(r["audio_text"])
            if any(jaccard(g, x) >= .5 for x in old):
                n["trùng train/đợt cũ"] += 1
            elif any(jaccard(g, x) >= .5 for x in kg):
                n["trùng trong đợt"] += 1
            else:
                n["giữ"] += 1
                r.setdefault("distill", {})["src"] = Path(p).stem
                if a.suffix:
                    r["id"] += "_" + Path(p).stem.removeprefix("req_dag")
                kept.append(r)
                kg.append(g)
        print(Path(p).name, dict(n), flush=True)
    with open(a.out, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in kept)
    print("tổng giữ:", len(kept), "->", a.out)


if __name__ == "__main__":
    main()
