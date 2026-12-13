"""Tách req_<tag>.jsonl thành phần đã giải xong cả 2 lần (để lọc / làm lượt kế trong lúc solve còn chạy).
    python part_req.py <tag> <sub>    -> req_<sub>.jsonl = mẫu có trace ở <tag>/r1 và <tag>/r2, chưa nằm trong req_<tag>_*.jsonl khác"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
tag, sub = sys.argv[1:3]
runs = [HERE / tag / r for r in ("r1", "r2") if (HERE / tag / r).exists()]
done = set.intersection(*({p.stem for p in r.glob("traces/*/*.json")} for r in runs))
used = {json.loads(x)["id"] for p in HERE.glob(f"req_{tag}_*.jsonl") if p.stem != f"req_{sub}" for x in open(p, encoding="utf-8")}
rows = [x for x in open(HERE / f"req_{tag}.jsonl", encoding="utf-8") if json.loads(x)["id"] in done - used]
open(HERE / f"req_{sub}.jsonl", "w", encoding="utf-8").writelines(rows)
print(sub, len(rows))
