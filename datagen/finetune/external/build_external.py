"""Chạy mọi converter -> data/ext/<source>.jsonl, cùng format build_sft.py, thêm trường source và lang.

    ZAIC_DATA_ROOT=... python -X utf8 external/build_external.py              # mọi nguồn
    ZAIC_DATA_ROOT=... python -X utf8 external/build_external.py massive xlam

Số mẫu giữ, bỏ và lý do ghi vào data/ext/stats.json.
"""
from __future__ import annotations

import importlib
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import FT, Zaic, build_row  # noqa: E402

CONVERTERS = ["when2call", "tooldial", "massive", "xlam", "toolace", "toucan", "glaive"]
OUT = FT / "data" / "ext"


def main(names):
    zaic = Zaic()
    stats_path = OUT / "stats.json"
    stats = json.loads(stats_path.read_text(encoding="utf-8")) if stats_path.exists() else {}
    for name in names:
        rng = random.Random(f"ext-{name}")
        mod = importlib.import_module(f"convert.{name}")
        items = mod.convert(rng)
        rows, dropped = {}, Counter()
        for m in items:
            r = build_row(m, zaic, rng)
            if r is None:
                dropped["build_row"] += 1
                continue
            rows.setdefault(r["source"], []).append(r)
        for source, rs in rows.items():
            with open(OUT / f"{source}.jsonl", "w", encoding="utf-8") as f:
                for r in rs:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            stats[source] = {"rows": len(rs), "class": dict(Counter(r["class"] for r in rs)),
                             "lang": dict(Counter(r["lang"] for r in rs))}
            print(f"{source}: {len(rs)} mẫu {stats[source]['class']}")
        stats[f"{name}_dropped"] = {"converted": len(items), **dropped}
        print(f"{name}: converter ra {len(items)}, bỏ ở build_row {dropped['build_row']}")
    stats_path.write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1:] or CONVERTERS)
