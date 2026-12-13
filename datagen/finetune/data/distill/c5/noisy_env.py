"""Env cho id bản nhiễu `<base>_n` = bản sao state của env gốc (harness mở env theo id mẫu). python noisy_env.py <tag>"""
import json, os, sys
from pathlib import Path
E = Path(__file__).resolve().parent / "root" / "public_test" / "public_test_environment"
for l in open(Path(__file__).resolve().parent / f"req_{sys.argv[1]}.jsonl", encoding="utf-8"):
    r = json.loads(l)
    st = json.load(open(E / r["distill"]["base_id"] / "state.json", encoding="utf-8"))
    st["_meta"]["question_id"] = r["id"]
    os.makedirs(E / r["id"], exist_ok=True)
    json.dump(st, open(E / r["id"] / "state.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
