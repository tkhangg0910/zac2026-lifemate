"""Process con của c5_final.py: replay gold TRAIN (không đổi) của phần d trên TRAIN root, giữ khi call ok và hash khớp
hash mà lần giải câu tự sửa đã đạt (c5_check.py). In số mẫu loại ở token cuối."""
import json
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = Path(os.environ["ZAIC_DATA_ROOT"])
sys.path.insert(0, str(ROOT / "train"))
from zaic_tools import ToolEnv  # noqa: E402

ok, bad = [], 0
for s in map(json.loads, open(HERE / "distill_d.jsonl", encoding="utf-8")):
    env = ToolEnv("train", s["distill"]["src_id"], root=ROOT)
    good = True
    for c in s["label"]["tool_calls"]:
        r = env.call(c["name"], c["arguments"])
        if c["name"] != "sys.ask_missing_info" and r.get("ok") is not True:
            good = False
    if good and env.get_state_hash() == s["distill"]["state_hash"]:
        ok.append(s)
    else:
        bad += 1
(HERE / "out").mkdir(exist_ok=True)
with open(HERE / "out" / "d_ok.jsonl", "w", encoding="utf-8") as f:
    f.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in ok)
print("d giữ", len(ok), "loại", bad)
