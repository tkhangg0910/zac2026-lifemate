"""Chấm V-new (c4 holdout) bằng đúng analysis/score.py của Datyth, chỉ đổi data root sang root giả (split train = mẫu c4 holdout,
catalog + zaic_tools public, env tự sinh). Không sửa score.py. In thêm tỷ lệ hỏi lại (pred / gold).
  python colab/vnew_score.py <root giả> <repo Datyth> outputs/runs/<prefix> [...]
"""
import json
import sys
from pathlib import Path

root, repo, *runs = sys.argv[1:]
sys.path.insert(0, str(Path(repo) / "analysis"))
import score  # noqa: E402

score.ROOT = Path(root).resolve()
score.GOLD_HASH = score.ROOT / "gold_hash.json"
sys.argv = ["score", *runs]
score.main()
ask = "sys.ask_missing_info"
gold = {x["id"]: x for x in map(json.loads, open(score.ROOT / "train/train.jsonl", encoding="utf-8"))}
for prefix in runs:
    preds = score.load_run(Path(prefix))
    p = sum(any(c["name"] == ask for c in r.get("tool_calls") or []) for r in preds.values())
    g = sum(any(c["name"] == ask for c in gold[i]["label"]["tool_calls"]) for i in preds)
    print(f"{Path(prefix).name}: ask_rate pred={100 * p / len(preds):.1f}% gold={100 * g / len(preds):.1f}%")
