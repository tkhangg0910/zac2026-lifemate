"""Theo mẫu cho cổng ensemble (vòng 6): tải vasr_runs/vsa_<tag>.tgz, chấm từng mẫu bằng analysis/score.py, so điểm TB theo mẫu.
  python colab/g6_persample.py <repo Datyth> <root train+public_test> <work> <A tags,...> <B tags,...>
In: tốt lên / xấu đi / ròng (A so với B, trên điểm TB các lần của mỗi bên) và nhóm lỗi đơn giản.
"""
import json
import sys
import tarfile
from collections import defaultdict
from pathlib import Path

from huggingface_hub import hf_hub_download

repo, root, work, A, B = sys.argv[1:]
sys.path.insert(0, str(Path(repo) / "analysis"))
import score as S  # noqa: E402

S.ROOT = Path(root)
work = Path(work)
items = {x["id"]: x for x in map(json.loads, (S.ROOT / "train/train.jsonl").open(encoding="utf-8"))}


def per_sample(tag):
    d = work / tag
    if not d.exists():
        with tarfile.open(hf_hub_download("tkhangg0910/lifemate-p1-repro", f"vasr_runs/vsa_{tag}.tgz")) as t:
            t.extractall(d, filter="data")
    prefix = next(d.rglob(f"vsa_{tag}_s*")).parent / f"vsa_{tag}"
    preds = S.load_run(prefix)
    gh = S.gold_hashes([items[i] for i in preds])
    return {i: S.score_sample(items[i], preds[i], gh[i], 0.5)["score"] for i in preds}


def mean(tags):
    runs = [per_sample(t) for t in tags.split(",")]
    ids = set.intersection(*(set(r) for r in runs))
    assert all(len(r) == 200 for r in runs), [len(r) for r in runs]
    return {i: sum(r[i] for r in runs) / len(runs) for i in ids}


a, b = mean(A), mean(B)
up = [i for i in a if a[i] > b[i] + 1e-9]
dn = [i for i in a if a[i] < b[i] - 1e-9]
print(f"A TB {100 * sum(a.values()) / len(a):.2f}  B TB {100 * sum(b.values()) / len(b):.2f}")
print(f"tốt lên {len(up)}  xấu đi {len(dn)}  ròng {len(up) - len(dn)}")
grp = defaultdict(lambda: [0, 0])
for i in up + dn:
    g = items[i]["label"]["tool_calls"]
    k = "hỏi lại" if any(c["name"] == "sys.ask_missing_info" for c in g) else "ghi" if g else "rỗng"
    grp[k][0 if i in up else 1] += 1
print("theo loại nhãn gold (tốt lên, xấu đi):", dict(grp))
