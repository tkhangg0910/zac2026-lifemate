"""Chia train thành dev_seen / dev_unseen / train_sft (spec 5.7, claude-decision bước 3).

python scripts/make_dev_split.py [--seed 1234]

- Cụm theo template = chuỗi (name, sorted(arg_keys)) của gold; mỗi mẫu OOS (gold []) là một cụm riêng.
- dev_unseen: mẫu có gold chạm 6-8 app chỉ có ở train (không có trong catalog public), tổng 150-250 mẫu.
- dev_seen: chọn cụm ngẫu nhiên trong phần còn lại tới 250-300 mẫu, tỉ lệ ask/OOS lệch train <= 3 điểm.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import REPO_ROOT, load_config  # noqa: E402
from src.data import SPLITS_DIR, load_catalog, load_split, sample_class, write_jsonl  # noqa: E402

SEEN_RANGE, UNSEEN_RANGE, N_UNSEEN_APPS = (250, 300), (150, 250), (6, 8)
MAX_DIFF = 0.03


def template(s: dict) -> tuple:
    return tuple((c["name"], tuple(sorted(c["arguments"]))) for c in s["label"]["tool_calls"])


def cluster_key(s: dict):
    return ("oos", s["id"]) if not s["label"]["tool_calls"] else ("t", template(s))


def gold_apps(s: dict) -> set[str]:
    return {c["name"].split(".", 1)[0] for c in s["label"]["tool_calls"]} - {"sys"}


def rates(samples) -> tuple[float, float]:
    n = len(samples) or 1
    cls = [sample_class(s["label"]["tool_calls"]) for s in samples]
    return cls.count("ask") / n, cls.count("oos") / n


def pick_unseen_apps(train, candidates, rng):
    best = None
    for _ in range(5000):
        k = rng.randint(*N_UNSEEN_APPS)
        apps = set(rng.sample(candidates, k))
        n = sum(bool(gold_apps(s) & apps) for s in train)
        if UNSEEN_RANGE[0] <= n <= UNSEEN_RANGE[1]:
            d = abs(n - sum(UNSEEN_RANGE) / 2)
            if best is None or d < best[0]:
                best = (d, sorted(apps))
    if best is None:
        raise RuntimeError("không tìm được bộ app unseen thoả 150-250 mẫu")
    return best[1]


def pick_seen(clusters: dict, target_rates, rng):
    keys = sorted(clusters)
    for _ in range(10000):
        rng.shuffle(keys)
        chosen, n = [], 0
        for k in keys:
            if n + len(clusters[k]) <= SEEN_RANGE[1]:
                chosen.append(k)
                n += len(clusters[k])
            if n >= sum(SEEN_RANGE) // 2:
                break
        if n < SEEN_RANGE[0]:
            continue
        ask, oos = rates([s for k in chosen for s in clusters[k]])
        if abs(ask - target_rates[0]) <= MAX_DIFF and abs(oos - target_rates[1]) <= MAX_DIFF:
            return set(chosen)
    raise RuntimeError("không chọn được dev_seen thoả ràng buộc")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--seed", type=int, default=1234)
    a = ap.parse_args(argv)
    root = load_config(a.config)["data_root"]
    rng = random.Random(a.seed)
    train = load_split(root, "train")
    public_apps = {x["id"] for x in load_catalog(root, "public_test")["apps"]}
    candidates = sorted({x["id"] for x in load_catalog(root, "train")["apps"]} - public_apps - {"sys"})

    unseen_apps = pick_unseen_apps(train, candidates, rng)
    dev_unseen = [s for s in train if gold_apps(s) & set(unseen_apps)]
    unseen_ids = {s["id"] for s in dev_unseen}

    rest = [s for s in train if s["id"] not in unseen_ids]
    clusters: dict = {}
    for s in rest:
        clusters.setdefault(cluster_key(s), []).append(s)
    seen_keys = pick_seen(clusters, rates(train), rng)
    seen_ids = {s["id"] for k in seen_keys for s in clusters[k]}
    dev_seen = [s for s in train if s["id"] in seen_ids]
    train_sft = [s for s in train if s["id"] not in seen_ids | unseen_ids]

    SPLITS_DIR.mkdir(exist_ok=True)
    write_jsonl(SPLITS_DIR / "dev_seen.jsonl", dev_seen)
    write_jsonl(SPLITS_DIR / "dev_unseen.jsonl", dev_unseen)
    write_jsonl(SPLITS_DIR / "train_sft.jsonl", train_sft)
    json.dump({"seed": a.seed, "apps": unseen_apps, "candidates": candidates},
              open(SPLITS_DIR / "unseen_apps.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    for name, xs in (("train", train), ("dev_seen", dev_seen), ("dev_unseen", dev_unseen), ("train_sft", train_sft)):
        ask, oos = rates(xs)
        print(f"{name:<10} n={len(xs):<5} ask={ask:.3f} oos={oos:.3f}")
    print("unseen apps:", ", ".join(unseen_apps))


if __name__ == "__main__":
    main()
