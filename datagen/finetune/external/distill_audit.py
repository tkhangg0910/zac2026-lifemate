"""Số liệu cho audit distill: lọc theo nhóm, hash 2 lần, phân bố so với train_sft, giọng, chi phí thật, rò rỉ.

    python -X utf8 external/distill_audit.py --tag full --runs data/distill/full/r1 data/distill/full/r2

dev_seen/dev_unseen chỉ đọc ở máy này để so nguyên văn câu, không gửi đi đâu.
"""
from __future__ import annotations

import argparse
import json
import statistics as stt
from collections import Counter
from pathlib import Path

from distill_gen import OUT, klass
from distill_filter import grams, jaccard
from synth import ASK, BASELINE, UNSEEN, fold
from synth_v3 import voice
from src.data import read_jsonl

PRICE = {"input": .10, "output": .35, "cache": .003}


def cost(prompt, completion, cached):
    return ((prompt - cached) * PRICE["input"] + cached * PRICE["cache"] + completion * PRICE["output"]) / 1e6


def api_usage(recs):
    """usage dạng OpenAI (Api.post của synth) -> (prompt, completion, cached, số request)."""
    p = c = k = n = 0
    for r in recs:
        for u in r.get("usage") or []:
            p += u.get("prompt_tokens", 0)
            c += u.get("completion_tokens", 0)
            k += (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
            n += 1
    return p, c, k, n


def pct(c, n):
    return ", ".join(f"{k} {100 * v / n:.0f}%" for k, v in sorted(c.items(), key=lambda x: str(x[0])))


def dist(rows):
    """Histogram so với train_sft: lớp, history, số call, độ dài câu, app, tool (tính cả mẫu oos)."""
    calls = [r["label"]["tool_calls"] for r in rows]
    n = len(rows)
    called = [c for c in calls if c]
    apps = Counter(x["name"].split(".")[0] for c in calls for x in c if x["name"] != ASK)
    tools = Counter(x["name"] for c in calls for x in c)
    na = sum(apps.values())
    return {"mẫu": n, "lớp": pct(Counter(klass(r) for r in rows), n),
            "có history %": round(100 * sum(bool(r["history"]) for r in rows) / n),
            "số lượt history TB": round(stt.mean(len(r["history"]) for r in rows), 1),
            "số call (mẫu có call)": pct(Counter(min(len(c), 5) for c in called), len(called)),
            "call TB": round(stt.mean(len(c) for c in called), 2),
            "có ask % (mẫu có call)": round(100 * sum(c[-1]["name"] == ASK for c in called) / len(called), 1),
            "độ dài câu TB / trung vị": f"{stt.mean(len(r['audio_text']) for r in rows):.0f} / "
                                        f"{stt.median(len(r['audio_text']) for r in rows):.0f}",
            "số app / số tool": f"{len(apps)} / {len(tools)}",
            "top app (% call)": ", ".join(f"{a} {100 * k / na:.0f}" for a, k in apps.most_common(10)),
            "top tool (% call)": ", ".join(f"{a} {100 * k / sum(tools.values()):.0f}" for a, k in tools.most_common(8)),
            "_apps": {a: k / na for a, k in apps.items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--runs", nargs=2, required=True)
    a = ap.parse_args()
    gen = read_jsonl(OUT / f"gen_{a.tag}.jsonl")
    flt = read_jsonl(OUT / f"filter_{a.tag}.jsonl")
    kept = read_jsonl(OUT / f"distill_{a.tag}.jsonl")
    train = read_jsonl(BASELINE / "splits" / "train_sft.jsonl")

    print("## lọc theo nhóm")
    groups = sorted({r["group"] for r in gen})
    print("| lý do | " + " | ".join(groups) + " | tổng |")
    by = Counter((r["group"], r.get("reason") or "giữ") for r in flt)
    for w in sorted({w for _, w in by}, key=lambda w: -sum(by[g, w] for g in groups)):
        print(f"| {w} | " + " | ".join(str(by[g, w]) for g in groups) + f" | {sum(by[g, w] for g in groups)} |")
    sent = Counter(r["group"] for r in gen)
    print("| sinh | " + " | ".join(str(sent[g]) for g in groups) + f" | {len(gen)} |")

    norm = [r for r in flt if not str(r.get("reason") or "").startswith(("r1 dừng", "r2 dừng"))]
    print(f"\nhash 2 lần giống nhau: {sum(r['hash_same'] for r in flt)}/{len(flt)} "
          f"({100 * sum(r['hash_same'] for r in flt) / len(flt):.1f}%); trong mẫu cả 2 lần dừng bình thường: "
          f"{sum(r['hash_same'] for r in norm)}/{len(norm)}")

    print("\n## phân bố (mẫu có call)")
    d1, d2 = dist(train), dist(kept)
    for k in d1:
        print(f"| {k} | {d1[k]} | {d2[k]} |")
    print("\n## giọng", json.dumps({"train": voice(train), "distill": voice(kept)}, ensure_ascii=False))
    asks = [r for r in kept if r["label"]["tool_calls"] and r["label"]["tool_calls"][-1]["name"] == ASK]
    print("ask: chỉ hỏi (không ghi trước)", sum(len(r["label"]["tool_calls"]) == 1 or all(
        c["name"].split(".")[1].startswith(("list", "get", "search", "read")) for c in r["label"]["tool_calls"][:-1])
        for r in asks), "/", len(asks))
    print("nhóm nền -> lớp:", dict(Counter((r["distill"]["group"], klass(r)) for r in kept)))

    print("\n## chi phí thật")
    rows = []
    for name, recs in (("sinh yêu cầu", gen), ("giám khảo", flt)):
        rows.append((name, *api_usage(recs)))
    for i, d in enumerate(a.runs, 1):
        us = read_jsonl(Path(d) / "usage.jsonl")
        rows.append((f"giải lần {i}", sum(u["prompt"] for u in us), sum(u["completion"] for u in us),
                     sum(u["cached"] for u in us), len(us)))
    tot = 0
    for name, p, c, k, n in rows:
        tot += cost(p, c, k)
        print(f"| {name} | {n} | {p} | {k} ({100 * k / max(p, 1):.0f}%) | {c} | ${cost(p, c, k):.3f} |")
    print(f"tổng ${tot:.3f}, mỗi mẫu giữ ${tot / max(len(kept), 1):.4f}, ước full 1000 mẫu giữ ${1000 * tot / max(len(kept), 1):.1f}")

    print("\n## rò rỉ")
    print("tool app unseen:", sum(c["name"].split(".")[0] in UNSEEN for r in kept for c in r["label"]["tool_calls"]),
          "| app unseen trong installed_apps:", sum(bool(set(r["context"]["installed_apps"]) & UNSEEN) for r in kept))
    dev = {fold(r["audio_text"]) for f in ("dev_seen", "dev_unseen") for r in read_jsonl(BASELINE / "splits" / f"{f}.jsonl")}
    print("câu trùng nguyên văn dev:", sum(fold(r["audio_text"]) in dev for r in gen if r.get("audio_text")),
          "| trùng train:", sum(fold(r["audio_text"]) in {fold(t["audio_text"]) for t in train} for r in kept))
    dg = [grams(r["audio_text"]) for f in ("dev_seen", "dev_unseen") for r in read_jsonl(BASELINE / "splits" / f"{f}.jsonl")]
    print("mẫu giữ gần trùng dev (Jaccard 3-gram ≥ 0.5):", sum(any(jaccard(grams(r["audio_text"]), g) >= .5 for g in dg) for r in kept))
    print("ToolEnv/mẫu nền ngoài train_sft:", sum(r["distill"]["base_id"] not in {t["id"] for t in train} for r in kept))


if __name__ == "__main__":
    main()
