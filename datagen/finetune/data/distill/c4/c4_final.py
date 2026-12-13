"""c4 bước cuối: gộp mẫu đã lọc, áp sửa của Claude QC, replay kiểm lại, bỏ trùng, đổi id, thống kê.

    export ZAIC_DATA_ROOT=$PWD/finetune/data/distill/c4/root ZAIC_SPLIT=public_test
    python -X utf8 finetune/data/distill/c4/c4_final.py distill_p.jsonl distill_a.jsonl distill_b.jsonl

qc_fixes.json: {id yêu cầu: "drop" | {"tool_calls": [...], "note": "..."}}; mẫu sửa được đánh dấu fixed_by: claude.
Replay mọi mẫu 2 lần trên env tự sinh: call nào ok != true, ghi done=false, hoặc 2 lần khác hash thì bỏ.
Ra c4_qc.jsonl (format như distill_full_qc.jsonl, id c4_<app>_<n>) và c4_stats.json.
"""
from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "external"))
sys.path.insert(0, str(HERE / "root" / "public_test"))
from distill_filter import dedupe  # noqa: E402
from synth import ASK, UNSEEN, WAIT  # noqa: E402
from common import BASELINE  # noqa: E402
from zaic_tools import ToolEnv  # noqa: E402

KIND = {t["name"]: t["kind"] for a in json.load(open(HERE / "root" / "public_test" / "public_test_tools_catalog.json",
                                                        encoding="utf-8"))["apps"] for t in a["tools"]}
NEW = {"ecommerce", "event_tickets", "grocery", "habit_tracker", "pantry", "parking", "public_transit", "recipes", "stocks",
       "train_bus_tickets", "translator"}


def replay(s):
    env = ToolEnv("public_test", s["distill"]["base_id"], root=HERE / "root")
    res = []
    for c in s["label"]["tool_calls"]:
        r = env.call(c["name"], c["arguments"])
        if c["name"] == ASK:
            r = WAIT
        elif r.get("ok") is not True or (KIND.get(c["name"]) == "write" and r.get("done") is False):
            return None, None, f"call lỗi: {c['name']} {str(r)[:80]}"
        res.append(r)
    return res, env.get_state_hash(), None


def check(s):
    calls = s["label"]["tool_calls"]
    names = [c["name"] for c in calls] + [c["name"] for t in s["history"] for c in t.get("tool_calls") or []]
    if any(n.split(".")[0] in UNSEEN for n in names):
        return "tool app unseen"
    asks = [i for i, c in enumerate(calls) if c["name"] == ASK]
    if asks and (asks != [len(calls) - 1] or len(calls[-1]["arguments"].get("params") or []) != 1):
        return "ask sai quy ước"
    if not calls:
        return "không call"
    if not any(n.split(".")[0] in NEW for n in names + [c["arguments"].get("tool_name") or "" for c in calls if c["name"] == ASK]):
        return "không dùng app mới"
    return None


def main():
    fixes_p = HERE / "qc_fixes.json"
    fixes = json.load(open(fixes_p, encoding="utf-8")) if fixes_p.exists() else {}
    rows = [json.loads(x) for p in sys.argv[1:] for x in open(HERE / p, encoding="utf-8")]
    why, kept = Counter(), []
    for s in rows:
        rid = s["distill"]["base_id"]
        f = fixes.get(rid)
        if f == "drop":
            why["Claude QC loại"] += 1
            continue
        if f:
            s["label"]["tool_calls"] = f["tool_calls"]
            s["fixed_by"] = "claude"
            s["distill"]["qc_note"] = f.get("note")
        res, h, err = replay(s)
        res2, h2, _ = replay(s)
        err = err or (h != h2 and "replay khác hash") or check(s)
        if err:
            why[err.split(":")[0]] += 1
            continue
        s["label"]["tool_results"] = res
        s["distill"]["state_hash"] = h
        kept.append(s)
    train = [json.loads(x) for x in open(BASELINE / "splits" / "train_sft.jsonl", encoding="utf-8")]
    kept, n_train, n_self = dedupe(kept, train)
    why["trùng train"], why["trùng trong tập"] = n_train, n_self
    n, out = Counter(), []
    for s in kept:
        g = s["distill"]["group"]
        n[g] += 1
        out.append({**s, "id": f"c4_{g}_{n[g]}"})
    with open(HERE / "c4_qc.jsonl", "w", encoding="utf-8") as fo:
        fo.writelines(json.dumps(s, ensure_ascii=False) + "\n" for s in out)

    def kl(s):
        tc = s["label"]["tool_calls"]
        return "ask" if tc[-1]["name"] == ASK else "exec"
    stats = {"total": len(out), "loai": dict(why),
             "class": dict(Counter(kl(s) for s in out)),
             "multi_turn": sum(bool(s["history"]) for s in out),
             "fixed_by_claude": sum(s.get("fixed_by") == "claude" for s in out),
             "by_focus_app": dict(Counter(s["distill"]["group"] for s in out)),
             "by_focus_app_class": {f"{g}/{k}": v for (g, k), v in sorted(Counter((s["distill"]["group"], kl(s)) for s in out).items())},
             "samples_using_app": dict(Counter(a for s in out for a in {c["name"].split(".")[0] for c in s["label"]["tool_calls"]}
                                               if a in NEW)),
             "tool_counts": dict(sorted(Counter(c["name"] for s in out for c in s["label"]["tool_calls"]
                                                if c["name"].split(".")[0] in NEW).items())),
             "mixed_with_seen_app": sum(any(c["name"].split(".")[0] not in NEW | {"sys"} for c in s["label"]["tool_calls"])
                                        for s in out)}
    json.dump(stats, open(HERE / "c4_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
