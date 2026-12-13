"""Distill bước 4-5: lọc 2 lần giải, giám khảo, đổi trajectory lần 1 thành mẫu ZAIC (reports/DISTILL_PLAN.md mục 3, 9).

    set -a; . ../.env; set +a
    python -X utf8 external/distill_filter.py --tag full --r1 data/distill/full/r1 --r2 data/distill/full/r2 --balance 1000

r1, r2: thư mục ra của distill_solve.py (out.jsonl, traces/train/<id>.json, usage.jsonl).
Giữ: 2 lần dừng bình thường (finish/ask), không call bị chặn/env từ chối/ghi không thực hiện, ask là call cuối và params
1 phần tử, 2 lần cùng state_hash, giám khảo (DeepSeek) chấm đúng, duy nhất, không mơ hồ quá. Nền oos: chỉ giữ khi cả 2
lần không gọi tool. Nền ask (hoặc nhóm hoi_lai): bỏ nếu không lần nào gọi sys.ask_missing_info. Nền exec mà không gọi tool:
bỏ. Bỏ mẫu có trong data/distill/exclude.txt (dòng `<tag> <id yêu cầu>`, đọc tay thấy sai).
--balance N: bỏ trùng (Jaccard 3-gram từ ≥ 0.5 với train_sft và trong tập), rồi lấy mẫu lại theo tầng
(lớp, có history, số call) cho khớp tỉ lệ train_sft, tối đa N mẫu.
Ra data/distill/distill_<tag>.jsonl (id distill_<nhóm>_<n>), data/distill/filter_<tag>.jsonl (lý do từng mẫu, giám khảo,
usage; chạy lại thì không chấm lại mẫu đã có).
"""
from __future__ import annotations

import argparse
import json
import os
import random
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from distill_gen import OUT, cut, env_dir, klass
from synth import ASK, BASELINE, JUDGE_SYS, UNSEEN, WAIT, Api, Base, compact_tool, fold, parse_json
from src.data import read_jsonl
from src.prompt import date_table, dumps, shorten

DONE_STOPS = {"finish", "ask"}
OOS_STOPS = {"finish", "router_oos"}
JUDGE = JUDGE_SYS.replace("Hãy kiểm thật kỹ", (
    "Bạn được xem thêm DỮ LIỆU APP BAN ĐẦU (trước mọi call của lượt này): dùng nó để kiểm có mục khớp mà trợ lý bỏ sót, có "
    "nhiều mục khớp ngang nhau mà trợ lý tự chọn một (lẽ ra phải hỏi), hay có mục duy nhất khớp mà trợ lý lại hỏi. Kết quả "
    "tool là thật do hệ thống chạy, không cần kiểm (3). Trợ lý dừng ngay sau sys.ask_missing_info nên mọi việc làm được phải "
    "làm trước đó.\n"
    "KHÔNG chê trong các trường hợp sau: thiết bị/mục đã ở đúng trạng thái người dùng muốn (vd đèn đã tắt sẵn) nên trợ lý "
    "không gọi call ghi cho nó; có 1 call đọc thừa vô hại (vd tra danh bạ trước khi nhắn tin); thiếu tham số tuỳ chọn.\n"
    "Kiểm riêng: có tham số nào của call ghi (giờ, ngày, số tiền, nội dung, số lượng...) mà trợ lý TỰ ĐIỀN, không có trong "
    "câu nói, lịch sử hay dữ liệu, không suy ra được không? Nếu có thì lẽ ra phải hỏi lại: dung = false.\n"
    "Nếu trợ lý không gọi tool nào (coi là ngoài khả năng): kiểm có tool đã cài (installed_tools) nào làm được yêu cầu không; "
    "có thì dung = false.\nHãy kiểm thật kỹ")).replace(
    "{\"issues\": [\"...\"], \"verdict\": \"ok\" hoặc \"bad\"}",
    "{\"issues\": [\"...\"], \"dung\": true/false, \"duy_nhat\": true/false, \"mo_ho_qua\": true/false, "
    "\"verdict\": \"ok\" hoặc \"bad\"}. dung: chuỗi call đúng và đủ; duy_nhat: không có cách làm khác cũng hợp lý; "
    "mo_ho_qua: câu người dùng mơ hồ hay khó hiểu tới mức người thật cũng không biết làm gì")
assert JUDGE.count("KHÔNG chê") == 1 and "dung\": true/false" in JUDGE


def trace_of(d, sid):
    return json.load(open(Path(d) / "traces" / os.environ.get("ZAIC_SPLIT", "train") / f"{sid}.json", encoding="utf-8"))


def calls_results(t):
    """(call, kết quả) theo thứ tự call đã vào env: bỏ call bị chặn trước env và call đọc lấy từ cache."""
    out = []
    for st in t["steps"]:
        for i, (c, v, r) in enumerate(zip(st["calls"], st["validate"], st["results"])):
            if v["ok"] and i not in st.get("cached", []):
                out.append((c, WAIT if c["name"] == ASK else r))
    return out


def base_klass(req):
    d = req["distill"]
    return d.get("klass") or ("ask" if d["group"] == "hoi_lai" else "exec")  # pilot không ghi klass


def mech_reason(base, req, t1, t2):
    """Lý do loại không cần LLM, hoặc None."""
    k = base_klass(req)
    if k == "oos":
        if t1.get("error") or t2.get("error") or t1["tool_calls"] or t2["tool_calls"]:
            return "nền oos mà có gọi tool / lỗi"
        if t1.get("stop") not in OOS_STOPS or t2.get("stop") not in OOS_STOPS:
            return f"oos dừng bất thường: {t1.get('stop')}/{t2.get('stop')}"
        return None
    for key, t in (("r1", t1), ("r2", t2)):
        if t.get("error") or t.get("stop") not in DONE_STOPS:
            return f"{key} dừng bất thường: {t.get('stop') or t.get('error', '')[:30]}"
    for st in t1["steps"]:
        if st.get("parse_errors"):
            return "parse lỗi"
        if not all(v["ok"] for v in st["validate"]):
            return "call bị chặn/validate lỗi"
    calls = t1["tool_calls"]
    if not calls:
        return "oos (không gọi tool)"
    if k == "ask" and not any(c["name"] == ASK for t in (t1, t2) for c in t["tool_calls"]):
        return "nền ask mà 2 lần không hỏi"
    pairs = calls_results(t1)
    if [c["name"] for c, _ in pairs] != [c["name"] for c in calls]:
        return "không khớp call/kết quả trace"
    for c, r in pairs:
        if c["name"].split(".")[0] in UNSEEN:
            return "tool app unseen"
        if not isinstance(r, dict) or r.get("ok") is not True:
            return "env từ chối"
        if c["name"] != ASK and base.kind(c["name"]) == "write" and r.get("done") is False:
            return "ghi không thực hiện (done=false)"
    asks = [i for i, c in enumerate(calls) if c["name"] == ASK]
    if asks and (asks != [len(calls) - 1] or len(calls[-1]["arguments"].get("params") or []) != 1):
        return "ask không phải call cuối / params sai"
    if t1["state_hash"] != t2["state_hash"]:
        return "2 lần khác hash"
    return None


def to_sample(req, t1):
    pairs = calls_results(t1)
    return {"id": req["id"], "audio_text": req["audio_text"], "context": req["context"], "history": req.get("history") or [],
            "label": {"tool_calls": [c for c, _ in pairs], "tool_results": [r for _, r in pairs]},
            "distill": {**req["distill"], "base_id": req["distill"].get("base_id") or req["id"]}}


def judge_prompt(base, s):
    names = {c["name"] for c in s["label"]["tool_calls"]} | {c["arguments"].get("tool_name")
                                                             for c in s["label"]["tool_calls"] if c["name"] == ASK}
    tools = [compact_tool(base.specs[n]) for n in sorted(n for n in names if n in base.specs)]
    apps = s["context"]["installed_apps"]
    state = json.load(open(env_dir() / s["distill"]["base_id"] / "state.json", encoding="utf-8"))
    ctx = {**{k: v for k, v in s["context"].items() if k != "installed_apps"},
           "installed_tools": [t for v in apps.values() for t in v["tools"]],
           "dates": date_table(s["context"]["current_time"])}
    hist = [{k: v for k, v in t.items() if k in ("role", "audio_text", "text", "tool_calls")} for t in s["history"]]
    steps = [{"call": c, "result": shorten(r, 20, filter_items=False)}
             for c, r in zip(s["label"]["tool_calls"], s["label"]["tool_results"])]
    return ("Ngữ cảnh: " + dumps(ctx) + "\n\nDữ liệu app ban đầu: " + dumps({a: cut(v) for a, v in state.items() if a in apps})
            + "\n\nSchema các tool được gọi:\n" + "\n".join(dumps(t) for t in tools)
            + "\n\nLịch sử: " + dumps(hist) + "\n\nNgười dùng nói: " + s["audio_text"] + "\n\nChuỗi call của trợ lý:\n"
            + ("\n".join(dumps(x) for x in steps) or "(không gọi tool, trả lời là ngoài khả năng)"))


def judge(base, api, s):
    rec = {"usage": []}
    try:
        for attempt in range(2):
            text, u = api.post(JUDGE, judge_prompt(base, s), 0)
            rec["usage"].append(u)
            try:
                rec["judge"] = parse_json(text)
                break
            except ValueError:
                if attempt:
                    raise
        j = rec["judge"]
        if j.get("verdict") != "ok" or j.get("dung") is False or j.get("duy_nhat") is False or j.get("mo_ho_qua") is True:
            rec["reason"] = "giám khảo chê"
    except (ValueError, RuntimeError) as e:
        rec["reason"] = f"giám khảo lỗi: {type(e).__name__}"
    return rec


# ---------- bỏ trùng, cân phân bố ----------

def grams(t):
    w = fold(t).split()
    return {tuple(w[i:i + 3]) for i in range(len(w) - 2)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def dedupe(rows, train):
    """Bỏ mẫu có Jaccard 3-gram từ ≥ 0.5 với câu train_sft hoặc với mẫu đã giữ trước nó."""
    tg = [grams(r["audio_text"]) for r in train]
    kept, kg, n_train, n_self = [], [], 0, 0
    for r in rows:
        g = grams(r["audio_text"])
        if any(jaccard(g, x) >= .5 for x in tg):
            n_train += 1
        elif any(jaccard(g, x) >= .5 for x in kg):
            n_self += 1
        else:
            kept.append(r)
            kg.append(g)
    return kept, n_train, n_self


def stratum(r):
    n = len(r["label"]["tool_calls"])
    return klass(r), bool(r["history"]), min(n, 5)


def balance(rows, train, n_max, rng):
    """Lấy mẫu lại theo tầng (lớp, có history, số call cắt ở 5) cho khớp tỉ lệ train: tầng thiếu giữ hết, tầng thừa bốc
    ngẫu nhiên. Chọn tổng N lớn nhất (≤ n_max) sao cho mọi tầng có đủ mẫu, trừ phần thiếu không bù được."""
    p = Counter(map(stratum, train))
    tot = sum(p.values())
    pool = {}
    for r in rows:
        pool.setdefault(stratum(r), []).append(r)
    for v in pool.values():
        rng.shuffle(v)

    def take(n):
        return {s: min(len(pool.get(s, [])), round(p[s] / tot * n)) for s in p}

    n = n_max
    while n > 1 and sum(take(n).values()) > n_max:
        n -= 1
    best = n
    for m in range(n + 1, 20 * n_max):  # nâng n: tầng đủ mẫu tăng tiếp, tầng thiếu đã giữ hết
        if sum(take(m).values()) > n_max:
            break
        best = m
    q = take(best)
    return [r for s in p for r in pool.get(s, [])[:q[s]]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--r1", required=True)
    ap.add_argument("--r2", required=True)
    ap.add_argument("--balance", type=int, help="bỏ trùng + cân theo train_sft, tối đa N mẫu")
    ap.add_argument("--out-dir", type=Path, default=OUT, help="thư mục req_<tag>/distill_<tag>/filter_<tag> (c4: data/distill/c4)")
    a = ap.parse_args()
    out_dir = a.out_dir

    base = Base()
    reqs = read_jsonl(out_dir / f"req_{a.tag}.jsonl")
    ex_path = out_dir / "exclude.txt"
    exclude = {tuple(x.split("#")[0].split()[:2]) for x in open(ex_path, encoding="utf-8")} if ex_path.exists() else set()
    log_path = out_dir / f"filter_{a.tag}.jsonl"
    old = {r["id"]: r for r in read_jsonl(log_path)} if log_path.exists() else {}
    recs, todo = {}, []
    for req in reqs:
        t1, t2 = trace_of(a.r1, req["id"]), trace_of(a.r2, req["id"])
        rec = {"id": req["id"], "group": req["distill"]["group"], "klass": base_klass(req),
               "hash_same": t1["state_hash"] == t2["state_hash"],
               "reason": "exclude.txt" if (a.tag, req["id"]) in exclude else mech_reason(base, req, t1, t2)}
        recs[req["id"]] = rec
        if not rec["reason"]:
            rec["sample"] = to_sample(req, t1)
            rec["skeleton_same"] = ([c["name"] for c in rec["sample"]["label"]["tool_calls"]] ==
                                    req["distill"].get("base_calls"))
            prev = old.get(req["id"]) or {}
            if "judge" in prev:
                rec.update(judge=prev["judge"], usage=prev["usage"], reason=prev.get("reason"))
            else:
                todo.append(rec)
    print(f"{len(reqs)} yêu cầu, {sum(not r['reason'] for r in recs.values())} qua lọc máy, {len(todo)} cần chấm", flush=True)
    if todo:
        api = Api(a)
        with ThreadPoolExecutor(a.workers) as ex:
            for rec, j in zip(todo, ex.map(lambda r: judge(base, api, r["sample"]), todo)):
                rec.update(j)
    good = [r["sample"] for r in recs.values() if not r["reason"]]
    if a.balance:
        train = read_jsonl(BASELINE / "splits" / "train_sft.jsonl")
        good, n_train, n_self = dedupe(good, train)
        print(f"bỏ trùng Jaccard ≥ 0.5: {n_train} với train, {n_self} trong tập", flush=True)
        dd = {s["id"] for s in good}
        for r in recs.values():
            if not r["reason"] and r["id"] not in dd:
                r["reason"] = "trùng (Jaccard 3-gram)"
        bal = balance(good, train, a.balance, random.Random(f"balance-{a.tag}"))
        bb = {s["id"] for s in bal}
        for r in recs.values():
            if not r["reason"] and r["id"] not in bb:
                r["reason"] = "cân phân bố (thừa tầng)"
        good = [s for s in good if s["id"] in bb]
    with open(log_path, "w", encoding="utf-8") as f:
        for r in recs.values():
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n, out = Counter(), []
    for s in good:
        g = s["distill"]["group"]
        n[g] += 1
        out.append({**s, "id": f"distill_{g}_{n[g]}"})
    with open(out_dir / f"distill_{a.tag}.jsonl", "w", encoding="utf-8") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"giữ {len(out)} -> distill_{a.tag}.jsonl", dict(n))
    for (g, w), k in sorted(Counter((r["group"], r["reason"] or "giữ") for r in recs.values()).items()):
        print(f"  {g:10s} {w:40s} {k}")


if __name__ == "__main__":
    main()
