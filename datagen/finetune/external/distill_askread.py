"""Data nhắm 2 lỗi của 4B: không hỏi lại khi thiếu tham số bắt buộc (ask) và ghi khi chưa đọc (rw).

Chạy từ finetune/external, ZAIC_DATA_ROOT trỏ tới data train, key trong .env:
    python -X utf8 external/distill_askread.py gen [--limit 20]     # sinh câu, ra data/distill/askread/req_{ask,rw}.jsonl
    (cd baseline) distill_solve.py: req_ask 1 lần (ask/r1), req_rw 2 lần (rw/r1, rw/r2 --temperature 0.6 --seed 4321)
    python -X utf8 external/distill_askread.py build                # ra askread_auto.jsonl + review.txt để đọc tay
    python -X utf8 external/distill_askread.py final                # áp qc_decisions.json, ra askread_qc.jsonl

ask: mẫu exec train_sft, call ghi cuối W có tham số bắt buộc P mà gold nói ra trong câu (không lấy từ kết quả đọc, hồ sơ).
DeepSeek viết lại câu bỏ thông tin P. Lời giải theo luật: các call của gold trước W, rồi sys.ask_missing_info(W, [P]).
Kiểm: thầy DeepSeek giải câu mới trên ToolEnv phải hỏi đúng (W, [P]) và ra cùng state hash với lời giải luật.
rw: khung train_sft có call đọc trước call ghi đầu, distill_gen sinh biến thể (đổi đối tượng/giá trị), thầy giải 2 lần;
giữ khi qua lọc máy của distill_filter và thầy có đủ các tool đọc của gold nền trước call ghi đầu.
Không đọc dev_seen/dev_unseen/public_test. Bỏ mọi nền có tool của app unseen (cả history), kiểm lại ở đầu ra.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from distill_gen import OUT as DOUT, hist_view, klass, make_focus_jobs, req_sample, run_one
from distill_filter import grams, jaccard, mech_reason, to_sample, trace_of
from synth import ASK, UNSEEN, WAIT, Api, Base, fold, parse_json
from src.env import open_env, replay
from src.prompt import dumps

OUT = DOUT / "askread"
# tham số mà gold train_sft từng hỏi lại do thiếu thông tin (không phải chọn ID)
ASK_PARAMS = {"time", "start", "amount", "date", "steps", "threshold_kwh", "vehicle", "dropoff", "address", "to",
              "times", "type", "term_months", "content"}
CONTENT_TOOLS = {"sms.send", "chat_ott.send_message"}  # content: chỉ nội dung tin nhắn (gold chưa có mẫu, thầy kiểm)
CAP_ASK = 50   # tối đa mẫu mỗi (tool, tham số)
DUP = .7      # Jaccard 3-gram từ: bỏ câu gần trùng trong tập
CAP_RW = 6     # tối đa khung mỗi chuỗi tool đọc→ghi
ASK_EX = [("Em ơi, chuyển ít tiền qua ví cho Huy giúp chị nha.", "ewallet.transfer", "amount"),
          ("Nhắc em đi họp với nha.", "reminders.create", "time"),
          ("Mai bạn đặt báo thức gọi mình dậy nhé.", "alarm.create", "time"),
          ("Ừ, vậy em tạo giúp anh cái lịch Kế hoạch ra mắt vào thứ bảy này nhé.", "calendar.create_event", "start"),
          ("Mười ngàn bước khó quá, em hạ target mỗi ngày xuống chút giùm anh.", "fitness.set_goal", "steps")]


def unseen_hit(s, apps=True) -> list[str]:
    """Tên tool/app unseen có trong mẫu: call của label, history, ask.tool_name, installed_apps (apps=False: bỏ qua
    installed_apps của mẫu nền, req_sample xoá app unseen khỏi đó trước khi gửi)."""
    calls = list(s["label"]["tool_calls"]) + [c for t in s.get("history") or [] for c in t.get("tool_calls") or []]
    names = [c["name"] for c in calls] + [c["arguments"].get("tool_name") or "" for c in calls if c["name"] == ASK]
    names += list(s["context"]["installed_apps"]) if apps else []
    return [n for n in names if n and n.split(".")[0] in UNSEEN]


def found(v, blob):
    """Giá trị tham số có trong kết quả tool / hồ sơ (tức tra được, không phải người dùng nói ra)."""
    if isinstance(v, list):
        return bool(v) and all(found(x, blob) for x in v)
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return re.search(rf"(?<![\d.]){v}(?![\d])", blob) is not None
    return isinstance(v, str) and v in blob


def ask_jobs(base, rows):
    """Tối đa 2 job mỗi nền (id _a, _a2), mỗi job 1 call ghi đích khác nhau, ưu tiên call ghi cuối. Call ghi đích ở giữa
    thì các call sau giữ nguyên thứ tự, ask dời xuống cuối; bỏ nếu call sau dùng ID từ kết quả của call đích."""
    jobs, cap = [], Counter()
    for r in rows:
        tc, tr = r["label"]["tool_calls"], r["label"]["tool_results"]
        if klass(r) != "exec":
            continue
        k = 0
        for i in reversed([i for i, c in enumerate(tc) if base.kind(c["name"]) == "write"]):
            c = tc[i]
            later = json.dumps([x["arguments"] for x in tc[i + 1:]], ensure_ascii=False)
            ids = re.findall(r'"id": "([^"]+)"', json.dumps(tr[i], ensure_ascii=False))
            if any(f'"{x}"' in later for x in ids):
                continue
            blob = json.dumps([tr[:i] + tr[i + 1:], [t.get("tool_results") for t in r["history"]],
                               r["context"]["user_profile"]], ensure_ascii=False)
            req = base.specs[c["name"]]["parameters"].get("required") or []
            ps = [p for p in req if p in ASK_PARAMS and p in c["arguments"] and not found(c["arguments"][p], blob)
                  and (p != "content" or c["name"] in CONTENT_TOOLS)
                  and cap[(c["name"], p)] < (CAP_ASK // 2 if p == "content" else CAP_ASK)]
            if ps:
                cap[(c["name"], ps[0])] += 1
                k += 1
                jobs.append({"id": r["id"] + ("_a" if k == 1 else "_a2"), "base": r, "tool": c["name"], "param": ps[0],
                             "prefix": tc[:i] + tc[i + 1:], "target": i})
            if k == 2:
                break
    return jobs


def ask_prompt(base, j):
    b, c = j["base"], j["base"]["label"]["tool_calls"][j["target"]]
    desc = base.specs[j["tool"]]["parameters"]["properties"][j["param"]].get("description") or ""
    system = (
        "Bạn sửa câu nói của người dùng để làm dữ liệu huấn luyện trợ lý giọng nói tiếng Việt (người dùng nói, trợ lý gọi "
        "tool trên điện thoại). Bạn nhận câu gốc và call tool trợ lý đã gọi cho nó. Viết lại câu để BỎ thông tin ứng với "
        f"tham số `{j['param']}` của `{j['tool']}`: người nghe không thể biết giá trị đó từ câu, lịch sử hay ngữ cảnh, nên "
        "trợ lý phải hỏi lại.\n"
        "- Giữ nguyên MỌI chi tiết khác: người, mục, giờ, số tiền, nội dung, điều kiện, các yêu cầu khác trong câu.\n"
        "- Giữ giọng, phương ngữ, cách xưng hô, độ dài tương tự. Sửa ít nhất có thể: bỏ hẳn chi tiết đó hoặc thay bằng "
        "cách nói mơ hồ tự nhiên (vd 'chút tiền', 'ít tiền'). Không thêm thông tin mới, không thêm câu hỏi.\n"
        "- Không được để lại gợi ý suy ra được giá trị (vd 'như mọi khi', 'bằng hôm trước', một con số khác).\n"
        "- Nếu bỏ chi tiết đó làm câu vô nghĩa, không tự nhiên, hoặc lịch sử hội thoại đã nói rõ giá trị: possible = false.\n"
        "Ví dụ câu thật thiếu thông tin (trợ lý hỏi lại tham số trong ngoặc):\n"
        + "\n".join(f"- {t} ({n}: {p})" for t, n, p in ASK_EX) +
        "\nTrả về đúng 1 JSON: {\"possible\": true/false, \"audio_text\": \"câu đã sửa\"}")
    user = ("Giờ hiện tại: " + b["context"]["current_time"] + "\nLịch sử (các lượt cuối): " + dumps(hist_view(b["history"])[-4:])
            + "\nCâu gốc: " + b["audio_text"] + "\nCall cần bỏ thông tin: " + c["name"] + dumps(c["arguments"])
            + f"\nTham số bỏ: {j['param']} = {dumps(c['arguments'][j['param']])} ({desc[:150]})")
    if j["id"].endswith("b"):
        system = system.replace("Sửa ít nhất có thể:", "Diễn đạt lại cả câu theo cách khác (đổi trật tự, từ ngữ) nhưng giữ nghĩa;")
    return system, user


def ask_one(base, api, j, seen):
    rec = {"id": j["id"], "kind": "ask", "base_id": j["base"]["id"], "tool": j["tool"], "param": j["param"], "usage": []}
    try:
        text, u = api.post(*ask_prompt(base, j), 0.7)
        rec["usage"].append(u)
        o = parse_json(text)
        rec["audio_text"] = (o.get("audio_text") or "").strip()
        rec["reason"] = (None if o.get("possible") is True else "không bỏ được")
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as e:
        rec["reason"] = f"sinh hỏng: {type(e).__name__}"
        return rec
    if not rec["reason"] and (len(rec["audio_text"]) < 8 or fold(rec["audio_text"]) in seen
                              or fold(rec["audio_text"]) == fold(j["base"]["audio_text"])):
        rec["reason"] = "câu rỗng/trùng"
    return rec


def rw_bases(base, rows):
    """Khung exec có call đọc trước call ghi đầu và call ghi đầu dùng giá trị (ID, tên) lấy từ kết quả đọc, tối đa CAP_RW khung mỗi chuỗi tool tới call ghi đầu."""
    by, out = {}, []
    for r in rows:
        tc = r["label"]["tool_calls"]
        w = [i for i, c in enumerate(tc) if base.kind(c["name"]) == "write"]
        reads = json.dumps(r["label"]["tool_results"][:w[0]] if w else [], ensure_ascii=False)
        dep = w and any(isinstance(v, str) and len(v) >= 3 and f'"{v}"' in reads for v in tc[w[0]]["arguments"].values())
        if klass(r) == "exec" and dep and any(base.kind(c["name"]) == "read" for c in tc[:w[0]]):
            by.setdefault(tuple(c["name"] for c in tc[:w[0] + 1]), []).append(r["id"])
    rng = random.Random("askread-rw")
    for ids in by.values():
        out += rng.sample(ids, min(CAP_RW, len(ids)))
    return sorted(out)


def usage_cost(us):
    cost = 0.0
    for u in us:
        cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
        cost += ((u.get("prompt_tokens", 0) - cached) * .10 + cached * .003 + u.get("completion_tokens", 0) * .35) / 1e6
    return cost


def cmd_gen(a):
    base = Base()
    rows = [r for r in base.rows if not unseen_hit(r, apps=False)]
    print(f"nền sạch {len(rows)}/{len(base.rows)}")
    rng = random.Random("askread")
    aj = ask_jobs(base, rows)
    aj += [{**j, "id": j["id"] + "b"} for j in aj]  # biến thể 2: diễn đạt lại cả câu
    rng.shuffle(aj)
    rj = make_focus_jobs(base, rw_bases(base, rows), 1, 0, rng)
    if a.limit:
        aj, rj = aj[:a.limit * 6 // 10], rj[:a.limit - a.limit * 6 // 10]
    for j in aj + rj:  # kiểm lần nữa ngay trước khi gửi
        assert not unseen_hit(req_sample(j["base"], j["id"])), j["id"]
    print("ask:", len(aj), dict(Counter((j["tool"], j["param"]) for j in aj).most_common(8)), "| rw:", len(rj))
    seen = {fold(r["audio_text"]) for r in base.rows}
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / "gen.jsonl"
    recs = {r["id"]: r for r in map(json.loads, open(log, encoding="utf-8"))} if log.exists() else {}
    recs = {k: r for k, r in recs.items() if not (r.get("reason") or "").startswith("sinh hỏng")}
    api = Api(a)
    todo = [j for j in aj + rj if j["id"] not in recs]
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        fn = lambda j: ask_one(base, api, j, seen) if "param" in j else {**run_one(base, api, j, seen), "kind": "rw"}  # noqa: E731
        for rec in ex.map(fn, todo):
            recs[rec["id"]] = rec
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
    with open(OUT / "req_ask.jsonl", "w", encoding="utf-8") as f:
        for j in aj:
            r = recs[j["id"]]
            if not r.get("reason"):
                s = {**req_sample(j["base"], j["id"]), "audio_text": r["audio_text"],
                     "distill": {"group": "ask_missing", "klass": "ask", "base_id": j["base"]["id"], "tool": j["tool"],
                                 "param": j["param"], "prefix": j["prefix"]}}
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(OUT / "req_rw.jsonl", "w", encoding="utf-8") as f:
        for j in rj:
            r = recs[j["id"]]
            if not r.get("reason"):
                s = {**req_sample(j["base"], j["id"]), "audio_text": r["audio_text"],
                     "distill": {"group": "read_write", "klass": "exec", "plan": r.get("plan"), "base_id": j["base"]["id"],
                                 "base_calls": [c["name"] for c in j["base"]["label"]["tool_calls"]]}}
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("lý do:", dict(Counter((r["kind"], r.get("reason") or "đạt") for r in recs.values())))
    print(f"chi phí sinh ${usage_cost([u for r in recs.values() for u in r['usage']]):.4f}")


def first_reads(base, calls):
    w = [i for i, c in enumerate(calls) if c["name"] == ASK or base.kind(c["name"]) == "write"]
    return {c["name"] for c in calls[:w[0] if w else len(calls)] if c["name"] != ASK and base.kind(c["name"]) == "read"}


def build_ask(base, root, req):
    d = req["distill"]
    t = trace_of(OUT / "ask" / "r1", req["id"])
    tc = t.get("tool_calls") or []
    if t.get("error") or t.get("stop") != "ask" or not tc or tc[-1]["name"] != ASK:
        return "thầy không hỏi", None
    if tc[-1]["arguments"].get("tool_name") != d["tool"] or tc[-1]["arguments"].get("params") != [d["param"]]:
        return f"thầy hỏi khác: {tc[-1]['arguments']}", None
    env = open_env(root, "train", d["base_id"])
    res = replay(env, d["prefix"])
    if not all(isinstance(r, dict) and r.get("ok") is True for r in res):
        return "lời giải luật bị env từ chối", None
    if env.get_state_hash() != t["state_hash"]:
        return "thầy khác hash lời giải luật", None
    ask = {"name": ASK, "arguments": {"tool_name": d["tool"], "params": [d["param"]]}}
    s = {"id": req["id"], "audio_text": req["audio_text"], "context": req["context"], "history": req.get("history") or [],
         "label": {"tool_calls": d["prefix"] + [ask], "tool_results": res + [WAIT]},
         "distill": {**{k: v for k, v in d.items() if k != "prefix"}, "teacher_calls": [c["name"] for c in tc]}}
    return None, s


def build_rw(base, req):
    t1, t2 = trace_of(OUT / "rw" / "r1", req["id"]), trace_of(OUT / "rw" / "r2", req["id"])
    why = mech_reason(base, req, t1, t2)
    if why:
        return why, None
    s = to_sample(req, t1)
    calls = s["label"]["tool_calls"]
    if klass(s) != "exec" or not any(base.kind(c["name"]) == "write" for c in calls):
        return "không ghi", None
    b = next(r for r in base.rows if r["id"] == req["distill"]["base_id"])
    need = first_reads(base, b["label"]["tool_calls"])
    if not need <= first_reads(base, calls):
        return "thiếu đọc so với gold nền", None
    return None, s


def show(base, s):
    out = [f"### {s['id']}  [{s['distill']['group']}] nền {s['distill']['base_id']}  giờ {s['context']['current_time']}"]
    for t in (s["history"] or [])[-4:]:
        out.append(f"  H {t['role']}: {t.get('audio_text') or t.get('text')}"
                   + (f"  calls={[c['name'] for c in t.get('tool_calls') or []]}" if t.get("tool_calls") else ""))
    b = next(r for r in base.rows if r["id"] == s["distill"]["base_id"])
    out.append(f"  NỀN: {b['audio_text']}")
    out.append(f"  USER: {s['audio_text']}")
    for c, r in zip(s["label"]["tool_calls"], s["label"]["tool_results"]):
        out.append(f"  - {c['name']} {dumps(c['arguments'])}\n      -> {dumps(r)[:600]}")
    return "\n".join(out)


def cmd_build(a):
    base = Base()
    root = os.environ["ZAIC_DATA_ROOT"]
    keep, why = [], Counter()
    for name, fn in (("ask", lambda q: build_ask(base, root, q)), ("rw", lambda q: build_rw(base, q))):
        p = OUT / f"req_{name}.jsonl"
        for req in map(json.loads, open(p, encoding="utf-8")):
            if not (OUT / name / "r1" / "traces" / "train" / f"{req['id']}.json").exists():
                why[(name, "chưa giải")] += 1
                continue
            w, s = fn(req)
            why[(name, (w or "giữ")[:40])] += 1
            if s:
                assert not unseen_hit(s), s["id"]
                keep.append(s)
    for k, v in sorted(why.items()):
        print(f"  {k[0]:4s} {k[1]:42s} {v}")
    with open(OUT / "askread_auto.jsonl", "w", encoding="utf-8") as f:
        for s in keep:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with open(OUT / "review.txt", "w", encoding="utf-8") as f:
        f.write("\n\n".join(show(base, s) for s in keep))
    print("giữ", len(keep), dict(Counter(s["distill"]["group"] for s in keep)))


def cmd_final(a):
    """qc_decisions.json: {id: "drop" | {"calls": [...]}} — calls: lời giải Claude sửa, replay trên ToolEnv."""
    base = Base()
    root = os.environ["ZAIC_DATA_ROOT"]
    dec = json.load(open(OUT / "qc_decisions.json", encoding="utf-8")) if (OUT / "qc_decisions.json").exists() else {}
    out, n, kept = [], Counter(), []
    for s in map(json.loads, open(OUT / "askread_auto.jsonl", encoding="utf-8")):
        d = dec.get(s["id"])
        if d == "drop":
            continue
        if isinstance(d, dict):
            calls = d["calls"]
            env = open_env(root, "train", s["distill"]["base_id"])
            res = [WAIT if c["name"] == ASK else env.call(c["name"], c.get("arguments") or {}) for c in calls]
            assert all(r.get("ok") is True for r in res), (s["id"], res)
            s = {**s, "label": {"tool_calls": calls, "tool_results": res}, "fixed_by": "claude"}
        assert not unseen_hit(s), s["id"]
        g = grams(s["audio_text"])
        if any(jaccard(g, x) >= DUP for x in kept):  # biến thể _b/_a2 hoặc khung train gần giống nhau
            n["trùng"] += 1
            continue
        kept.append(g)
        n[s["distill"]["group"]] += 1
        out.append({**s, "id": f"askread_{s['distill']['group']}_{n[s['distill']['group']]}", "src_id": s["id"]})
    with open(OUT / "askread_qc.jsonl", "w", encoding="utf-8") as f:
        for s in out:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("ra", len(out), dict(n), "claude sửa", sum("fixed_by" in s for s in out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["gen", "build", "final"])
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    {"gen": cmd_gen, "build": cmd_build, "final": cmd_final}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
