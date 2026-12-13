"""c4 bước 2: DeepSeek viết câu người dùng cho env tự sinh (make_env.py), nhắm 11 app mới của public_test.

    set -a; . ./.env; set +a
    export ZAIC_DATA_ROOT=$PWD/finetune/data/distill/c4/root ZAIC_SPLIT=public_test
    python -X utf8 finetune/data/distill/c4/c4_gen.py --tag a [--limit 20]                 # lượt đơn
    python -X utf8 finetune/data/distill/c4/c4_gen.py --tag b --followup c4/distill_a.jsonl --r1 c4/a/r1   # lượt 2

Lượt đơn: mỗi env 1 yêu cầu; tool đích của app mới xoay vòng (tool ghi gấp đôi), 45% ghép thêm 1 việc ở app đã thấy,
lớp exec/ask theo tỉ lệ --ask. --followup: từ mẫu đã qua lọc, dựng env mới = state sau lượt 1 (id `<id>_t2`), history =
lượt 1 (câu user + call + kết quả + câu trả lời do DeepSeek viết), DeepSeek viết lượt 2 nối tiếp
(lượt 1 hỏi lại thì lượt 2 là câu trả lời). Ra c4/gen_<tag>.jsonl (log, usage) và c4/req_<tag>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "external"))
from synth import ASK, Api, compact_tool, fold, parse_json  # noqa: E402
from synth_rewrite import persona as rw_persona, style_of  # noqa: E402
from distill_gen import check_text, cut, hist_view  # noqa: E402
from common import BASELINE  # noqa: E402
from src.prompt import SYSTEM, date_table, dumps  # noqa: E402
from make_env import ENV_OUT, NEW  # noqa: E402

CAT = json.load(open(HERE / "root" / "public_test" / "public_test_tools_catalog.json", encoding="utf-8"))
SPECS = {t["name"]: t for a in CAT["apps"] for t in a["tools"]}
TRAIN = [json.loads(x) for x in open(BASELINE / "splits" / "train_sft.jsonl", encoding="utf-8")]

KLASS = {
    "exec": "Trợ lý làm trọn được yêu cầu bằng tool, không cần hỏi lại. Đáp án phải DUY NHẤT: đủ chi tiết (tên mục, số "
            "lượng, giờ, ngày...) để chỉ có 1 cách làm đúng; mục được nhắc phải khớp đúng 1 mục trong dữ liệu.",
    "ask": "Yêu cầu THIẾU đúng 1 thông tin bắt buộc mà trợ lý không tra được (vd số lượng vé, ngày đi, giờ, số tiền, nội dung), "
           "HOẶC lời nói khớp NGANG NHAU với từ 2 mục trong dữ liệu (2 sản phẩm cùng loại, 2 chuyến cùng ngày...). Trợ lý đúng "
           "sẽ làm phần làm được (tra cứu, các việc khác) rồi hỏi lại đúng 1 tham số bằng sys.ask_missing_info ở cuối. Người dùng "
           "chỉ vô tình không nói chi tiết đó (như người thật quên), KHÔNG nói kiểu 'chưa biết bao nhiêu', 'chưa chốt'.",
}
FLAVOR = ["có số lượng hoặc số tiền cụ thể", "dùng ngày giờ tương đối (mai, thứ bảy này, tối nay, tuần sau...)",
          "có điều kiện nếu... thì... với ngưỡng rõ ràng", "nhắc mã (mã cổ phiếu, mã chuyến, tên sản phẩm có model)",
          "câu ngắn, nói trống không", "có từ đệm, nói hơi lủng củng như nói thật", "nêu lý do/hoàn cảnh trước rồi mới nhờ"]


def tool_view(n):
    return compact_tool(SPECS[n])


def examples(rng, k=4):
    """Câu train thật kèm gold: học quy ước (đọc trước khi ghi, hỏi lại, tham số)."""
    pool = [r for r in TRAIN if r["label"]["tool_calls"]]
    asks = [r for r in pool if r["label"]["tool_calls"][-1]["name"] == ASK]
    out = rng.sample(pool, k - 1) + rng.sample(asks, 1)
    return "\n".join(f"- \"{r['audio_text']}\" -> " + dumps([c["name"] + dumps(c["arguments"]) for c in r["label"]["tool_calls"]])
                     for r in out)


def pick_target(env, rng, counts):
    focus = env["focus"]
    tools = env["context"]["installed_apps"][focus]["tools"]
    w = [2 if SPECS[t]["kind"] == "write" else 1 for t in tools]
    # ưu tiên tool ít được chọn để phủ đủ
    w = [x / (1 + counts[t]) for x, t in zip(w, tools)]
    t = rng.choices(tools, w)[0]
    counts[t] += 1
    return t


def prompt(env, state, job, rng, hist=None):
    apps = env["context"]["installed_apps"]
    tools = [tool_view(t) for a in apps.values() for t in a["tools"]]
    ref = rng.choice(TRAIN)["audio_text"]
    voice = [x for x in rw_persona(style_of(ref), ref).splitlines() if x.startswith("- ")]
    task = [f"- LỚP: {KLASS[job['klass']]}"]
    if job.get("target"):
        task.append(f"- Việc chính dùng app {env['focus']}, cần tới tool {job['target']} (trợ lý sẽ phải gọi nó, hoặc hỏi lại "
                    "tham số của nó nếu lớp là hỏi lại). Nếu dữ liệu không có mục hợp lý cho tool này (vd chưa có vé để huỷ), chọn tool "
                    "khác của app đó.")
    if job.get("combo"):
        task.append(f"- Ghép thêm 1 việc liên quan dùng app {job['combo']} (vd nhắn ai đó, đặt nhắc, ghi lịch, ghi chú...), "
                    "nối tự nhiên trong cùng câu.")
    task.append(f"- Phong cách: {job['flavor']}.")
    if hist:
        task.insert(0, "- Đây là LƯỢT 2: câu mới nối tiếp lịch sử bên dưới một cách tự nhiên (có thể dùng 'cái đó', 'chuyến "
                       "đó', 'thêm', 'còn'...). " + ("Lượt trước trợ lý đã hỏi lại thông tin thiếu: lượt này người dùng TRẢ LỜI "
                                                     "câu hỏi đó (ngắn), trợ lý sẽ làm nốt việc." if job.get("answer") else ""))
    system = (
        "Bạn tạo dữ liệu huấn luyện cho trợ lý giọng nói tiếng Việt: người dùng nói, trợ lý gọi tool trên điện thoại. "
        "Bạn chỉ viết CÂU NGƯỜI DÙNG NÓI; trợ lý khác sẽ tự giải bằng tool. Quy tắc của trợ lý:\n<<<\n"
        + SYSTEM.replace("\n\nNgữ cảnh: ", "") + "\n>>>\n\nVí dụ câu thật và chuỗi call đúng (chỉ để hiểu quy ước, KHÔNG chép):\n"
        + examples(rng) + "\n\nYêu cầu cho câu mới:\n" + "\n".join(task) + "\n"
        "- Dựa trên DỮ LIỆU APP THẬT bên dưới (tên sản phẩm, sự kiện, bãi đỗ, trạm, chuyến, mã cổ phiếu, món...). Không nêu "
        "ID nội bộ (prod_123, ev_45...), tên tool, tên khoá JSON; gọi mục bằng tên đời thường hoặc mã người dùng biết (mã cổ "
        "phiếu FPT, tàu SE3). Ngày giờ tính từ current_time; bảng dates cho biết thứ của từng ngày. Nếu có điều kiện, chọn "
        "ngưỡng sao cho đúng/sai RÕ RÀNG.\n"
        "- Chỉ nêu chi tiết ứng với tham số có trong schema tool; không đòi việc mà tool không làm được. Yêu cầu phải là "
        "việc người thật hay nhờ, hợp lý (không vừa đặt vừa huỷ cùng lúc, không mơ hồ kiểu 'xem một cái', không tự nói "
        "là mình chưa biết/chưa chốt điều gì).\n"
        "Giọng nói (lấy giọng, KHÔNG lấy nội dung):\n" + "\n".join(voice) + "\n\n"
        "Trả về đúng 1 JSON, không giải thích ngoài JSON: {"
        + ("\"assistant_text\": \"1 câu trợ lý đã trả lời ở lượt trước, dựa trên call và kết quả của lượt đó (nếu lượt đó hỏi "
           "lại thì là câu hỏi lại)\", " if hist else "")
        + "\"plan\": \"1-2 câu: dữ liệu nào dùng, trợ lý đúng sẽ gọi những tool gì\", \"audio_text\": \"câu người dùng nói\"}")
    ctx = {**{k: v for k, v in env["context"].items() if k != "installed_apps"}, "dates": date_table(env["context"]["current_time"])}
    user = ("Ngữ cảnh: " + dumps(ctx) + "\n\nTool đã cài:\n" + "\n".join(dumps(t) for t in tools) +
            "\n\nDữ liệu app hiện tại:\n" + dumps({a: cut(v) for a, v in state.items() if a in apps}))
    if hist:
        user += "\n\nLƯỢT TRƯỚC\n" + dumps(hist)
    return system, user


def run_one(api, job, seen):
    rec = {"id": job["id"], "job": {k: v for k, v in job.items() if k not in ("env", "state", "hist")}, "usage": []}
    try:
        text, u = api.post(*job["prompt"], 0.9)
        rec["usage"].append(u)
        o = parse_json(text)
        rec["plan"], rec["audio_text"] = o.get("plan"), (o.get("audio_text") or "").strip()
        rec["assistant_text"] = (o.get("assistant_text") or "").strip() or None
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as e:
        rec["reason"] = f"sinh hỏng: {type(e).__name__}"
        return rec
    rec["reason"] = check_text(rec["audio_text"], seen) or (
        "thiếu assistant_text" if job.get("hist") and not rec["assistant_text"] else None)
    return rec


def single_jobs(a, rng):
    envs = [json.loads(x) for x in open(HERE / "envs.jsonl", encoding="utf-8")]
    counts, jobs = Counter(), []
    for e in envs:
        seen_apps = [x for x in e["context"]["installed_apps"] if x not in NEW and x not in ("weather", "gold_price", "fuel_price")]
        k = "ask" if rng.random() < a.ask else "exec"
        job = {"id": e["id"], "env": e, "focus": e["focus"], "klass": k, "target": pick_target(e, rng, counts),
               "combo": rng.choice(seen_apps) if seen_apps and rng.random() < .45 else None, "flavor": rng.choice(FLAVOR)}
        job["state"] = json.load(open(ENV_OUT / e["id"] / "state.json", encoding="utf-8"))
        jobs.append(job)
    return jobs


def followup_jobs(a, rng):
    """Env lượt 2 = state sau khi replay call lượt 1 (state.json của ZAIC là state ở đầu lượt cuối)."""
    sys.path.insert(0, str(HERE / "root" / "public_test"))
    from zaic_tools import ToolEnv
    envs = {e["id"]: e for e in map(json.loads, open(HERE / "envs.jsonl", encoding="utf-8"))}
    done = [json.loads(x) for x in open(a.followup, encoding="utf-8")]
    rng.shuffle(done)
    jobs = []
    for s in done[:a.n_follow]:
        bid = s["distill"]["base_id"]
        env = ToolEnv("public_test", bid, root=HERE / "root")
        for c in s["label"]["tool_calls"]:
            env.call(c["name"], c["arguments"])
        st = env.get_state()
        sid = bid + "_t2"
        st["_meta"] = {**json.load(open(ENV_OUT / bid / "state.json", encoding="utf-8"))["_meta"], "question_id": sid}
        d = ENV_OUT / sid
        d.mkdir(exist_ok=True)
        json.dump(st, open(d / "state.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        e = {**envs[bid], "id": sid}
        asked = bool(s["label"]["tool_calls"]) and s["label"]["tool_calls"][-1]["name"] == ASK
        k = "exec" if asked or rng.random() >= a.ask else "ask"
        turn = [{"role": "user", "audio_text": s["audio_text"]},
                {"role": "assistant", "text": None, "tool_calls": s["label"]["tool_calls"], "tool_results": s["label"]["tool_results"]}]
        seen_apps = [x for x in e["context"]["installed_apps"] if x not in NEW]
        jobs.append({"id": sid, "env": e, "focus": e["focus"], "klass": k, "answer": asked, "state": st, "hist": turn,
                     "target": None if asked else rng.choice(e["context"]["installed_apps"][e["focus"]]["tools"]),
                     "combo": rng.choice(seen_apps) if seen_apps and not asked and rng.random() < .3 else None,
                     "flavor": "câu ngắn, nói tự nhiên như đang trò chuyện tiếp"})
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--ask", type=float, default=.2, help="tỉ lệ lớp hỏi lại")
    ap.add_argument("--followup", help="distill_<tag>.jsonl đã lọc của lượt 1")
    ap.add_argument("--n-follow", type=int, default=250)
    a = ap.parse_args()
    rng = random.Random(f"c4-{a.tag}")
    jobs = followup_jobs(a, rng) if a.followup else single_jobs(a, rng)
    jobs = jobs[a.offset:][:a.limit]
    for j in jobs:
        hist = None
        if j.get("hist"):
            hist = [{"user": j["hist"][0]["audio_text"]},
                    {"assistant_calls": [{"call": c["name"] + dumps(c["arguments"]), "result": cut(r, 200)}
                                         for c, r in zip(j["hist"][1]["tool_calls"], j["hist"][1]["tool_results"])]}]
        j["prompt"] = prompt(j["env"], j["state"], j, random.Random(j["id"]), hist)
    seen = {fold(r["audio_text"]) for r in TRAIN}
    log = HERE / f"gen_{a.tag}.jsonl"
    recs = {r["id"]: r for r in map(json.loads, open(log, encoding="utf-8"))} if log.exists() else {}
    todo = [j for j in jobs if j["id"] not in recs or (recs[j["id"]].get("reason") or "").startswith("sinh hỏng")]
    print("yêu cầu:", len(jobs), "cần sinh:", len(todo), dict(Counter(j["klass"] for j in jobs)), flush=True)
    api, lock = Api(a), threading.Lock()
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for k, rec in enumerate(ex.map(lambda j: run_one(api, j, seen), todo), 1):
            with lock:
                recs[rec["id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    with open(HERE / f"req_{a.tag}.jsonl", "w", encoding="utf-8") as f:
        for j in jobs:
            r = recs.get(j["id"]) or {"reason": "chưa sinh"}
            if r.get("reason"):
                continue
            hist = []
            if j.get("hist"):
                hist = [j["hist"][0], {**j["hist"][1], "text": r["assistant_text"]}]
            s = {"id": j["id"], "audio_text": r["audio_text"], "context": j["env"]["context"], "history": hist,
                 "label": {"tool_calls": [], "tool_results": []},
                 "distill": {"group": j["focus"], "klass": j["klass"], "plan": r["plan"], "base_id": j["id"],
                             "target": j.get("target"), "combo": j.get("combo"), "base_calls": []}}
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("lý do:", dict(Counter((recs.get(j["id"]) or {}).get("reason") or "đạt" for j in jobs)))
    u = Counter()
    for j in jobs:
        for x in (recs.get(j["id"]) or {}).get("usage", []):
            u.update({k: v for k, v in x.items() if isinstance(v, int)})
    print("token:", dict(u), f"~${(u['prompt_tokens'] * .1 + u['completion_tokens'] * .35) / 1e6:.3f}")


if __name__ == "__main__":
    main()
