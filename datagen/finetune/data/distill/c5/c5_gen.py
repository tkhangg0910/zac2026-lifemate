"""c5 bước 2: như c4/c4_gen.py, thêm dạng bài TRAIN (a), search-first (b), history mở đầu thật + chuỗi nhiều lượt.

    set -a; . ./.env; set +a
    export ZAIC_DATA_ROOT=$PWD/finetune/data/distill/c5/root ZAIC_SPLIT=public_test
    python -X utf8 finetune/data/distill/c5/c5_gen.py --tag a                                  # lượt đầu, env c5_env.py
    python -X utf8 finetune/data/distill/c5/c5_gen.py --tag b --followup distill_a.jsonl         # lượt kế (_t2), rồi --tag c từ b (_t3)

Ví dụ trong prompt chỉ lấy TRAIN không thuộc 200 val. Ra gen_<tag>.jsonl (log, usage), req_<tag>.jsonl.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "external"))
from synth import ASK, Api, compact_tool, fold, parse_json  # noqa: E402
from synth_rewrite import persona as rw_persona, style_of  # noqa: E402
from distill_gen import check_text, cut  # noqa: E402
from src.prompt import SYSTEM, date_table, dumps  # noqa: E402
from c5_env import ENV_OUT, NEW, DATA, REPO  # noqa: E402

CAT = json.load(open(HERE / "root" / "public_test" / "public_test_tools_catalog.json", encoding="utf-8"))
SPECS = {t["name"]: t for a in CAT["apps"] for t in a["tools"]}
VAL = set(json.load(open(REPO.parent / "configs" / "splits" / "validation_ids.json", encoding="utf-8")))
TRAIN = [r for r in map(json.loads, open(DATA / "train" / "train.jsonl", encoding="utf-8")) if r["id"] not in VAL]
assert len(TRAIN) == 1345

KLASS = {
    "exec": "Trợ lý làm trọn được yêu cầu bằng tool, không cần hỏi lại. Đáp án phải DUY NHẤT: đủ chi tiết (tên mục, số "
            "lượng, giờ, ngày...) để chỉ có 1 cách làm đúng; mục được nhắc phải khớp đúng 1 mục trong dữ liệu.",
    "ask": "Yêu cầu THIẾU đúng 1 thông tin bắt buộc mà trợ lý không tra được (vd số lượng vé, ngày đi, giờ, số tiền, nội dung), "
           "HOẶC lời nói khớp NGANG NHAU với từ 2 mục trong dữ liệu (2 sản phẩm cùng loại, 2 chuyến cùng ngày...). Trợ lý đúng "
           "sẽ làm phần làm được (tra cứu, các việc khác) rồi hỏi lại đúng 1 tham số bằng sys.ask_missing_info ở cuối. Người dùng "
           "chỉ vô tình không nói chi tiết đó (như người thật quên), KHÔNG nói kiểu 'chưa biết bao nhiêu', 'chưa chốt'.",
}
# (a) dạng bài TRAIN: bước tính / so sánh trước call ghi
FLAVOR_A = {
    "dieu_kien": "có điều kiện rẽ nhánh dựa trên DỮ LIỆU app (giá, số dư, số chỗ còn, tồn kho, giờ chuyến, giá cổ phiếu, "
                 "trạng thái đơn...) với ngưỡng rõ ràng, thường đủ 3 kết cục: 'nếu A thì làm X, nếu B thì làm Y, còn không "
                 "thì thôi'; trợ lý phải gọi tool ĐỌC trước rồi mới rẽ nhánh (dữ liệu có thể rơi vào nhánh nào cũng được, "
                 "kể cả nhánh không làm gì)",
    "tinh": "cần 1 bước TÍNH ra tham số ghi, không nói thẳng con số: tổng / hiệu / nhân / chia (vd mua đủ cho N người theo "
            "khẩu phần công thức, mua số cổ phiếu vừa đủ X tiền, nạp thêm cho đủ Y, đỗ từ giờ này tới giờ kia thì bao nhiêu "
            "tiếng, chuyển cho ai đúng bằng tổng tiền đơn/vé)",
    "gio": "ngày giờ tương đối trợ lý phải tự tính: trước giờ khởi hành / giờ diễn / giờ đỗ hết hạn X phút, dời 1 tiếng, "
           "thứ mấy tuần sau, sau N ngày...; tính từ current_time và dữ liệu app",
    "ghep": "ghép 2 việc: app mới + 1 app quen (nhắn ai đó kết quả, ghi lịch theo giờ chuyến/sự kiện, đặt nhắc, chuyển "
            "tiền...), tham số việc sau phải lấy từ KẾT QUẢ tool của việc trước",
}
# (b) search-first
FLAVOR_B = {
    "ten": "người dùng gọi mục bằng TÊN đời thường, không có mã: tên công ty thay cho mã cổ phiếu, tên sản phẩm nói gần đúng / "
           "rút gọn, nhà xe + nơi đến + ngày thay cho mã chuyến, tên sự kiện / món / bãi đỗ nói tắt; trợ lý phải tìm/tra "
           "trước rồi dùng id lấy từ kết quả",
    "khong_co": "người dùng nhắc 1 mục KHÔNG có trong dữ liệu (tên sản phẩm / sự kiện / chuyến / món nghe hợp lý nhưng không "
                "tồn tại, hoặc chuyến vào ngày không có); trợ lý đúng sẽ tìm trước, không thấy thì không ghi gì cho mục đó",
    "thu_lai": "người dùng gọi 1 mục CÓ trong dữ liệu nhưng bằng cách nói dài / khác chữ so với tên lưu (thêm mô tả, đảo "
               "từ, gọi theo công dụng), nên tra nguyên câu có thể rỗng; trợ lý phải tra lại bằng từ khoá ngắn hơn hoặc liệt "
               "kê hết mới thấy; chỉ đúng 1 mục khớp",
}
# lần 2 spec: tra cứu dồn về event_tickets, public_transit, rồi train_bus, ecommerce, grocery; stocks giảm (không flights)
SEARCH_P = {"event_tickets": .55, "public_transit": .5, "train_bus_tickets": .45, "ecommerce": .4, "grocery": .4,
            "recipes": .3, "parking": .3, "stocks": .15}
HINT_B = ("Mục người dùng gọi bằng tên: tra trước. Nếu tra rỗng, thử lại bằng truy vấn ngắn hơn hoặc liệt kê hết; vẫn không "
          "thấy mục khớp thì hỏi lại bằng sys.ask_missing_info, KHÔNG gọi tool ghi cho mục đó.")
STYLE = ["câu ngắn, nói trống không", "có từ đệm, nói hơi lủng củng như nói thật", "nêu lý do/hoàn cảnh trước rồi mới nhờ",
         "nói tự nhiên, bình thường"]


def examples(rng, k=4):
    """Câu train thật (không val) kèm gold: học quy ước (đọc trước khi ghi, hỏi lại, tham số)."""
    pool = [r for r in TRAIN if r["label"]["tool_calls"]]
    asks = [r for r in pool if r["label"]["tool_calls"][-1]["name"] == ASK]
    out = rng.sample(pool, k - 1) + rng.sample(asks, 1)
    return "\n".join(f"- \"{r['audio_text']}\" -> " + dumps([c["name"] + dumps(c["arguments"]) for c in r["label"]["tool_calls"]])
                     for r in out)


def pick_target(env, rng, counts):
    tools = env["context"]["installed_apps"][env["focus"]]["tools"]
    w = [2 if SPECS[t]["kind"] == "write" else 1 for t in tools]
    w = [x / (1 + counts[t]) for x, t in zip(w, tools)]
    t = rng.choices(tools, w)[0]
    counts[t] += 1
    return t


def prompt(env, state, job, rng, hist=None):
    apps = env["context"]["installed_apps"]
    tools = [compact_tool(SPECS[t]) for a in apps.values() for t in a["tools"]]
    ref = rng.choice(TRAIN)["audio_text"]
    voice = [x for x in rw_persona(style_of(ref), ref).splitlines() if x.startswith("- ")]
    task = [f"- LỚP: {KLASS[job['klass']]}"]
    if job.get("target"):
        task.append(f"- Việc chính dùng app {env['focus']}, cần tới tool {job['target']} (trợ lý sẽ phải gọi nó, hoặc hỏi lại "
                    "tham số của nó nếu lớp là hỏi lại). Nếu dữ liệu không có mục hợp lý cho tool này, chọn tool khác của app đó.")
    if job.get("combo"):
        task.append(f"- Ghép thêm 1 việc dùng app {job['combo']}, nối tự nhiên trong cùng câu.")
    task.append(f"- Dạng bài: {job['flavor']}.")
    task.append(f"- Giọng: {job['style']}.")
    if hist:
        task.insert(0, "- Đây là lượt TIẾP THEO: câu mới nối tiếp lịch sử bên dưới một cách tự nhiên (có thể dùng 'cái đó', "
                       "'chuyến đó', 'thêm', 'còn'..., hoặc dùng số liệu ở lượt trước). " + (
                           "Lượt trước trợ lý đã hỏi lại thông tin thiếu: lượt này người dùng TRẢ LỜI câu hỏi đó (ngắn), trợ lý "
                           "sẽ làm nốt việc." if job.get("answer") else ""))
    system = (
        "Bạn tạo dữ liệu huấn luyện cho trợ lý giọng nói tiếng Việt: người dùng nói, trợ lý gọi tool trên điện thoại. "
        "Bạn chỉ viết CÂU NGƯỜI DÙNG NÓI; trợ lý khác sẽ tự giải bằng tool. Quy tắc của trợ lý:\n<<<\n"
        + SYSTEM.replace("\n\nNgữ cảnh: ", "") + "\n>>>\n\nVí dụ câu thật và chuỗi call đúng (chỉ để hiểu quy ước, KHÔNG chép):\n"
        + examples(rng) + "\n\nYêu cầu cho câu mới:\n" + "\n".join(task) + "\n"
        "- Dựa trên DỮ LIỆU APP THẬT bên dưới (tên sản phẩm, sự kiện, bãi đỗ, trạm, chuyến, mã cổ phiếu, món...). Không nêu "
        "ID nội bộ (prod_123, ev_45...), tên tool, tên khoá JSON. Ngày giờ tính từ current_time; bảng dates cho biết thứ của "
        "từng ngày. Nếu có điều kiện hay phép tính, chọn số sao cho kết quả RÕ RÀNG, duy nhất.\n"
        "- Chỉ nêu chi tiết ứng với tham số có trong schema tool; không đòi việc mà tool không làm được. Yêu cầu phải là "
        "việc người thật hay nhờ, hợp lý (không vừa đặt vừa huỷ cùng lúc, không mơ hồ kiểu 'xem một cái', không tự nói "
        "là mình chưa biết/chưa chốt điều gì). Số và giờ viết như người nói (chữ hoặc số đều được).\n"
        "Giọng nói (lấy giọng, KHÔNG lấy nội dung):\n" + "\n".join(voice) + "\n\n"
        "Trả về đúng 1 JSON, không giải thích ngoài JSON: {"
        + ("\"assistant_text\": \"1 câu trợ lý đã trả lời ở lượt trước, dựa trên call và kết quả của lượt đó (nếu lượt đó hỏi "
           "lại thì là câu hỏi lại)\", " if job.get("need_text") else "")
        + "\"plan\": \"1-2 câu: dữ liệu nào dùng, phép tính/điều kiện gì, trợ lý đúng sẽ gọi những tool gì\", "
          "\"audio_text\": \"câu người dùng nói\"}")
    ctx = {**{k: v for k, v in env["context"].items() if k != "installed_apps"}, "dates": date_table(env["context"]["current_time"])}
    user = ("Ngữ cảnh: " + dumps(ctx) + "\n\nTool đã cài:\n" + "\n".join(dumps(t) for t in tools) +
            "\n\nDữ liệu app hiện tại:\n" + dumps({a: cut(v) for a, v in state.items() if a in apps}))
    if hist:
        user += "\n\nLỊCH SỬ GẦN NHẤT\n" + dumps(hist)
    return system, user


def view(hist, k=2):
    """k lượt cuối của history cho prompt."""
    out = []
    for t in hist[-2 * k:]:
        if t["role"] == "user":
            out.append({"user": t["audio_text"]})
        else:
            out.append({"assistant_calls": [{"call": c["name"] + dumps(c["arguments"]), "result": cut(r, 200)}
                                            for c, r in zip(t.get("tool_calls") or [], t.get("tool_results") or [])],
                        "assistant_text": t.get("text")})
    return out


def run_one(api, job, seen):
    rec = {"id": job["id"], "job": {k: v for k, v in job.items() if k not in ("env", "state", "hist", "prompt")}, "usage": []}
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
        "thiếu assistant_text" if job.get("need_text") and not rec["assistant_text"] else None)
    return rec


def flavor(job, rng):
    if rng.random() < SEARCH_P.get(job["focus"], 0):
        job["part"] = "b"
        job["sub"] = rng.choices(list(FLAVOR_B), [6, 2, 2])[0]
        job["flavor"] = FLAVOR_B[job["sub"]]
        if job["sub"] != "ten":
            job["klass"] = "exec"
    else:
        job["part"] = "a"
        job["sub"] = rng.choices(list(FLAVOR_A), [4, 3, 3, 2])[0]
        job["flavor"] = FLAVOR_A[job["sub"]]
    job["style"] = rng.choice(STYLE)
    return job


def seen_apps_of(e):
    return [x for x in e["context"]["installed_apps"] if x not in NEW and x not in ("weather", "gold_price", "fuel_price")]


def single_jobs(a, rng):
    envs = [json.loads(x) for x in open(HERE / "envs.jsonl", encoding="utf-8")]
    counts, jobs = Counter(), []
    for e in envs:
        seen = seen_apps_of(e)
        job = {"id": e["id"], "env": e, "focus": e["focus"], "klass": "ask" if rng.random() < a.ask else "exec",
               "target": pick_target(e, rng, counts), "hist": e["hist"], "need_text": False}
        flavor(job, rng)
        job["combo"] = rng.choice(seen) if seen and (job["sub"] == "ghep" or rng.random() < .3) else None
        job["state"] = json.load(open(ENV_OUT / e["id"] / "state.json", encoding="utf-8"))
        jobs.append(job)
    return jobs


def followup_jobs(a, rng):
    """Env lượt kế = state sau khi replay call lượt trước (state.json là state ở đầu lượt cuối)."""
    sys.path.insert(0, str(HERE / "root" / "public_test"))
    from zaic_tools import ToolEnv
    envs = {e["id"]: e for e in map(json.loads, open(HERE / "envs.jsonl", encoding="utf-8"))}
    done = [json.loads(x) for x in open(HERE / a.followup, encoding="utf-8")]
    rng.shuffle(done)
    jobs = []
    for s in done[:a.n_follow]:
        bid = s["distill"]["base_id"]
        m = re.match(r"(public_c5_\d+)(?:_t(\d+))?$", bid)
        root_id, k = m.group(1), int(m.group(2) or 1)
        env = ToolEnv("public_test", bid, root=HERE / "root")
        for c in s["label"]["tool_calls"]:
            env.call(c["name"], c["arguments"])
        st = env.get_state()
        sid = f"{root_id}_t{k + 1}"
        st["_meta"] = {**json.load(open(ENV_OUT / bid / "state.json", encoding="utf-8"))["_meta"], "question_id": sid}
        d = ENV_OUT / sid
        d.mkdir(exist_ok=True)
        json.dump(st, open(d / "state.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        e = {**envs[root_id], "id": sid}
        asked = bool(s["label"]["tool_calls"]) and s["label"]["tool_calls"][-1]["name"] == ASK
        hist = s["history"] + [{"role": "user", "audio_text": s["audio_text"]},
                               {"role": "assistant", "text": None, "tool_calls": s["label"]["tool_calls"],
                                "tool_results": s["label"]["tool_results"]}]
        job = {"id": sid, "env": e, "focus": e["focus"], "klass": "exec" if asked or rng.random() >= a.ask else "ask",
               "answer": asked, "state": st, "hist": hist, "need_text": True,
               "target": None if asked else rng.choice(e["context"]["installed_apps"][e["focus"]]["tools"])}
        flavor(job, rng)
        if asked:
            job.update(part="a", sub="tra_loi", flavor="trả lời câu hỏi lại của trợ lý, ngắn")
        seen = seen_apps_of(e)
        job["combo"] = rng.choice(seen) if seen and not asked and (job["sub"] == "ghep" or rng.random() < .25) else None
        jobs.append(job)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=4)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ask", type=float, default=.22, help="tỉ lệ lớp hỏi lại")
    ap.add_argument("--followup", help="distill_<tag>.jsonl đã lọc của lượt trước (trong c5/)")
    ap.add_argument("--n-follow", type=int, default=500)
    a = ap.parse_args()
    rng = random.Random(f"c5-{a.tag}")
    jobs = followup_jobs(a, rng) if a.followup else single_jobs(a, rng)
    jobs = jobs[:a.limit]
    for j in jobs:
        j["prompt"] = prompt(j["env"], j["state"], j, random.Random(j["id"]), view(j["hist"]) if j["hist"] else None)
    seen = {fold(r["audio_text"]) for r in TRAIN}
    log = HERE / f"gen_{a.tag}.jsonl"
    recs = {r["id"]: r for r in map(json.loads, open(log, encoding="utf-8"))} if log.exists() else {}
    todo = [j for j in jobs if j["id"] not in recs or (recs[j["id"]].get("reason") or "").startswith("sinh hỏng")]
    print("yêu cầu:", len(jobs), "cần sinh:", len(todo), dict(Counter((j["part"], j["sub"], j["klass"]) for j in jobs)), flush=True)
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
            hist = [dict(t) for t in j["hist"]]
            if j["need_text"]:
                hist[-1]["text"] = r["assistant_text"]
            s = {"id": j["id"], "audio_text": r["audio_text"], "context": j["env"]["context"], "history": hist,
                 "label": {"tool_calls": [], "tool_results": []},
                 "distill": {"group": j["focus"], "klass": j["klass"], "part": j["part"], "sub": j["sub"], "plan": r["plan"],
                             "base_id": j["id"], "target": j.get("target"), "combo": j.get("combo"), "base_calls": []}}
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("lý do:", dict(Counter((recs.get(j["id"]) or {}).get("reason") or "đạt" for j in jobs)))
    u = Counter()
    for j in jobs:
        for x in (recs.get(j["id"]) or {}).get("usage", []):
            u.update({k: v for k, v in x.items() if isinstance(v, int)})
    print("token:", dict(u), f"~${(u['prompt_tokens'] * .1 + u['completion_tokens'] * .35) / 1e6:.3f}")


if __name__ == "__main__":
    main()
