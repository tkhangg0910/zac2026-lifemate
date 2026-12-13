"""Distill bước 2: sinh yêu cầu mới bám khung mẫu train_sft thật (reports/DISTILL_PLAN.md mục 9).

    set -a; . ../.env; set +a
    python -X utf8 external/distill_gen.py --tag full [--extra 250] [--limit 20]

Mỗi mẫu train_sft là 1 nền (giữ phân bố tự nhiên), cộng --extra nền bốc đều dùng lần 2. Nhóm lỗi (mục 6: hỏi lại,
điều kiện, lọc đủ, nhiều mục) tự nhiên chiếm khoảng 49%. Lượt thêm có id `<id nền>_b`, ToolEnv vẫn mở
theo id nền (distill_solve.py bỏ hậu tố). DeepSeek thấy: câu nền, chuỗi call gold, lớp exec/ask/oos, history thật,
state.json (bỏ app unseen), tool đã cài (bỏ tham số tuỳ chọn mà normaliser sẽ xoá). Viết câu lượt cuối mới: giữ khung
tool, lớp, giọng của câu nền; đổi đối tượng, giá trị, điều kiện. History giữ nguyên.
Ra data/distill/gen_<tag>.jsonl (mọi lần thử, usage, lý do loại; chạy lại thì bỏ qua yêu cầu đã có) và req_<tag>.jsonl
(mẫu ZAIC để harness giải). Bản thử (pilot, theo nhóm lỗi, history rỗng) ở commit 3aa947f.
Không đọc dev_seen/dev_unseen, không public_test.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from synth import ASK, UNSEEN, Api, Base, compact_tool, fold, parse_json
from synth_rewrite import persona as rw_persona, style_of
from translate import HAN
from common import FT
from src.prompt import SYSTEM, date_table, dumps

OUT = FT / "data" / "distill"
DROP_BELOW = .2  # như drop_optional_below của configs/deepseek.yaml
ERR_GROUPS = {"hoi_lai", "dieu_kien", "loc_du", "nhieu_muc"}
CLASS_TASK = {
    "exec": "Trợ lý làm trọn được yêu cầu bằng tool (không cần hỏi lại). Đáp án phải DUY NHẤT: đủ chi tiết để chỉ có 1 "
            "cách làm đúng.",
    "ask": "Như câu nền, yêu cầu mới THIẾU đúng 1 thông tin bắt buộc mà trợ lý không tra được (vd giờ, số tiền, nội dung), "
           "HOẶC trong dữ liệu có từ 2 mục khớp NGANG NHAU với lời nói (2 liên hệ cùng tên, 2 lịch cùng tên...); kiểm kỹ dữ "
           "liệu. Trợ lý đúng sẽ làm phần làm được rồi hỏi lại đúng 1 tham số (sys.ask_missing_info), như chuỗi call nền.",
    "oos": "Như câu nền, yêu cầu mới NGOÀI khả năng: không tool đã cài nào làm được (trợ lý đúng không gọi tool, chỉ "
           "trả lời là không làm được). Không được là việc mà một tool trong danh sách làm được.",
}


def env_dir():
    split = os.environ.get("ZAIC_SPLIT", "train")  # c4: public_test (env tự sinh, data/distill/c4)
    return Path(os.environ["ZAIC_DATA_ROOT"]) / split / f"{split}_environment"


def cut(v, n=300):
    """Rút state cho vừa prompt: chuỗi dài cắt, list giữ 25 mục."""
    if isinstance(v, str):
        return v[:n]
    if isinstance(v, list):
        return [cut(x, n) for x in v[:25]]
    if isinstance(v, dict):
        return {k: cut(x, n) for k, x in v.items()}
    return v


def klass(r):
    tc = r["label"]["tool_calls"]
    return "oos" if not tc else "ask" if tc[-1]["name"] == ASK else "exec"


def group_of(base, r):
    """Nhóm của mẫu nền theo DISTILL_PLAN mục 6 (heuristic trên gold)."""
    k = klass(r)
    if k != "exec":
        return {"ask": "hoi_lai", "oos": "oos"}[k]
    if re.search(r"\bneu\b", fold(r["audio_text"])):
        return "dieu_kien"
    w = [c["name"] for c in r["label"]["tool_calls"] if base.kind(c["name"]) == "write"]
    if len(w) >= 2:
        return "loc_du" if len(set(w)) < len(w) else "nhieu_muc"
    return "thuong"


def dropped(base, name):
    """Tham số tuỳ chọn mà normaliser của harness sẽ xoá (tỉ lệ gold < DROP_BELOW), như Normaliser.drop_rare."""
    r, p = base.rates.get(name), base.specs[name]["parameters"]
    if not r or not r.get("n"):
        return []
    keep = set(p.get("required") or []) | {k for g in p.get("x-one-of") or [] for k in g}
    return [k for k in p.get("properties") or {} if k not in keep and r["args"].get(k, 0) < DROP_BELOW]


def tool_view(base, name):
    t = compact_tool(base.specs[name], base.rates)
    for k in dropped(base, name):
        t["params"].pop(k, None)
        t.get("optional_usage", {}).pop(k, None)
    return t


def req_sample(s, sid):
    """Mẫu yêu cầu: bỏ app unseen khỏi installed_apps, giữ history, label rỗng."""
    s = json.loads(json.dumps(s))
    s["id"] = sid
    s["context"]["installed_apps"] = {a: v for a, v in s["context"]["installed_apps"].items() if a not in UNSEEN}
    s["label"] = {"tool_calls": [], "tool_results": []}
    return s


def hist_view(h):
    out = []
    for t in h:
        if t["role"] == "user":
            out.append({"user": t.get("audio_text")})
        else:
            out.append({"assistant": t.get("text"),
                        "calls": [c["name"] + dumps(c["arguments"]) for c in t.get("tool_calls") or []]})
    return out


def gen_prompt(base, b, k, hint=""):
    state = json.load(open(env_dir() / b["id"] / "state.json", encoding="utf-8"))
    apps = {a: v for a, v in b["context"]["installed_apps"].items() if a not in UNSEEN}
    state = {a: cut(v) for a, v in state.items() if a in apps}
    names = [t for a in apps.values() for t in a["tools"]]
    tools = [tool_view(base, t) for t in names]
    no_say = sorted({f"{n.split('.')[0]}: {p} ({(base.specs[n]['parameters']['properties'][p].get('description') or '')[:60]})"
                     for n in names if base.kind(n) == "write" for p in dropped(base, n)})
    voice = [x for x in rw_persona(style_of(b["audio_text"]), b["audio_text"]).splitlines() if x.startswith("- ")]
    system = (
        "Bạn tạo dữ liệu huấn luyện cho trợ lý giọng nói tiếng Việt: người dùng nói, trợ lý gọi tool trên điện thoại. "
        "Bạn chỉ viết CÂU NGƯỜI DÙNG NÓI ở lượt cuối; trợ lý khác sẽ tự giải bằng tool. Quy tắc của trợ lý:\n<<<\n"
        + SYSTEM.replace("\n\nNgữ cảnh: ", "") + "\n>>>\n\n"
        "Bạn nhận một MẪU NỀN thật: lịch sử hội thoại, câu người dùng ở lượt cuối và chuỗi call đúng của nó. Viết 1 câu lượt "
        "cuối MỚI cùng khung với câu nền:\n"
        "- GIỮ: cùng loại việc, cùng chuỗi tool (cùng tool, cùng thứ tự, số call tương đương), cùng lớp; nếu có lịch sử thì "
        "câu mới nối tiếp lịch sử tự nhiên như câu nền (lịch sử giữ nguyên, không viết lại).\n"
        "- ĐỔI: đối tượng được nhắc tới (người, sự kiện, thiết bị, hoá đơn, món... khác, có thật trong dữ liệu app), giá trị "
        "(giờ, số tiền, nội dung), điều kiện (ngưỡng khác, nhánh khác). Không chép lại câu nền.\n"
        f"- LỚP: {CLASS_TASK[k]}\n"
        "- Dựa trên DỮ LIỆU APP THẬT bên dưới. Không nêu ID, tên tool, tên khoá JSON; gọi mục bằng tên đời thường. Ngày giờ "
        "tính từ current_time; bảng dates cho biết thứ của từng ngày. Nếu có điều kiện, chọn ngưỡng sao cho đúng/sai RÕ RÀNG.\n"
        "- Chỉ nêu chi tiết ứng với tham số có trong schema tool. KHÔNG nêu các chi tiết sau, trợ lý không điền được: "
        + ("; ".join(no_say) or "(không có)") + ".\n"
        + (f"- BẮT BUỘC thêm: {hint}\n" if hint else "") +
        "Giọng nói: giống câu nền (lấy giọng, KHÔNG lấy nội dung):\n" + "\n".join(voice) + "\n\n"
        "Trả về đúng 1 JSON, không giải thích ngoài JSON: {\"plan\": \"1-2 câu: dữ liệu nào dùng, trợ lý đúng sẽ gọi những "
        "tool gì\", \"audio_text\": \"câu người dùng nói ở lượt cuối\"}")
    ctx = {**{k2: v for k2, v in b["context"].items() if k2 != "installed_apps"},
           "dates": date_table(b["context"]["current_time"])}
    gold = [c["name"] + dumps(c["arguments"]) for c in b["label"]["tool_calls"]]
    user = ("Ngữ cảnh: " + dumps(ctx) + "\n\nTool đã cài:\n" + "\n".join(dumps(t) for t in tools) +
            "\n\nDữ liệu app hiện tại:\n" + dumps(state) +
            "\n\nMẪU NỀN\nLịch sử: " + dumps(hist_view(b["history"])) + "\nCâu nền (lượt cuối): " + b["audio_text"] +
            "\nChuỗi call đúng của câu nền: " + (dumps(gold) if gold else "(không gọi tool: ngoài khả năng)"))
    return system, user


def check_text(t, seen):
    if not isinstance(t, str) or len(t.strip()) < 8:
        return "câu rỗng"
    if HAN.search(t):
        return "có chữ Hán"
    if re.search(r"\b[a-z]+_\d+\b|\b[a-z_]+\.[a-z_]+\b", t):
        return "câu có ID/tên tool"
    if fold(t) in seen:
        return "trùng câu train"
    return None


def run_one(base, api, job, seen, hint=""):
    b = job["base"]
    rec = {"id": job["id"], "base_id": b["id"], "group": job["group"], "klass": job["klass"], "usage": []}
    system, user = gen_prompt(base, b, job["klass"], hint)
    try:
        text, u = api.post(system, user, 0.9)
        rec["usage"].append(u)
        o = parse_json(text)
        rec["plan"], rec["audio_text"] = o.get("plan"), (o.get("audio_text") or "").strip()
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as e:
        rec["reason"] = f"sinh hỏng: {type(e).__name__}"
        return rec
    rec["reason"] = check_text(rec["audio_text"], seen)
    return rec


def make_jobs(base, n_extra, rng):
    """Mọi mẫu train_sft 1 lần + n_extra nền bốc đều (id `_b`). Nhóm lỗi tự nhiên đã chiếm khoảng 49% train_sft,
    đúng mức tối đa 50% của mục 9, nên lượt thêm bốc đều thay vì ưu tiên nhóm lỗi."""
    jobs = [{"id": r["id"], "base": r, "group": group_of(base, r), "klass": klass(r)} for r in base.rows]
    jobs += [{**j, "id": j["id"] + "_b"} for j in rng.sample(jobs, n_extra)]
    rng.shuffle(jobs)
    return jobs


def make_focus_jobs(base, ids, per, n_uniform, rng):
    """DAgger vòng sau: `per` biến thể (id `_v<k>`) cho mỗi khung 4B đã sai + n_uniform khung bốc đều (id `_u`)."""
    by = {r["id"]: r for r in base.rows}
    job = lambda r, i: {"id": i, "base": r, "group": group_of(base, r), "klass": klass(r)}  # noqa: E731
    jobs = [job(by[b], f"{b}_v{k}") for b in ids for k in range(1, per + 1)]
    jobs += [job(r, r["id"] + "_u") for r in rng.sample([r for r in base.rows if r["id"] not in set(ids)], n_uniform)]
    rng.shuffle(jobs)
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--extra", type=int, default=250, help="số nền dùng lần 2 (id _b)")
    ap.add_argument("--limit", type=int, help="chỉ chạy N yêu cầu đầu (thử)")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--focus", help="json list id khung train_sft (vd. khung 4B sai ở DAgger vòng trước); thay cho mọi khung")
    ap.add_argument("--per", type=int, default=6, help="số biến thể mỗi khung --focus")
    ap.add_argument("--uniform", type=int, default=0, help="thêm N khung bốc đều ngoài --focus")
    ap.add_argument("--hint", default="", help="yêu cầu thêm cho mọi câu sinh (dòng `- BẮT BUỘC thêm:` trong prompt)")
    a = ap.parse_args()

    base = Base()
    rng = random.Random(f"distill-{a.tag}")
    jobs = (make_focus_jobs(base, json.load(open(a.focus, encoding="utf-8")), a.per, a.uniform, rng) if a.focus
            else make_jobs(base, a.extra, rng))[:a.limit]
    print("yêu cầu:", len(jobs), dict(Counter(j["group"] for j in jobs)),
          f"nhóm lỗi {sum(j['group'] in ERR_GROUPS for j in jobs) / len(jobs):.0%}", flush=True)
    seen = {fold(r["audio_text"]) for r in base.rows}
    seen |= {fold(s["audio_text"]) for p in OUT.glob("req_*.jsonl") if p.name != f"req_{a.tag}.jsonl"
             for s in map(json.loads, open(p, encoding="utf-8"))}  # không trùng câu đã sinh ở các đợt trước
    OUT.mkdir(parents=True, exist_ok=True)
    log = OUT / f"gen_{a.tag}.jsonl"
    recs = {}
    if log.exists():
        recs = {r["id"]: r for r in map(json.loads, open(log, encoding="utf-8"))
                if not (r.get("reason") or "").startswith("sinh hỏng")}
    todo = [j for j in jobs if j["id"] not in recs]
    api, lock = Api(a), threading.Lock()
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for k, rec in enumerate(ex.map(lambda j: run_one(base, api, j, seen, a.hint), todo), 1):
            with lock:
                recs[rec["id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
            if k % 100 == 0:
                print(f"  {k}/{len(todo)}", flush=True)
    with open(OUT / f"req_{a.tag}.jsonl", "w", encoding="utf-8") as f:
        for j in jobs:
            r = recs.get(j["id"]) or {"reason": "chưa sinh"}
            if not r.get("reason"):
                s = {**req_sample(j["base"], j["id"]), "audio_text": r["audio_text"],
                     "distill": {"group": j["group"], "klass": j["klass"], "plan": r["plan"], "base_id": j["base"]["id"],
                                 "base_calls": [c["name"] for c in j["base"]["label"]["tool_calls"]]}}
                f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print("lý do:", dict(Counter((recs.get(j["id"]) or {}).get("reason") or "đạt" for j in jobs)))
    u = Counter()
    for j in jobs:
        for x in (recs.get(j["id"]) or {}).get("usage", []):
            u.update({k: v for k, v in x.items() if isinstance(v, int)})
            u["cached_tokens"] += ((x.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    print("token:", dict(u))


if __name__ == "__main__":
    main()
