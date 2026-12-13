"""c5 phần (c) và (d): viết lại lời user, gold phải giữ nguyên state.

    set -a; . ./.env; set +a
    python -X utf8 finetune/data/distill/c5/c5_rewrite.py selfcorr --n 460     # (d) TRAIN không val, chèn tự sửa lời
    python -X utf8 finetune/data/distill/c5/c5_rewrite.py noisy distill_a.jsonl distill_b.jsonl --n 420   # (c) tên thực thể bị ASR làm hỏng

(d): id `<train id>_sc`, history và label giữ nguyên TRAIN. (c): id `<id>_n`, cùng env, history giữ nguyên, label để trống
(DeepSeek giải lại trên câu nhiễu, c5_check.py giữ khi ra đúng hash gold của bản sạch).
Ra req_d.jsonl / req_n.jsonl và gen_d.jsonl / gen_n.jsonl (log, usage).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import unicodedata
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "external"))
from synth import ASK, Api, parse_json  # noqa: E402
from src.prompt import dumps  # noqa: E402
from c5_gen import TRAIN, NEW  # noqa: E402

MARK = ("à nhầm", "à không", "ý lộn", "à quên", "à thôi", "nhầm", "không phải", "lộn")

SC_SYS = (
    "Bạn sửa câu nói của người dùng trợ lý giọng nói tiếng Việt: CHÈN một lần tự sửa lời như người thật hay nói nhầm. "
    "Người dùng nói nhầm 1 chi tiết (giờ, ngày, số lượng, số tiền, tên người, tên mục, địa điểm...) HOẶC nói nhầm việc "
    "(vd 'gọi cho chị Lan, à thôi, nhắn tin cho chị ấy...') rồi sửa ngay bằng 'à nhầm', 'à không', 'ý lộn', 'à thôi', "
    "'à không phải, ...' và nói lại chi tiết / việc ĐÚNG như câu gốc. Sau khi sửa, ý cuối cùng phải "
    "Y HỆT câu gốc: chuỗi call đúng bên dưới vẫn là đáp án duy nhất. Chi tiết nhầm phải KHÁC chi tiết đúng, nghe hợp lý, "
    "và chỉ sửa đúng 1 chỗ. Giữ nguyên phần còn lại của câu (chỉ chèn thêm vài từ). Không chèn tự sửa vào chỗ làm "
    "câu mơ hồ (vd 'không' có thể hiểu là phủ định cả việc).\n"
    "Trả về đúng 1 JSON: {\"chi_tiet_dung\": \"...\", \"chi_tiet_nham\": \"...\", \"audio_text\": \"câu mới\"}")

NZ_SYS = (
    "Bạn mô phỏng lỗi nhận dạng giọng nói (ASR) tiếng Việt. Trong câu người dùng bên dưới, chọn 1 TÊN RIÊNG của mục trong "
    "app (tên sản phẩm, nhãn hàng, công ty / mã cổ phiếu, nhà xe, tàu, sự kiện, ca sĩ, món ăn, bãi đỗ, tuyến, ga...) và "
    "viết lại nó theo kiểu ASR nghe sai, ưu tiên lỗi hay gặp: tên riêng nước ngoài bị phiên âm kiểu Việt (Anessa -> a nét "
    "sa, Logitech -> lô gi tếch, Crocs -> cờ rốc), từ mượn tiếng Anh méo, sai dấu thanh, đồng âm gần, 'lăm' thành 'năm', "
    "rớt 1 chữ số / âm tiết lặp trong mã (SE3, E01), dính / tách âm tiết. Phải còn đủ giống để người đọc kết quả tra cứu đoán ra "
    "đúng mục (và trợ lý tra rộng hơn vẫn tìm ra), nhưng KHÔNG còn y nguyên. Giữ nguyên mọi phần khác của câu, viết chữ "
    "thường không dấu câu như transcript ASR.\n"
    "Trả về đúng 1 JSON: {\"ten_goc\": \"...\", \"ten_hong\": \"...\", \"audio_text\": \"câu mới\"}. Nếu câu không có tên "
    "riêng nào của mục trong app thì trả {\"ten_goc\": null}.")


def fold(t):
    return unicodedata.normalize("NFC", t).lower()


def calls_view(s):
    return "\n".join(c["name"] + dumps(c["arguments"]) for c in s["label"]["tool_calls"])


def sc_jobs(a, rng):
    pool = [s for s in TRAIN if s["label"]["tool_calls"] and not any(m in fold(s["audio_text"]) for m in MARK[:4])]
    rng.shuffle(pool)
    return [{"id": s["id"] + "_sc", "src": s, "prompt": (SC_SYS, "Câu gốc: " + s["audio_text"] + "\n\nChuỗi call đúng:\n" + calls_view(s))}
            for s in pool[:a.n]]


def nz_jobs(a, rng):
    rows = [json.loads(x) for p in a.inputs for x in open(HERE / p, encoding="utf-8")]
    rows = [s for s in rows if s["label"]["tool_calls"] and s["distill"].get("part") in ("a", "b")]
    rng.shuffle(rows)
    # ưu tiên mẫu có call search / tra theo tên ở app mới
    rows.sort(key=lambda s: not any(c["name"].split(".")[0] in NEW and c["name"].split(".")[1] in ("search", "find", "get_quote", "find_routes")
                                    for c in s["label"]["tool_calls"]))
    return [{"id": s["distill"]["base_id"] + "_n", "src": s,
             "prompt": (NZ_SYS, "Câu: " + s["audio_text"] + "\n\nChuỗi call đúng (để biết mục nào là tên riêng):\n" + calls_view(s))}
            for s in rows[:a.n]]


def run_one(api, job, mode):
    rec = {"id": job["id"], "usage": []}
    try:
        text, u = api.post(*job["prompt"], 0.7)
        rec["usage"].append(u)
        o = parse_json(text)
        rec["out"] = o
    except (ValueError, KeyError, TypeError, AttributeError, RuntimeError) as e:
        rec["reason"] = f"sinh hỏng: {type(e).__name__}"
        return rec
    t, old = (o.get("audio_text") or "").strip(), job["src"]["audio_text"]
    if mode == "selfcorr":
        right, wrong = str(o.get("chi_tiet_dung") or ""), str(o.get("chi_tiet_nham") or "")
        ft = fold(t)
        marks = [ft.find(m) for m in MARK if m in ft]
        if not t or not marks or not right or not wrong or fold(right) == fold(wrong):
            rec["reason"] = "thiếu dấu tự sửa / chi tiết"
        elif fold(wrong)[:12] not in ft or fold(right)[:12] not in ft[min(marks):]:
            rec["reason"] = "chi tiết đúng không nằm sau dấu sửa"
        elif not len(old) + 6 <= len(t) <= len(old) + 80:
            rec["reason"] = "đổi quá nhiều"
    else:
        if not o.get("ten_goc"):
            rec["reason"] = "không có tên"
        elif not t or fold(o.get("ten_hong") or "") == fold(o["ten_goc"]) or fold(o["ten_hong"] or "") not in fold(t):
            rec["reason"] = "tên hỏng không hợp lệ"
        elif fold(o["ten_goc"]) in fold(t):
            rec["reason"] = "còn tên gốc"
    rec["audio_text"] = t
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["selfcorr", "noisy"])
    ap.add_argument("inputs", nargs="*")
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=5)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--tag", help="mặc định d / n")
    a = ap.parse_args()
    rng = random.Random(f"c5-{a.mode}")
    jobs = sc_jobs(a, rng) if a.mode == "selfcorr" else nz_jobs(a, rng)
    tag = a.tag or ("d" if a.mode == "selfcorr" else "n")
    log = HERE / f"gen_{tag}.jsonl"
    recs = {r["id"]: r for r in map(json.loads, open(log, encoding="utf-8"))} if log.exists() else {}
    todo = [j for j in jobs if j["id"] not in recs or (recs[j["id"]].get("reason") or "").startswith("sinh hỏng")]
    print("việc:", len(jobs), "cần sinh:", len(todo), flush=True)
    api, lock = Api(a), threading.Lock()
    with open(log, "a", encoding="utf-8") as f, ThreadPoolExecutor(a.workers) as ex:
        for rec in ex.map(lambda j: run_one(api, j, a.mode), todo):
            with lock:
                recs[rec["id"]] = rec
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    n = 0
    with open(HERE / f"req_{tag}.jsonl", "w", encoding="utf-8") as f:
        for j in jobs:
            r = recs.get(j["id"]) or {}
            if r.get("reason") or "audio_text" not in r:
                continue
            s = j["src"]
            if a.mode == "selfcorr":
                out = {**s, "id": j["id"], "audio_text": r["audio_text"],
                       "distill": {"group": "selfcorr", "part": "d", "klass": "ask" if s["label"]["tool_calls"][-1]["name"] == ASK else "exec",
                                   "base_id": j["id"], "src_id": s["id"], "src_text": s["audio_text"], "edit": r["out"]}}
            else:
                out = {**s, "id": j["id"], "audio_text": r["audio_text"], "label": {"tool_calls": [], "tool_results": []},
                       "distill": {**s["distill"], "part": "c", "base_id": s["distill"]["base_id"], "src_id": s["distill"]["base_id"],
                                   "src_text": s["audio_text"], "src_calls": s["label"]["tool_calls"], "edit": r["out"]}}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            n += 1
    print("lý do:", dict(Counter((recs.get(j["id"]) or {}).get("reason") or "đạt" for j in jobs)), "->", n)
    u = Counter()
    for r in recs.values():
        for x in r.get("usage", []):
            u.update({k: v for k, v in x.items() if isinstance(v, int)})
    print("token:", dict(u), f"~${(u['prompt_tokens'] * .1 + u['completion_tokens'] * .35) / 1e6:.3f}")


if __name__ == "__main__":
    main()
