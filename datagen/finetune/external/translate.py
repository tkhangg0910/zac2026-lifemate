"""Dịch các nguồn có dấu * sang tiếng Việt qua API kiểu OpenAI (mặc định) hoặc vLLM, rồi kiểm và bỏ mẫu dịch hỏng.

    python -X utf8 external/translate.py                       # When2Call, ToolDial: hết; ToolACE: 1.5K
    python -X utf8 external/translate.py --limit 5                                # thử nhanh
    python -X utf8 external/translate.py --backend vllm --model Qwen/Qwen3-30B-A3B-Instruct-2507 --tp 4

Chỉ dịch ngôn ngữ tự nhiên: lời user (cả lịch sử), câu assistant trong lịch sử, description của tool và tham số.
Không đụng tên tool, tên tham số, giá trị tham số, kết quả tool. Khoảng 30% câu user viết theo văn nói.
Kiểm: giá trị chuỗi của call có trong câu user gốc thì phải còn trong bản dịch; không có chữ Hán; không rỗng.
Ra data/ext/<source>_vi.jsonl, id thêm ":vi". mix.py bỏ bản tiếng Anh của các dòng đã dịch;
dòng dịch hỏng không có trong _vi.jsonl nên mix.py giữ bản tiếng Anh, không mất mẫu.

Nguồn trong ROW_SOURCES (glaive, when2call, tooldial) dịch kiểu khác, cho giống giọng câu nói ZAIC: mỗi hội thoại 1 request, gán 1 "người nói"
ngẫu nhiên theo tỉ lệ đo trên train ZAIC (xưng hô, giọng vùng, từ đệm, số đọc thành chữ), Việt hoá tên người và
thành phố nước ngoài rồi sửa theo trong tham số và kết quả tool.
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter

from common import FT

OUT = FT / "data" / "ext"
# When2Call, ToolDial là nguồn ask/oos chính, đánh vào lỗi exec <-> ask của sft_v1: dịch hết. 0 = mọi dòng
TARGET = {"when2call": 0, "tooldial": 0, "toolace": 1500, "glaive": 0}
ROW_SOURCES = {"glaive", "when2call", "tooldial"}  # dịch cả hội thoại theo persona giọng ZAIC
FIXED = None  # DONE_TEXT, OOS_TEXT đã là tiếng Việt, gán lúc chạy

P_USER = ("Dịch câu người dùng nói với trợ lý ảo dưới đây sang tiếng Việt tự nhiên. Giữ nguyên tên riêng, số, mã, "
          "email, đường dẫn, ngày giờ, và mọi chữ nằm trong dấu nháy. Chỉ trả về bản dịch, không giải thích.")
P_SPOKEN = ("Dịch câu người dùng nói với trợ lý ảo dưới đây sang tiếng Việt theo văn nói thân mật, như đang nói với "
            "trợ lý trên điện thoại, ví dụ dùng \"giúp mình\", \"nha\", \"với\". Giữ nguyên tên riêng, số, mã, email, "
            "đường dẫn, ngày giờ, và mọi chữ nằm trong dấu nháy. Chỉ trả về bản dịch, không giải thích.")
P_ASSIST = "Dịch câu trả lời của trợ lý ảo dưới đây sang tiếng Việt tự nhiên, lịch sự. Chỉ trả về bản dịch."
P_DESC = ("Dịch mô tả kỹ thuật dưới đây sang tiếng Việt ngắn gọn. Giữ nguyên tên hàm, tên tham số, định dạng, "
          "giá trị ví dụ và chữ trong ngoặc vuông. Chỉ trả về bản dịch.")
HAN = re.compile(r"[一-鿿]")


def strings(v):
    if isinstance(v, str):
        yield v
    elif isinstance(v, (list, tuple)):
        for x in v:
            yield from strings(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from strings(x)


def jobs_of(r, rng):
    """-> list (đường dẫn trong row, prompt, text) cần dịch."""
    jobs = []
    for i, m in enumerate(r["messages"][1:r["train_from"]], start=1):
        if m["role"] == "user":
            jobs.append((("msg", i), P_SPOKEN if rng.random() < 0.3 else P_USER, m["content"]))
        elif m["role"] == "assistant" and m.get("content") and m["content"] not in FIXED:
            jobs.append((("msg", i), P_ASSIST, m["content"]))
    for t_i, t in enumerate(r["tools"]):
        f = t["function"]
        if f["name"] == "sys.ask_missing_info":
            continue
        if f.get("description"):
            jobs.append((("tool", t_i), P_DESC, f["description"]))
        for p, spec in (f["parameters"].get("properties") or {}).items():
            if isinstance(spec, dict) and spec.get("description"):
                jobs.append((("param", t_i, p), P_DESC, spec["description"]))
    return jobs


def apply(r, done):
    r = json.loads(json.dumps(r))
    for path, text in done.items():
        if path[0] == "msg":
            r["messages"][path[1]]["content"] = text
        elif path[0] == "tool":
            r["tools"][path[1]]["function"]["description"] = text
        else:
            r["tools"][path[1]]["function"]["parameters"]["properties"][path[2]]["description"] = text
    return r


def enum_params(r) -> dict:
    """{tên tool: {tham số có enum}}. Giá trị enum là mã (vd "off", "desktop"): ZAIC nói tiếng Việt nhưng điền mã gốc,
    nên không dịch, không bắt mã phải có trong câu nói."""
    return {t["function"]["name"]: {k for k, v in (t["function"]["parameters"].get("properties") or {}).items()
                                    if isinstance(v, dict) and v.get("enum")} for t in r.get("tools", [])}


def ok(orig, new):
    """Giá trị chuỗi của call có trong lời user gốc thì giá trị tương ứng của bản dịch (bằng nhau, trừ khi đã Việt hoá tên)
    phải có trong lời user đã dịch. So theo cả từ (en không khớp English). Bỏ qua ask: tham số của nó là tên trong schema."""
    user = lambda r: " ".join(m["content"] for m in r["messages"][1:r["train_from"]] if m["role"] == "user").lower()  # noqa: E731
    src, dst = user(orig), user(new)
    has = lambda s, text: re.search(rf"(?<!\w){re.escape(s)}(?!\w)", text) is not None  # noqa: E731
    enums = enum_params(orig)
    for c, c2 in zip(calls_after(orig, orig["train_from"]), calls_after(new, new["train_from"])):
        if c["function"]["name"] == "sys.ask_missing_info":
            continue
        a, a2 = json.loads(c["function"]["arguments"]), json.loads(c2["function"]["arguments"])
        skip = enums.get(c["function"]["name"], set())
        for k in a:
            if k in skip:
                continue
            for s, s2 in zip(strings(a[k]), strings(a2.get(k))):
                if len(s) >= 2 and has(s.lower(), src) and not has(s2.lower(), dst):
                    return False
    return True


# Tỉ lệ đo trên 1545 câu audio_text của train ZAIC: xưng anh/chị 38%, em 34%, tôi 20%, mình 7%; số đọc thành chữ 52%;
# đuôi nhé/nha/đi 44%; từ đệm à/ạ/ờ/ơi/đó 35%. Có giọng Bắc, Trung (ni, rứa), Nam (giùm, nghen, tui).
SELF = [("anh", .2), ("chị", .18), ("em", .34), ("tôi", .2), ("mình", .08)]
REGION = [("Bắc", .5, "dùng nhé, nhá, với, hộ"), ("Nam", .3, "dùng nha, nghen, giùm, dùm, coi, tui, bữa nay"),
          ("Trung", .2, "dùng ni, rứa, nớ, chi, hỉ, nghe")]
# câu mẫu tự viết theo giọng ZAIC, không lấy từ data cuộc thi
STYLE = ["Đặt báo thức sáu giờ rưỡi sáng mai giúp anh nha.", "Ờ em coi giùm chị chuyến bay đi Đà Nẵng tối nay còn chỗ không.",
         "Tháng ni tiền điện nhà mình hết bao nhiêu rứa em?", "Chuyển cho chị Lan năm trăm nghìn tiền ăn trưa hộ tôi với.",
         "Thôi khỏi, gửi tin nhắn cho anh Minh là chiều nay họp lùi lại ba giờ nhé."]


def pick(rng, items):
    x, acc = rng.random(), 0.0
    for it in items:
        acc += it[1]
        if x < acc:
            return it
    return items[-1]


def persona_prompt(rng) -> str:
    self_ = pick(rng, SELF)[0]
    region, _, words = pick(rng, REGION)
    addr = self_ if self_ in ("anh", "chị") else "bạn"
    rules = [f"Người dùng của cả hội thoại này xưng \"{self_}\", giọng miền {region} ({words}), gọi trợ lý là \"em\" hoặc không gọi."]
    rules.append("Thêm từ đệm, đuôi câu tự nhiên như ờ, à, nha, nhé, đi, với." if rng.random() < .6
                 else "Câu gọn, ít từ đệm.")
    rules.append("Trong câu người dùng, số lượng, giờ, tiền đọc thành chữ, vd 500 → năm trăm, 12 → mười hai; năm giữ chữ số."
                 if rng.random() < .5
                 else "Số giữ dạng chữ số.")
    return ("Bạn dịch dữ liệu huấn luyện cho trợ lý ảo giọng nói tiếng Việt. Câu của người dùng là lời nói vào điện thoại "
            "đã được chép thành chữ: ngắn, thân mật, tự nhiên như người Việt nói thật, không dịch từng chữ.\n"
            + "\n".join(rules) +
            "\nBỏ lời chào kiểu Hi, Hello ở đầu câu người dùng.\n"
            "Đổi tên người thường (người thân, đồng nghiệp, người nhận) và tên thành phố nước ngoài thành tên Việt "
            "(vd John → Minh, New York → Đà Nẵng); tên mới không kèm anh, chị. Giữ nguyên tên người nổi tiếng, tên phim, sách, "
            "bài hát, tên công ty, thương hiệu, mã, email, đường dẫn, mật khẩu, mã tiền tệ, đơn vị, ngày giờ viết bằng số.\n"
            "\"values\" là giá trị tham số lấy từ lời người dùng. Giá trị thuộc loại giữ nguyên ở trên thì để nguyên văn. "
            "Giá trị là chữ tiếng Anh thông thường (món ăn, thể loại, mức độ, ngày kiểu next Monday, tiêu đề, nội dung tin "
            "nhắn) thì dịch sang tiếng Việt tự nhiên. Mọi giá trị đã đổi, kể cả tên Việt hoá, ghi vào \"rename\" dạng "
            "{giá trị gốc: giá trị mới}. Bản dịch câu người dùng phải chứa nguyên văn giá trị mới, hoặc giá trị gốc nếu không đổi; "
            "giá trị toàn chữ số thì giữ chữ số.\n"
            f"\"assistant\": câu trợ lý trả lời, lịch sự, xưng em, gọi người dùng là \"{addr}\", số giữ chữ số. "
            "\"desc\": mô tả kỹ thuật, dịch ngắn gọn, giữ tên tham số.\n"
            "Ví dụ giọng câu người dùng: " + " | ".join(STYLE) + "\n"
            "Đầu vào là 1 object JSON. Trả về đúng 1 object JSON cùng các khóa user, assistant, desc, mỗi mảng cùng số phần tử "
            "và cùng thứ tự (mảng rỗng thì trả mảng rỗng), thêm khóa rename. Không giải thích.")


def calls_after(r, start):
    return [c for m in r["messages"][start:] for c in m.get("tool_calls") or []]


def row_job(r, rng):
    """1 hội thoại -> (prompt, payload JSON, paths). paths giữ chỗ để ráp bản dịch về."""
    paths = {"user": [], "assistant": [], "desc": []}
    payload = {"user": [], "assistant": [], "desc": []}
    for i, m in enumerate(r["messages"][1:r["train_from"]], start=1):
        if m["role"] == "user":
            paths["user"].append(("msg", i)); payload["user"].append(m["content"])
        elif m["role"] == "assistant" and m.get("content") and m["content"] not in FIXED:
            paths["assistant"].append(("msg", i)); payload["assistant"].append(m["content"])
    for path, _, text in jobs_of(r, rng):
        if path[0] != "msg":
            paths["desc"].append(path); payload["desc"].append(text)
    user = " ".join(payload["user"]).lower()
    keep = sorted({v for c in calls_after(r, r["train_from"]) if c["function"]["name"] != "sys.ask_missing_info"
                   for v in strings(json.loads(c["function"]["arguments"])) if len(v) >= 2 and v.lower() in user})
    payload["values"] = keep
    return persona_prompt(rng), json.dumps(payload, ensure_ascii=False), paths


def renamed(v, rename):
    """Thay theo nguyên từ, khóa dài trước: "pop" không đụng "popular", "New York City" thay trước "New York"."""
    if isinstance(v, str):
        for a in sorted(rename, key=len, reverse=True):
            v = re.sub(rf"(?<!\w){re.escape(a)}(?!\w)", lambda _, b=rename[a]: b, v)
        return v
    if isinstance(v, list):
        return [renamed(x, rename) for x in v]
    if isinstance(v, dict):
        return {k: renamed(x, rename) for k, x in v.items()}
    return v


def apply_row(r, out, paths):
    """out = JSON model trả về. -> row đã dịch, hoặc None nếu sai cấu trúc."""
    try:
        o = json.loads(strip_fence(out))
        rename = {a: b for a, b in (o.get("rename") or {}).items() if isinstance(a, str) and isinstance(b, str) and len(a) >= 2}
        done = {}
        for key in paths:
            if not paths[key]:  # model đôi khi tự viết thêm câu vào mảng rỗng: bỏ qua, không loại cả mẫu
                continue
            if key == "assistant" and isinstance(o.get(key), list):  # model hay tự trả lời thêm lượt cuối: cắt bỏ
                o[key] = o[key][:len(paths[key])]
            if not isinstance(o.get(key), list) or len(o[key]) != len(paths[key]) or not all(isinstance(x, str) for x in o[key]):
                return None
            done.update(zip(paths[key], (x.strip() for x in o[key])))
    except (json.JSONDecodeError, AttributeError):
        return None
    if any(not v or HAN.search(v) for v in done.values()):
        return None
    new = apply(r, done)
    enums = enum_params(r)
    for m in new["messages"][1:]:  # tên, giá trị đã dịch: sửa theo trong tham số (trừ mã enum) và kết quả tool
        for c in m.get("tool_calls") or []:
            if c["function"]["name"] != "sys.ask_missing_info":
                skip = enums.get(c["function"]["name"], set())
                args = {k: v if k in skip else renamed(v, rename) for k, v in json.loads(c["function"]["arguments"]).items()}
                c["function"]["arguments"] = json.dumps(args, ensure_ascii=False, separators=(",", ":"))
        if m["role"] == "tool":
            m["content"] = renamed(m["content"], rename)
    return new


BATCH = ("\nĐầu vào là một mảng JSON các chuỗi. Dịch từng chuỗi theo yêu cầu trên. Trả về đúng một mảng JSON "
         "các chuỗi, cùng số phần tử và cùng thứ tự, không thêm chữ nào khác.")


def strip_fence(s: str) -> str:
    return re.sub(r"^```(?:json)?\s*|\s*```$", "", s.strip())


def via_vllm(uniq, a):
    from vllm import LLM, SamplingParams
    import torch

    llm = LLM(a.model, tensor_parallel_size=a.tp or torch.cuda.device_count(), max_model_len=8192, seed=1234)
    outs = llm.chat([[{"role": "system", "content": p}, {"role": "user", "content": t}] for p, t in uniq],
                    SamplingParams(temperature=0, max_tokens=1024))
    return {k: o.outputs[0].text.strip() for k, o in zip(uniq, outs)}


def via_api(uniq, a):
    """API kiểu OpenAI (LLM_API_URL, LLM_API_KEY). Gom nhiều chuỗi cùng prompt vào 1 request, giữ đúng --rps.
    Kết quả ghi dần vào cache, chạy lại thì bỏ qua chuỗi đã dịch. Batch trả sai số phần tử thì dịch lẻ từng chuỗi."""
    import os
    import threading
    import time
    import urllib.request
    from concurrent.futures import ThreadPoolExecutor

    url, key = os.environ.get("LLM_API_URL", a.api_url), os.environ["LLM_API_KEY"]
    cache_path = OUT / ".cache" / "translate.jsonl"  # ngoài glob data/ext/*.jsonl của check.py và push.py
    cache_path.parent.mkdir(exist_ok=True)
    cache = {}
    if cache_path.exists():
        for line in open(cache_path, encoding="utf-8"):
            c = json.loads(line)
            cache[(c["p"], c["t"])] = c["o"]
    todo = [k for k in uniq if k not in cache]
    lock, slot = threading.Lock(), [time.monotonic()]

    def post(system, user):
        body = {"model": a.model, "temperature": 0, "max_tokens": 8192, "stream": False,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
        for attempt in range(6):
            with lock:  # chia đều request theo thời gian để không vượt --rps
                wait = slot[0] - time.monotonic()
                slot[0] = max(slot[0], time.monotonic()) + 1 / a.rps
            if wait > 0:
                time.sleep(wait)
            try:
                req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={
                    "authorization": f"Bearer {key}", "Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=180) as r:
                    return json.load(r)["choices"][0]["message"]["content"] or ""
            except Exception as e:  # noqa: BLE001  mạng, 429, 5xx: thử lại có giãn cách
                err = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"API lỗi sau 6 lần: {err}")

    out_f = open(cache_path, "a", encoding="utf-8")

    def save(k, o):
        with lock:
            cache[k] = o
            out_f.write(json.dumps({"p": k[0], "t": k[1], "o": o}, ensure_ascii=False) + "\n")
            out_f.flush()

    def run(batch):
        p = batch[0][0]
        if len(batch) > 1:
            try:
                res = json.loads(strip_fence(post(p + BATCH, json.dumps([t for _, t in batch], ensure_ascii=False))))
                if isinstance(res, list) and len(res) == len(batch) and all(isinstance(x, str) for x in res):
                    for k, o in zip(batch, res):
                        save(k, o.strip())
                    return
            except (json.JSONDecodeError, RuntimeError):
                pass
        for k in batch:
            try:
                save(k, post(k[0], k[1]).strip())
            except RuntimeError as e:
                print(f"bỏ 1 chuỗi: {e}")

    batches, cur = [], []
    for k in sorted(todo):
        if cur and (cur[0][0] != k[0] or len(cur) >= a.batch or sum(len(t) for _, t in cur) + len(k[1]) > 6000):
            batches.append(cur)
            cur = []
        cur.append(k)
    if cur:
        batches.append(cur)
    print(f"{len(uniq)} chuỗi, {len(uniq) - len(todo)} đã có trong cache, {len(batches)} request cần gửi")
    done = 0
    with ThreadPoolExecutor(max_workers=int(a.rps * 6)) as ex:
        for _ in ex.map(run, batches):
            done += 1
            if done % 50 == 0 or done == len(batches):
                print(f"  {done}/{len(batches)} request", flush=True)
    out_f.close()
    return {k: cache.get(k, "") for k in uniq}


def main():
    global FIXED
    from sft_format import DONE_TEXT, OOS_TEXT
    FIXED = {DONE_TEXT, OOS_TEXT}

    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["api", "vllm"], default="api")
    ap.add_argument("--model", default="deepseek-ai/deepseek-v4.1-flash-1017")
    ap.add_argument("--api-url", default="https://api-sf1-cdn.deploy.com/api/v1/chat/completions")
    ap.add_argument("--rps", type=float, default=3, help="số request mỗi giây tối đa của API")
    ap.add_argument("--batch", type=int, default=15, help="số chuỗi gom vào 1 request API")
    ap.add_argument("--tp", type=int, default=0, help="vllm: tensor parallel, mặc định = số GPU")
    ap.add_argument("--sources", nargs="*", default=list(TARGET))
    ap.add_argument("--limit", type=int, default=0, help="chỉ dịch N dòng mỗi nguồn, để thử")
    a = ap.parse_args()

    plan = []
    for source in [x for x in a.sources if x in ROW_SOURCES]:  # glaive: mỗi hội thoại 1 request, không gom batch
        rng = random.Random(f"translate-{source}")
        rows = [json.loads(line) for line in open(OUT / f"{source}.jsonl", encoding="utf-8")]
        rows = rng.sample(rows, min(a.limit or TARGET[source] or len(rows), len(rows)))
        jobs = [row_job(r, rng) for r in rows]
        trans = via_api([(p, t) for p, t, _ in jobs], argparse.Namespace(**{**vars(a), "batch": 1}))
        kept, why = [], Counter()
        for r, (p, t, paths) in zip(rows, jobs):
            new = apply_row(r, trans[(p, t)], paths)
            if new is None:
                why["sai cấu trúc, rỗng hoặc có chữ Hán"] += 1
            elif not ok(r, new):
                why["mất giá trị tham số"] += 1
            else:
                kept.append({**new, "id": r["id"] + ":vi", "source": f"{source}_vi", "lang": "vi"})
        with open(OUT / f"{source}_vi.jsonl", "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{source}: dịch {len(rows)}, giữ {len(kept)} ({len(kept) / max(1, len(rows)):.0%}), bỏ {dict(why)}")
    for source in [x for x in a.sources if x not in ROW_SOURCES]:
        rng = random.Random(f"translate-{source}")
        rows = [json.loads(line) for line in open(OUT / f"{source}.jsonl", encoding="utf-8")]
        rows = rng.sample(rows, min(a.limit or TARGET[source] or len(rows), len(rows)))
        plan.append((source, rows, [jobs_of(r, rng) for r in rows]))
    if not plan:
        return
    uniq = sorted({(p, t) for _, _, per_row in plan for js in per_row for _, p, t in js})
    trans = (via_api if a.backend == "api" else via_vllm)(uniq, a)
    for source, rows, per_row in plan:
        kept, why = [], Counter()
        for r, js in zip(rows, per_row):
            done = {path: trans[(p, t)] for path, p, t in js}
            if any(not v or HAN.search(v) for v in done.values()):
                why["rỗng hoặc có chữ Hán"] += 1
                continue
            new = apply(r, done)
            if not ok(r, new):
                why["mất giá trị tham số"] += 1
                continue
            kept.append({**new, "id": r["id"] + ":vi", "source": f"{source}_vi", "lang": "vi"})
        with open(OUT / f"{source}_vi.jsonl", "w", encoding="utf-8") as f:
            for r in kept:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{source}: dịch {len(rows)}, giữ {len(kept)} ({len(kept) / max(1, len(rows)):.0%}), bỏ {dict(why)}")


if __name__ == "__main__":
    main()
