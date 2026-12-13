"""Gắn think của DeepSeek vào hàng SFT có sẵn, giữ nguyên nhãn (đã QC).

Mỗi lượt assistant k >= train_from: gửi messages[:k] (bỏ think cũ) cho thầy. Thầy ra cùng quyết định với nhãn thì lấy
reasoning_content của thầy gắn vào lượt k; khác thì để trống. Không chạy ToolEnv: kết quả tool lấy từ hàng.
Hàng ra có reasoning_content, sft_format.tokenize_with_mask sẽ học cả think (chạy với enable_thinking=True).

Chạy từ thư mục baseline, cần LLM_API_KEY:
    set -a; . ../.env; set +a
    python -X utf8 ../finetune/external/think_label.py --config configs/deepseek.yaml \
        --inp ../finetune/data/distill/distill_full_qc.jsonl --out ../finetune/data/distill/think/distill_full_think.jsonl
--inp nhận hàng hội thoại (messages, train_from) hoặc mẫu ZAIC (dựng bằng build_conversation, bảng ngày như v6).
Chạy lại thì bỏ qua id đã có trong --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, os.getcwd())
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import build, load_config  # noqa: E402
from src.data import load_catalog, read_jsonl, sample_class  # noqa: E402
from src.env import zaic_tools  # noqa: E402
from sft_format import build_conversation  # noqa: E402
from distill_solve import track_usage  # noqa: E402

ASK = "sys.ask_missing_info"
LONG = 30  # chuỗi dài hơn (nội dung tin nhắn, ghi chú) thầy diễn đạt khác là thường: chỉ cần có tham số


def same_args(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, str) and isinstance(y, str):
            if len(x) <= LONG and x.strip().casefold() != y.strip().casefold():
                return False
        elif x != y:
            return False
    return True


def matches(label: dict, step, kinds: dict) -> bool:
    """label: lượt assistant của hàng (1 call hoặc câu chốt). step: Step của thầy (có thể nhiều call song song)."""
    if not label.get("tool_calls"):
        return step.finish
    f = label["tool_calls"][0]["function"]
    args = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
    # câu hỏi lại diễn đạt tự do; call đọc không đổi state, nhãn đã bị normaliser bỏ tham số lọc tuỳ chọn: chỉ so tên
    if f["name"] == ASK or kinds.get(f["name"]) == "read":
        return any(c.name == f["name"] for c in step.calls)
    return any(c.name == f["name"] and same_args(args or {}, c.arguments or {}) for c in step.calls)


def label_row(llm, row: dict, kinds: dict) -> dict:
    """Hàng đã gắn trước đó (có think.status) thì chỉ hỏi lại các lượt miss."""
    msgs, st = row["messages"], []
    old = iter((row.get("think") or {}).get("status") or [])
    out = [dict(m) for m in msgs]
    for k in range(row["train_from"], len(msgs)):
        if msgs[k]["role"] != "assistant":
            continue
        prev = next(old, None)
        if prev and not prev.startswith("miss"):
            st.append(prev)
            continue
        ctx = [{kk: v for kk, v in m.items() if kk != "reasoning_content"} for m in msgs[:k]]
        step = llm.step(ctx, row["tools"])
        if not matches(msgs[k], step, kinds):
            st.append("miss:" + ",".join(c.name for c in step.calls))
        elif not step.reasoning.strip():
            st.append("empty")
        else:
            out[k]["reasoning_content"] = step.reasoning.strip()
            st.append("hit")
    return {**row, "messages": out, "think": {"turns": len(st), "hits": st.count("hit"), "status": st}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--budget", type=float, default=3.0)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--redo-miss", action="store_true", help="chỉ hỏi lại các lượt miss của hàng đã có trong --out")
    a = ap.parse_args()
    cfg = load_config(a.config)
    rows, catalog = [], None
    for s in read_jsonl(a.inp):
        if "messages" not in s:
            catalog = catalog or load_catalog(cfg["data_root"] if cfg["data_root"] != "." else os.environ["ZAIC_DATA_ROOT"],
                                              "train")
            m, tools, tf = build_conversation(s, catalog, s["audio_text"], None, date_table=True)
            s = {"id": f"{s['id']}:gold", "class": sample_class(s["label"]["tool_calls"]), "messages": m,
                 "tools": tools, "train_from": tf}
        rows.append(s)
    rows = rows[:a.limit] if a.limit else rows
    prev = [json.loads(l) for l in open(a.out, encoding="utf-8")] if os.path.exists(a.out) else []
    if a.redo_miss:  # hỏi lại lượt miss (sau khi nới luật khớp); viết lại file với hàng không miss trước
        miss = lambda r: any(s.startswith("miss") for s in r["think"]["status"])  # noqa: E731
        with open(a.out, "w", encoding="utf-8") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in prev if not miss(r))
        todo = [r for r in prev if miss(r)]
    else:
        done = {r["id"] for r in prev}
        todo = [r for r in rows if r["id"] not in done]
    kinds = zaic_tools(os.environ["ZAIC_DATA_ROOT"], "train").TOOLS
    llm = build("llm", cfg)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    total = track_usage(llm, str(Path(a.out).with_suffix(".usage.jsonl")), a.budget)
    lock, f, n = threading.Lock(), open(a.out, "a", encoding="utf-8"), [0]

    def one(r):
        try:
            res = label_row(llm, r, kinds)
        except Exception as e:  # lỗi API: bỏ qua, chạy lại sẽ làm tiếp
            print(f"{r['id']}: {type(e).__name__}: {e}", flush=True)
            return
        with lock:
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            n[0] += 1
            if n[0] % 50 == 0:
                print(f"{n[0]}/{len(todo)} ${total[0]:.3f}", flush=True)

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, todo))
    out = [json.loads(l) for l in open(a.out, encoding="utf-8")]
    t, h = sum(r["think"]["turns"] for r in out), sum(r["think"]["hits"] for r in out)
    print(f"{len(out)}/{len(rows)} hàng, lượt có think {h}/{t} ({h / max(t, 1):.1%}), chi phí ${total[0]:.3f}", flush=True)


if __name__ == "__main__":
    main()
