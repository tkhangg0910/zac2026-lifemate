"""Metric ASR (eval-metric mục 1): WER/CER/SER, WER không dấu, B-WER, slot, tên liên hệ, keyword, code-switch, cắt lát.

Chạy ASR trên dev (câu cuối + các lượt user trong history) và ghi report:
python -m src.asr_metrics --config configs/baseline.yaml --subset dev_seen.jsonl --out outputs/asr/dev_seen [--limit 20] [--no-history]

Trong report.json của agent (src.scorer), mục `asr` tính từ hyps của trace (chỉ câu cuối) bằng asr_report().
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

import jiwer

from src.config import REPO_ROOT, build, load_config
from src.data import load_samples, write_jsonl
from src.progress import progress
from src.scorer import arg_type
from src.textnorm import FILLERS, is_foreign, normalize, read_digits, read_int

KEYWORDS = {"retract": ["thôi", "khỏi", "đừng", "khoan", "huỷ", "không cần"], "condition": ["nếu"],
            "negation": ["không", "chưa"]}
NUM_WORDS = {"mươi", "mười", "trăm", "nghìn", "ngàn", "triệu", "tỷ", "tỉ", "rưỡi", "phẩy"}
ENTITY_KEYS = {"name", "room", "title", "location", "address", "device", "station", "merchant"}
SLOT_TYPES = ("amount", "number", "time", "datetime", "date", "phone")


# ---------------------------------------------------------------- đơn vị đo

def _wer(refs, hyps):
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    if not pairs:
        return None
    return jiwer.wer([r for r, _ in pairs], [h for _, h in pairs])


def _cer(refs, hyps):
    pairs = [(r, h) for r, h in zip(refs, hyps) if r]
    return jiwer.cer([r for r, _ in pairs], [h for _, h in pairs]) if pairs else None


def subset_wer(refs: list[str], hyps: list[str], flag_fn) -> tuple[float | None, float | None]:
    """WER trên các token ref được đánh dấu (flag_fn(ref_tokens) -> list[bool], hoặc một hàm cho mỗi câu) và WER
    trên phần còn lại. Lỗi S/D tính cho token ref bị ảnh hưởng; chèn (I) tính vào phần không đánh dấu."""
    fns = flag_fn if isinstance(flag_fn, list) else [flag_fn] * len(refs)
    err_b = n_b = err_u = n_u = 0
    for r, h, fn in zip(refs, hyps, fns):
        if not r:
            continue
        flags = fn(r.split())
        out = jiwer.process_words(r, h)
        for ch in out.alignments[0]:
            if ch.type == "insert":
                err_u += ch.hyp_end_idx - ch.hyp_start_idx
                continue
            for i in range(ch.ref_start_idx, ch.ref_end_idx):
                if flags[i]:
                    n_b += 1
                    err_b += ch.type != "equal"
                else:
                    n_u += 1
                    err_u += ch.type != "equal"
    return (err_b / n_b if n_b else None), (err_u / n_u if n_u else None)


def _phrase_flags(phrases: set[str]):
    toks = [p.split() for p in phrases if p]

    def fn(rt):
        flags = [False] * len(rt)
        for p in toks:
            for i in range(len(rt) - len(p) + 1):
                if rt[i:i + len(p)] == p:
                    flags[i:i + len(p)] = [True] * len(p)
        return flags
    return fn


def _contains(text: str, phrase: str) -> bool:
    return bool(phrase) and f" {phrase} " in f" {text} "


# ---------------------------------------------------------------- slot từ gold

def slot_forms(kind: str, value) -> list[str]:
    """Các cách nói một giá trị gold (đã chuẩn hoá) để tìm trong transcript."""
    forms = []
    if kind in ("amount", "number") and isinstance(value, (int, float)) and not isinstance(value, bool):
        if float(value).is_integer():
            n = int(value)
            forms.append(read_int(n))
            if n and n % 1000 == 0:
                forms += [read_int(n // 1000) + " nghìn", read_int(n // 1000) + " ka"]
            if n and n % 1_000_000 == 0:
                forms.append(read_int(n // 1_000_000) + " triệu")
            if n % 1_000_000 == 500_000 and n > 1_000_000:
                forms.append(read_int(n // 1_000_000) + " triệu rưỡi")
            if n > 1_000_000 and n % 100_000 == 0 and n % 1_000_000:  # "hai triệu tám"
                forms.append(f"{read_int(n // 1_000_000)} triệu {read_int(n // 100_000 % 10)}")
            if 20 < n < 100 and n % 10:  # "bốn lăm", "hai mốt"
                forms.append(f"{read_int(n // 10)} {read_int(n).split()[-1]}")
        else:
            forms.append(normalize(str(value).replace(".", ",")))
    elif kind in ("time", "datetime") and isinstance(value, str):
        m = re.search(r"(\d{1,2}):(\d{2})", value[11:] if kind == "datetime" else value)
        if m:
            h, mi = int(m[1]), int(m[2])
            for hh in {h, h % 12 or 12}:
                base = f"{read_int(hh)} giờ"
                forms += [base] if mi == 0 else [f"{base} {read_int(mi)}"] + ([f"{base} rưỡi"] if mi == 30 else [])
    elif kind == "date" and isinstance(value, str) and re.match(r"\d{4}-\d{2}-\d{2}", value):
        d, mo = int(value[8:10]), int(value[5:7])
        forms += [f"{read_int(d)} tháng {read_int(mo)}", f"ngày {read_int(d)}"]
        if d <= 10:
            forms += [f"mùng {read_int(d)}", f"mồng {read_int(d)}"]
    elif kind == "phone" and isinstance(value, str) and value.isdigit():
        forms.append(read_digits(value))
    return [normalize(f) for f in forms]


def gold_slots(sample: dict, tools: dict) -> list[tuple[str, list[str]]]:
    out = []
    for c in (sample.get("label") or {}).get("tool_calls", []):
        props = ((tools.get(c["name"]) or {}).get("parameters") or {}).get("properties") or {}
        for k, v in (c.get("arguments") or {}).items():
            p = props.get(k) or {}
            if p.get("x-match") == "fuzzy":
                continue
            kind = "number" if k == "temperature" else arg_type(k, v, p)
            if kind in SLOT_TYPES:
                forms = slot_forms(kind, v)
                if forms:
                    out.append(("time" if kind == "datetime" else kind, forms))
    return out


def sample_entities(sample: dict, root: str, catalog_apps: dict) -> set[str]:
    """Cụm thực thể của mẫu: tên/phòng/thiết bị/địa danh trong state.json, địa chỉ profile, tên app, query contacts.search."""
    phrases = set()
    st = Path(root) / "train" / "train_environment" / sample["id"] / "state.json"
    if st.exists():
        def walk(v, key=None):
            if isinstance(v, dict):
                for k, x in v.items():
                    walk(x, k)
            elif isinstance(v, list):
                for x in v:
                    walk(x, key)
            elif isinstance(v, str) and key in ENTITY_KEYS and len(v.split()) <= 6:
                phrases.add(normalize(v))
        walk({k: v for k, v in json.load(open(st, encoding="utf-8")).items() if k != "_meta"})
    prof = sample["context"]["user_profile"]
    phrases |= {normalize(prof.get("home_address")), normalize(prof.get("work_address"))}
    phrases |= {normalize(catalog_apps.get(a, "")) for a in sample["context"]["installed_apps"]}
    for c in (sample.get("label") or {}).get("tool_calls", []):
        if c["name"] == "contacts.search" and c["arguments"].get("query"):
            phrases.add(normalize(c["arguments"]["query"]))
    return {p for p in phrases if p}


# ---------------------------------------------------------------- tổng hợp

def _dur_bin(d):
    return None if d is None else "<5s" if d < 5 else "5-10s" if d < 10 else "10-15s" if d < 15 else ">15s"


def compute(items: list[dict], root: str | None = None, tools: dict | None = None, catalog_apps=None) -> dict:
    """items: [{id, ref, hyp, turn: final|history, city, dur, sample?, asr_time?}] -> các metric ASR."""
    if not items:
        return {}
    root = root or load_config(REPO_ROOT / "configs" / "baseline.yaml")["data_root"]
    if tools is None or catalog_apps is None:
        from src.data import catalog_tools, load_catalog
        cat = load_catalog(root, "train")
        tools = catalog_tools(cat)
        catalog_apps = {a["id"]: a["name_vi"] for a in cat["apps"]}
    refs = [normalize(x["ref"]) for x in items]
    hyps = [normalize(x["hyp"]) for x in items]
    out = {
        "n": len(items),
        "wer": _wer(refs, hyps), "cer": _cer(refs, hyps),
        "wer_raw": _wer([normalize(x["ref"], "raw") for x in items], [normalize(x["hyp"], "raw") for x in items]),
        "wer_clean": _wer([normalize(x["ref"], "clean") for x in items], [normalize(x["hyp"], "clean") for x in items]),
        "wer_nodiac": _wer([normalize(x["ref"], "nodiac") for x in items], [normalize(x["hyp"], "nodiac") for x in items]),
        "ser": statistics.mean(r != h for r, h in zip(refs, hyps)),
        "oracle_wer_nbest": None,  # QUAN-Transcribe chỉ trả 1 giả thuyết
    }
    # B-WER / U-WER theo thực thể (chỉ câu cuối, cần mẫu đầy đủ)
    fin = [(i, x) for i, x in enumerate(items) if x["turn"] == "final" and x.get("sample")]
    out["b_wer"], out["u_wer"] = subset_wer(
        [refs[i] for i, _ in fin], [hyps[i] for i, _ in fin],
        [_phrase_flags(sample_entities(x["sample"], root, catalog_apps)) for _, x in fin]) if fin else (None, None)
    # code-switch WER
    out["cs_wer"], _ = subset_wer(refs, hyps, lambda rt: [is_foreign(t) for t in rt])
    # slot, tên liên hệ (câu cuối)
    slot_tot, slot_ref, slot_hyp = Counter(), Counter(), Counter()
    c_ref = c_hyp = 0
    for i, x in fin:
        for kind, forms in gold_slots(x["sample"], tools):
            slot_tot[kind] += 1
            if any(_contains(refs[i], f) for f in forms):
                slot_ref[kind] += 1
                slot_hyp[kind] += any(_contains(hyps[i], f) for f in forms)
        for c in x["sample"]["label"]["tool_calls"]:
            q = normalize(c["arguments"].get("query")) if c["name"] == "contacts.search" else ""
            if q and _contains(refs[i], q):
                c_ref += 1
                c_hyp += _contains(hyps[i], q)
    out["slot_acc"] = {k: slot_hyp[k] / slot_ref[k] for k in sorted(slot_ref)}
    out["slot_coverage"] = {k: slot_ref[k] / slot_tot[k] for k in sorted(slot_tot)}
    out["slot_n"] = dict(sorted(slot_ref.items()))
    out["contact_acc"] = c_hyp / c_ref if c_ref else None
    out["contact_n"] = c_ref
    # keyword recall / precision
    kw = {}
    tot_r = tot_h = tot_m = 0
    for group, words in KEYWORDS.items():
        for w in words:
            r = sum(f" {ref} ".count(f" {w} ") for ref in refs)
            h = sum(f" {hyp} ".count(f" {w} ") for hyp in hyps)
            m = sum(min(f" {ref} ".count(f" {w} "), f" {hyp} ".count(f" {w} ")) for ref, hyp in zip(refs, hyps))
            kw[w] = {"group": group, "n_ref": r, "recall": m / r if r else None, "precision": m / h if h else None}
            if group != "negation":
                tot_r, tot_h, tot_m = tot_r + r, tot_h + h, tot_m + m
    out["kw_recall"] = tot_m / tot_r if tot_r else None
    out["kw_precision"] = tot_m / tot_h if tot_h else None
    out["keywords"] = kw
    # cắt lát
    groups = defaultdict(list)
    for i, x in enumerate(items):
        raw = normalize(x["ref"], "raw")
        keys = [f"city={x.get('city')}", f"turn={x['turn']}", f"dur={_dur_bin(x.get('dur'))}",
                f"english={'yes' if any(is_foreign(t) for t in refs[i].split()) else 'no'}",
                f"num_words={'yes' if NUM_WORDS & set(raw.split()) else 'no'}",
                f"neu={'yes' if 'nếu' in raw.split() else 'no'}",
                f"filler={'yes' if FILLERS & set(raw.split()) else 'no'}"]
        for k in keys:
            groups[k].append(i)
    out["slices"] = {k: {"n": len(ix), "wer": _wer([refs[i] for i in ix], [hyps[i] for i in ix])}
                     for k, ix in sorted(groups.items())}
    out["by_city"] = {k.split("=", 1)[1]: v for k, v in out["slices"].items() if k.startswith("city=")}
    t = [x["asr_time"] for x in items if x.get("asr_time") is not None]
    if t:
        rtf = [x["asr_time"] / x["dur"] for x in items if x.get("asr_time") is not None and x.get("dur")]
        out["time"] = {"mean": statistics.mean(t), "max": max(t), "rtf_mean": statistics.mean(rtf) if rtf else None}
    return out


def asr_report(samples: list[dict], traces: dict) -> dict:
    """Mục asr của report.json: câu cuối của các mẫu có trace và có audio_text."""
    items = []
    for s in samples:
        t = traces.get(s["id"])
        if not t or not t.get("hyps") or "audio_text" not in s or t.get("mode") == "text_oracle":
            continue
        items.append({"id": s["id"], "ref": s["audio_text"], "hyp": t["hyps"][0], "turn": "final", "sample": s,
                      "city": s["context"]["user_profile"]["city"], "dur": t.get("timing", {}).get("audio_dur"),
                      "asr_time": t.get("timing", {}).get("asr")})
    return compute(items)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--subset", default="dev_seen.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--no-history", action="store_true")
    ap.add_argument("--asr-batch", type=int, default=16, help="số câu gom mỗi lần gọi ASR (1 = từng câu)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    root = cfg["data_root"]
    samples = load_samples(root, "train", a.subset, limit=a.limit)
    t0 = time.perf_counter()
    asr = build("asr", cfg)
    load_s = time.perf_counter() - t0
    jobs = []
    for s in samples:
        city = s["context"]["user_profile"]["city"]
        jobs.append({"id": s["id"], "audio": s["audio"], "ref": s["audio_text"], "turn": "final", "city": city, "sample": s})
        if not a.no_history:
            for j, h in enumerate(x for x in s["history"] if x["role"] == "user"):
                jobs.append({"id": f"{s['id']}#u{j + 1}", "audio": h["audio"], "ref": h.get("audio_text", ""),
                             "turn": "history", "city": city})
    asr.warmup(str(Path(root) / "train" / jobs[0]["audio"]))
    size = max(1, a.asr_batch)
    chunks = [jobs[i:i + size] for i in range(0, len(jobs), size)]
    for chunk in progress(chunks, total=len(chunks), desc="ASR", unit="lô"):
        paths = [str(Path(root) / "train" / x["audio"]) for x in chunk]
        try:
            outs = asr.transcribe_batch(paths, chunk_size=len(paths))
            times = [asr.timings.get(p, {}) for p in paths]
        except Exception:  # lỗi một lô: lùi về từng câu
            outs, times = [], []
            for p in paths:
                try:
                    outs.append(asr.transcribe(p))
                    times.append(dict(asr.last_timing))
                except Exception:
                    outs.append([""])
                    times.append({})
        for x, h, t in zip(chunk, outs, times):
            x["hyp"] = h[0] if isinstance(h, list) else h
            x["dur"], x["asr_time"] = t.get("audio_dur", 0.0), t.get("asr", 0.0)
    out = Path(a.out)
    write_jsonl(out / "hyps.jsonl", [{k: v for k, v in x.items() if k != "sample"} for x in jobs])
    rep = {"subset": a.subset, "load_s": load_s, "final": compute([x for x in jobs if x["turn"] == "final"], root),
           "all": compute(jobs, root)}
    json.dump(rep, open(out / "asr_report.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    f = rep["final"]
    print(json.dumps({k: f.get(k) for k in ("n", "wer", "cer", "wer_nodiac", "b_wer", "slot_acc", "contact_acc",
                                            "kw_recall", "by_city", "time")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
