"""Phần report.json tính từ trace và cắt lát (eval-metric 2.3, 3.2, 4.1). Trace thiếu thì mục tương ứng để trống."""
from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

from src.asr_metrics import asr_report
from src.trace import read_traces


def _q(xs: list[float], q: float) -> float:
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))] if s else 0.0


def latency(traces: dict, time_budget_s: float = 22.0) -> dict:
    tot = [t["timing"]["total"] for t in traces.values() if "total" in t.get("timing", {})]
    if not tot:
        return {}
    tm = [t["timing"] for t in traces.values()]
    steps = [s for x in tm for s in x.get("steps", [])]
    asr = [x["asr"] for x in tm if "asr" in x]
    rtf = [x["asr"] / x["audio_dur"] for x in tm if x.get("audio_dur")]
    prefill = [sum(s.get("ttft", 0) for s in x.get("steps", [])) for x in tm]
    # không stream thì chỉ có `llm` (prefill + decode) cho mỗi bước: tính cả vào decode
    decode = [sum(s.get("decode", s.get("llm", 0)) for s in x.get("steps", [])) for x in tm]
    other = [max(0.0, x.get("total", 0) - x.get("asr", 0) - p - d) for x, p, d in zip(tm, prefill, decode)]
    gen = sum(s.get("gen_tokens", 0) for s in steps)
    dec = sum(s.get("decode", s.get("llm", 0)) for s in steps)
    ptok = [x["prompt_tokens"] for x in tm if x.get("prompt_tokens")]
    return {
        "n": len(tot), "mean": statistics.mean(tot), "p50": _q(tot, .5), "p90": _q(tot, .9), "p95": _q(tot, .95),
        "p99": _q(tot, .99), "max": max(tot),
        "n_over_15s": sum(t > 15 for t in tot), "n_over_20s": sum(t > 20 for t in tot),
        "n_over_25s": sum(t > 25 for t in tot),
        "n_timeout": sum(t.get("error") == "timeout" for t in traces.values()),
        "asr_rtf": statistics.mean(rtf) if rtf else 0.0, "asr_rtf_p95": _q(rtf, .95),
        "decode_tok_s": gen / dec if dec else 0.0,
        "prompt_tokens": {"mean": statistics.mean(ptok), "p95": _q(ptok, .95), "max": max(ptok)} if ptok else {},
        "agent_steps_mean": statistics.mean(len(x.get("steps", [])) for x in tm),
        "stage_mean": {"asr": statistics.mean(asr) if asr else 0.0, "prefill": statistics.mean(prefill),
                       "decode": statistics.mean(decode), "other": statistics.mean(other)},
    }


def loop_validity(traces: dict, max_steps: int = 8) -> dict:
    if not traces:
        return {}
    ts = list(traces.values())
    n_raw = sum(len(s.get("calls", [])) + s.get("parse_errors", 0) for t in ts for s in t.get("steps", []))
    n_parse = sum(s.get("parse_errors", 0) for t in ts for s in t.get("steps", []))
    n_val = sum(len(s.get("validate", [])) for t in ts for s in t.get("steps", []))
    n_val_bad = sum(not v.get("ok", True) for t in ts for s in t.get("steps", []) for v in s.get("validate", []))
    return {
        "parse_error": n_parse / n_raw if n_raw else 0.0,
        "validate_reject": n_val_bad / n_val if n_val else 0.0,
        "hit_max_steps": sum(len(t.get("steps", [])) >= max_steps for t in ts) / len(ts),
        "exception": sum(bool(t.get("error")) and t.get("error") != "timeout" for t in ts) / len(ts),
    }


def _bin_tokens(n):
    return None if not n else "<6K" if n < 6000 else "6-9K" if n < 9000 else ">9K"


def slices(samples: list[dict], per_sample: list[dict], traces: dict) -> dict:
    """Điểm trung bình theo app (trong gold), số call gold, có history, có "nếu", số prompt token."""
    by_id = {s["id"]: s for s in samples}
    groups = defaultdict(list)
    for x in per_sample:
        s = by_id[x["id"]]
        gold = s["label"]["tool_calls"]
        for app in sorted({c["name"].split(".", 1)[0] for c in gold}):
            groups[f"app={app}"].append(x["score"])
        groups[f"n_gold={len(gold)}"].append(x["score"])
        groups[f"history={'yes' if s['history'] else 'no'}"].append(x["score"])
        groups[f"neu={'yes' if 'nếu' in s.get('audio_text', '').lower() else 'no'}"].append(x["score"])
        b = _bin_tokens(traces.get(x["id"], {}).get("timing", {}).get("prompt_tokens"))
        if b:
            groups[f"prompt={b}"].append(x["score"])
    return {k: {"n": len(v), "score": statistics.mean(v)} for k, v in sorted(groups.items())}


def from_traces(trace_dir: str | Path, samples: list[dict], per_sample: list[dict]) -> dict:
    traces = read_traces(trace_dir, {s["id"] for s in samples}) if Path(trace_dir).is_dir() else {}
    return {"asr": asr_report(samples, traces), "latency": latency(traces), "loop": loop_validity(traces),
            "slices": slices(samples, per_sample, traces)}
