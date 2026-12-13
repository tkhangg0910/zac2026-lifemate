"""Chạy agent trên một split, ghi submission.jsonl + traces/<split>/<id>.json (spec mục 3.2, 6).

python -m src.main --config configs/baseline.yaml --split public_test --out outputs/b0/submission.jsonl [--limit 20] [--ids a,b]
python -m src.main --config configs/baseline.yaml --split train --subset dev_seen.jsonl --out outputs/b0/dev_seen.jsonl
python -m src.main --config configs/baseline.yaml --split train --oracle --out outputs/oracle/train.jsonl
python -m src.main --config configs/baseline.yaml --split train --mode oracle_loop --out outputs/oracle_loop/train.jsonl
python -m src.main --config configs/baseline.yaml --split public_test --out outputs/b0/submission.jsonl --workers 8 --asr-batch 16
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from src.config import load_config
from src.data import load_catalog, load_samples
from src.env import open_env, zaic_tools
from src.progress import progress
from src.trace import Trace


def make_agent(cfg: dict, split: str, oracle: bool = False, mode: str = "e2e"):
    if oracle:
        from src.agent import OracleAgent
        return OracleAgent(split)
    from src.agent import Agent
    return Agent.from_config(cfg, split, mode=mode)


def transcribe_paths(asr, root: str, split: str, rels: list[str], asr_batch: int,
                     desc: str | None = None) -> dict[str, str]:
    """ASR theo lô cho các audio (đường dẫn tương đối trong split) -> {rel: transcript}.
    Lỗi một lô thì lùi về từng file, file lỗi nhận transcript rỗng."""
    out: dict[str, str] = {}
    size = max(1, int(asr_batch))
    chunks = [rels[i:i + size] for i in range(0, len(rels), size)]
    bar = progress(chunks, total=len(chunks), desc=f"{desc or 'ASR'} asr", unit="lô")
    t0 = time.perf_counter()
    for chunk in bar:
        paths = [str(Path(root) / split / r) for r in chunk]
        try:
            outs = asr.transcribe_batch(paths, chunk_size=len(paths))
        except Exception:
            outs = []
            for p in paths:
                try:
                    outs.append(asr.transcribe(p))
                except Exception:
                    outs.append([""])
        for r, h in zip(chunk, outs):
            out[r] = h[0] if isinstance(h, list) else h
        if hasattr(bar, "set_postfix_str"):
            bar.set_postfix_str(f"{len(out)} file, {time.perf_counter() - t0:.1f}s", refresh=False)
    return out


def precompute_hyps(asr, root: str, split: str, samples: list[dict], asr_batch: int,
                    desc: str | None = None) -> dict[str, str]:
    """Chạy ASR theo lô cho câu cuối của mỗi mẫu trước vòng lặp agent -> {id: transcript}."""
    texts = transcribe_paths(asr, root, split, [s["audio"] for s in samples], asr_batch, desc)
    return {s["id"]: texts.get(s["audio"], "") for s in samples}


def history_audio(samples: list[dict]) -> list[str]:
    """Audio (tương đối trong split) của các lượt user trong history, không trùng, giữ thứ tự."""
    seen: dict[str, None] = {}
    for s in samples:
        for turn in s.get("history") or []:
            if turn.get("role") == "user" and turn.get("audio"):
                seen.setdefault(turn["audio"], None)
    return list(seen)


def attach_history_text(samples: list[dict], texts: dict[str, str] | None = None) -> int:
    """Gán turn["asr_text"] cho lượt user trong history (prompt history_mode: asr). texts = {audio: transcript};
    None thì dùng audio_text gold (chế độ text_oracle). -> số lượt đã gán."""
    n = 0
    for s in samples:
        for turn in s.get("history") or []:
            if turn.get("role") != "user":
                continue
            text = turn.get("audio_text") if texts is None else texts.get(turn.get("audio") or "")
            if text:
                turn["asr_text"] = text
                n += 1
    return n


def cold_timeout(trace, env) -> bool:
    """Timeout mà LLM chưa trả bước nào và env chưa có call nào (thường do vLLM khởi động nguội).
    Chạy lại trên chính env đó không vi phạm luật "mỗi mẫu một ToolEnv": state vẫn nguyên, chưa có call."""
    return getattr(trace, "stop", None) == "timeout" and not getattr(trace, "steps", None) \
        and not env.get_tool_calls()


def warmup_llm(agent, catalog: dict, sample: dict, n: int) -> None:
    """Request mồi tới LLM với prompt của mẫu đầu (độ dài thật), n request song song = số worker."""
    llm = getattr(agent, "llm", None)
    if not hasattr(llm, "warmup") or not hasattr(agent, "prompt"):
        return
    try:
        messages, tools = agent.prompt.build(sample, catalog, [sample.get("audio_text") or "xin chào"])
        print(f"warmup LLM ({n} request) {llm.warmup(messages, tools, n=n):.1f}s", flush=True)
    except Exception as e:  # warm-up lỗi không chặn lần chạy; mẫu timeout nguội sẽ được chạy lại
        print(f"warmup LLM lỗi: {type(e).__name__}: {e}", flush=True)


def _run_one(agent, root: str, split: str, catalog: dict, sample: dict, trace_dir: Path):
    """Chạy một mẫu trên một agent riêng; lỗi bất kỳ vẫn trả dòng với calls đã chạy và hash hiện tại."""
    t0 = time.perf_counter()
    env = open_env(root, split, sample["id"])
    try:
        calls, h, trace = agent.run(sample, env, catalog)
        if cold_timeout(trace, env):  # LLM chưa trả bước nào, env chưa có call: chạy lại 1 lần trên cùng env
            calls, h, trace = agent.run(sample, env, catalog)
            trace.retried = True
    except Exception as e:  # không mất mẫu
        calls, h = env.get_tool_calls(), env.get_state_hash()
        trace = getattr(agent, "trace", None)
        if trace is None or trace.id != sample["id"]:
            trace = Trace(sample["id"])
        trace.error = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"
    trace.tool_calls, trace.state_hash = calls, h
    trace.timing["total"] = time.perf_counter() - t0
    trace.write(trace_dir)
    return {"id": sample["id"], "tool_calls": calls, "state_hash": h}, trace


def run(cfg: dict, split: str, samples: list[dict], out: str | Path, agent, desc: str | None = None,
        workers: int = 1, asr_batch: int = 16) -> list[dict]:
    """Chạy samples, mỗi mẫu một ToolEnv. ASR gom lô trước; `workers` > 1 chạy song song các mẫu (vLLM tự batch)."""
    root = cfg["data_root"]
    zaic_tools(root, split)
    catalog = load_catalog(root, split)
    out = Path(out)
    trace_dir = out.parent / "traces" / split
    out.parent.mkdir(parents=True, exist_ok=True)

    # ASR theo lô: nhanh hơn nhiều so với từng mẫu, và worker không cần chạm model ASR.
    if samples and getattr(agent, "asr", None) is not None and getattr(agent, "mode", "e2e") == "e2e" \
            and getattr(agent, "hyps", None) is None:
        t_asr = time.perf_counter()
        agent.hyps = precompute_hyps(agent.asr, root, split, samples, asr_batch, desc)
        print(f"ASR lô {len(samples)} mẫu ({asr_batch}/lô) trong {time.perf_counter() - t_asr:.1f}s", flush=True)
    elif samples and hasattr(agent, "warmup"):  # load + warm-up đo riêng, không tính vào mẫu
        t_w = time.perf_counter()
        agent.warmup(samples[0])
        print(f"warmup {time.perf_counter() - t_w:.1f}s", flush=True)

    # Lời user các lượt trước cho prompt (history_mode: asr): ASR audio history, hoặc gold khi text_oracle.
    if samples and getattr(getattr(agent, "prompt", None), "history_mode", None) == "asr":
        if getattr(agent, "mode", "e2e") == "text_oracle":
            n_hist = attach_history_text(samples)
        elif getattr(agent, "asr", None) is not None:
            t_h = time.perf_counter()
            rels = history_audio(samples)
            n_hist = attach_history_text(samples, transcribe_paths(agent.asr, root, split, rels, asr_batch,
                                                                    f"{desc or 'ASR'} history"))
            print(f"ASR history {len(rels)} audio trong {time.perf_counter() - t_h:.1f}s", flush=True)
        else:
            n_hist = 0
        print(f"history: {n_hist} lượt user có transcript", flush=True)

    n = max(1, int(workers))
    if samples:
        warmup_llm(agent, catalog, samples[0], n)
    rows: list[dict] = []
    with open(out, "w", encoding="utf-8") as f:
        if n == 1:
            bar = progress(samples, total=len(samples), desc=desc or out.stem)
            for sample in bar:
                row, trace = _run_one(agent, root, split, catalog, sample, trace_dir)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
                if hasattr(bar, "set_postfix_str"):
                    bar.set_postfix_str(f"{trace.timing['total']:.1f}s/mẫu, {len(row['tool_calls'])} call"
                                        + (", lỗi" if trace.error else ""), refresh=False)
        else:
            found: dict[str, tuple[dict, object]] = {}
            with ThreadPoolExecutor(max_workers=n) as ex:
                futs = {ex.submit(_run_one, agent.clone(), root, split, catalog, s, trace_dir): s for s in samples}
                bar = progress(as_completed(futs), total=len(futs), desc=f"{desc or out.stem} x{n}")
                for fut in bar:
                    sample = futs[fut]
                    try:
                        found[sample["id"]] = fut.result()
                    except Exception as e:  # lỗi ngoài agent: vẫn có dòng nộp rỗng
                        env = open_env(root, split, sample["id"])
                        trace = Trace(sample["id"])
                        trace.error = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"
                        trace.write(trace_dir)
                        found[sample["id"]] = (
                            {"id": sample["id"], "tool_calls": [], "state_hash": env.get_state_hash()}, trace)
                    if hasattr(bar, "set_postfix_str"):
                        tr = found[sample["id"]][1]
                        bar.set_postfix_str(f"{getattr(tr, 'timing', {}).get('total', 0):.1f}s/mẫu"
                                            + (", lỗi" if getattr(tr, "error", None) else ""), refresh=False)
            for sample in samples:  # giữ đúng thứ tự file input
                row = found[sample["id"]][0]
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                rows.append(row)
    print(f"{len(rows)} dòng -> {out}", flush=True)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--split", required=True, choices=["train", "public_test", "private_test"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--subset")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids")
    ap.add_argument("--oracle", action="store_true", help="replay label.tool_calls (chỉ train)")
    ap.add_argument("--mode", default="e2e", choices=["e2e", "text_oracle", "oracle_loop"],
                    help="text_oracle: hyps = audio_text gold; oracle_loop: thêm LLM giả phát gold call qua vòng lặp")
    ap.add_argument("--workers", type=int, default=1, help="số mẫu chạy song song (nên <= --max-num-seqs của vLLM)")
    ap.add_argument("--asr-batch", type=int, default=16,
                    help="số audio gom mỗi lần gọi ASR trước vòng lặp (1 = từng mẫu)")
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    samples = load_samples(cfg["data_root"], a.split, a.subset, a.ids.split(",") if a.ids else None, a.limit)
    agent = make_agent(cfg, a.split, a.oracle, a.mode)
    run(cfg, a.split, samples, a.out, agent, workers=a.workers, asr_batch=a.asr_batch)


if __name__ == "__main__":
    main()
