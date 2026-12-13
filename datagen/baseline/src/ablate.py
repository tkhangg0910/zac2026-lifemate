"""Ablation oracle và bảng lỗi theo component (spec 5.8, 5.9, bước 9).

python -m src.ablate --config configs/baseline.yaml --mode gold_asr|gold_args|gold_route --subset dev_seen.jsonl [--run b0]
python -m src.ablate --config configs/baseline.yaml --mode hash_reasons|errors|summary --subset dev_seen.jsonl [--run b0]

Ba chế độ đầu chạy lại agent (cần vLLM; gold_args/gold_route cần cả ASR) và ghi outputs/<run>/ablate/<mode>/.
hash_reasons, errors, summary chỉ đọc kết quả baseline outputs/<run>/<subset>.jsonl (+ traces, + các ablation đã chạy).
"""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from src.agent import Agent
from src.config import REPO_ROOT, load_config
from src.data import catalog_tools, load_catalog, load_samples, read_jsonl, write_jsonl
from src.env import open_env, zaic_tools
from src.prompt import ASK
from src.scorer import (FUZZY_THRESHOLD, _args, _name_pairs, arg_type, fuzzy_params, make_report,
                        token_f1, value_equal)
from src.progress import progress
from src.trace import read_traces

RUN_MODES = ("gold_asr", "gold_args", "gold_route")
COMPONENT = {"ASR_MISS": "ASR", "TOOL_WRONG": "LLM", "ARG_MONEY": "Normaliser", "ARG_TIME": "Normaliser",
             "ARG_ID": "LLM", "ARG_ENUM": "LLM", "ARG_OTHER": "LLM", "ARG_REJECT": "Normaliser",
             "READ_EXTRA": "Policy", "READ_MISSING": "Policy", "WRITE_EXTRA": "LLM", "WRITE_MISSING": "LLM",
             "OOS_FALSE": "Router", "OOS_MISSED": "Router", "ASK_FALSE": "Router", "ASK_MISSED": "Router",
             "FUZZY_LOW": "LLM", "TIMEOUT": "Loop", "EXCEPTION": "Loop"}
ARG_CODE = {"amount": "ARG_MONEY", "number": "ARG_MONEY", "datetime": "ARG_TIME", "date": "ARG_TIME",
            "time": "ARG_TIME", "id": "ARG_ID", "enum": "ARG_ENUM"}


# ---------------------------------------------------------------- agent cho từng chế độ

class GoldArgsAgent(Agent):
    """LLM chọn đúng tên của một call gold chưa dùng -> thay arguments bằng gold (lấy call gold sớm nhất cùng tên)."""

    def run(self, sample, env, catalog):
        self._unused = list(range(len(sample["label"]["tool_calls"])))
        return super().run(sample, env, catalog)

    def adjust_call(self, call, sample):
        gold = sample["label"]["tool_calls"]
        for i in self._unused:
            if gold[i]["name"] == call.name:
                self._unused.remove(i)
                call.arguments = dict(gold[i].get("arguments") or {})
                break
        return call


class GoldRouteAgent(Agent):
    """Gold [] -> trả [] ngay; gold có ask -> ask của model được thay bằng ask gold, chưa ask thì thêm ask gold ở cuối."""

    def run(self, sample, env, catalog):
        if not sample["label"]["tool_calls"]:
            from src.trace import Trace
            self.trace = Trace(sample["id"], mode=self.mode, stop="gold_route_oos")
            return env.get_tool_calls(), env.get_state_hash(), self.trace
        return super().run(sample, env, catalog)

    def _gold_ask(self, sample):
        return next((c for c in sample["label"]["tool_calls"] if c["name"] == ASK), None)

    def adjust_call(self, call, sample):
        g = self._gold_ask(sample)
        if g and call.name == ASK:
            call.arguments = dict(g["arguments"])
        return call

    def finalize(self, sample, env, ctx):
        g = self._gold_ask(sample)
        if g and not any(c["name"] == ASK for c in env.get_tool_calls()):
            env.call(ASK, dict(g["arguments"]))


def run_mode(cfg, mode, samples, out_dir, subset_name, run_name):
    from src.main import run
    cls = {"gold_asr": Agent, "gold_args": GoldArgsAgent, "gold_route": GoldRouteAgent}[mode]
    agent = cls.from_config(cfg, "train", mode="text_oracle" if mode == "gold_asr" else "e2e")
    pred = out_dir / f"{subset_name}.jsonl"
    run(cfg, "train", samples, pred, agent, desc=f"{mode} {subset_name}")
    rep, _ = make_report(cfg["data_root"], pred, samples, out_dir / f"report_{subset_name}.json",
                         run=f"{run_name}/{mode}", split_name=subset_name, mode=mode,
                         per_sample_path=out_dir / f"per_sample_{subset_name}.jsonl")
    print(f"{mode}: score={rep['score']['mean']:.4f}")


# ---------------------------------------------------------------- phân tích offline

def _replay(root, sample_id, calls):
    env = open_env(root, "train", sample_id)
    return [env.call(c.get("name", ""), c.get("arguments") or {}) for c in calls]


def _arg_diffs(gold, pred, tools):
    """Các tham số lệch trên những cặp call cùng tên (không tính ask): [(call_name, param, loại, fuzzy_f1|None)]."""
    out = []
    for i, j in _name_pairs(gold, pred, tools):
        g, p = gold[i], pred[j]
        if g["name"] == ASK:
            continue
        props = ((tools.get(g["name"]) or {}).get("parameters") or {}).get("properties") or {}
        fz = fuzzy_params(tools, g["name"])
        ga, pa = _args(g), _args(p)
        for k in sorted(set(ga) | set(pa)):
            if k in fz:
                f = token_f1(ga.get(k, ""), pa.get(k, "")) if k in ga and k in pa else 0.0
                if f <= FUZZY_THRESHOLD:
                    out.append((g["name"], k, "fuzzy", f))
            elif not (k in ga and k in pa and value_equal(ga[k], pa[k])):
                out.append((g["name"], k, arg_type(k, ga.get(k, pa.get(k)), props.get(k) or {}), None))
    return out


def hash_reasons(samples, preds, per, root, tools, kinds):
    """Nguyên nhân lệch hash của các mẫu exec/ask bị lệch: tham số lệch theo loại trên call ghi, call bị từ chối,
    ghi thừa, ghi thiếu. Một mẫu có thể có nhiều nguyên nhân."""
    by_id = {s["id"]: s for s in samples}
    cnt, examples, n = Counter(), defaultdict(list), 0
    for x in progress(per, total=len(per), desc="hash_reasons"):
        if x["hash_ok"] or x["gold_class"] == "oos":
            continue
        n += 1
        s, calls = by_id[x["id"]], preds.get(x["id"], [])
        gold = s["label"]["tool_calls"]
        res = _replay(root, s["id"], calls)
        gw = [c for c in gold if kinds.get(c["name"], "write") == "write"]
        ok_pred = [c for c, r in zip(calls, res) if r.get("ok")]
        pw = [c for c in ok_pred if kinds.get(c.get("name"), "write") == "write"]
        reasons = set()
        if any(not r.get("ok") for r in res):
            reasons.add("rejected")
        if any(r.get("ok") and r.get("done") is False for r in res):
            reasons.add("done_false")
        gn, pn = Counter(c["name"] for c in gw), Counter(c["name"] for c in pw)
        if gn - pn:
            reasons.add("write_missing")
        if pn - gn:
            reasons.add("write_extra")
        for _, _, t, _ in _arg_diffs(gw, pw, tools):
            reasons.add({"number": "amount", "date": "time/date", "datetime": "time/date",
                         "time": "time/date"}.get(t, t if t in ("amount", "id", "enum") else "arg_other"))
        if not reasons:
            reasons.add("unknown")
        for r in reasons:
            cnt[r] += 1
            if len(examples[r]) < 5:
                examples[r].append(s["id"])
    return {"n_hash_fail": n, "reasons": {k: {"n": v, "share": v / n if n else 0.0, "examples": examples[k]}
                                          for k, v in cnt.most_common()}}


def error_codes(sample, calls, results, row, trace, tools, kinds, gold_asr_row=None) -> list[str]:
    """Mã lỗi (spec 5.9) của một mẫu điểm < 1."""
    gold = sample["label"]["tool_calls"]
    codes = []
    err = (trace or {}).get("error")
    if err == "timeout":
        codes.append("TIMEOUT")
    elif err:
        codes.append("EXCEPTION")
    if gold_asr_row is not None and gold_asr_row["score"] > row["score"]:
        codes.append("ASR_MISS")
    if not gold:
        return codes + ["OOS_MISSED"]
    if not calls:
        return codes + ["OOS_FALSE"]
    g_ask, p_ask = any(c["name"] == ASK for c in gold), any(c.get("name") == ASK for c in calls)
    if g_ask and not p_ask:
        codes.append("ASK_MISSED")
    if p_ask and not g_ask:
        codes.append("ASK_FALSE")
    if any(not r.get("ok") for r in results):
        codes.append("ARG_REJECT")

    def names(cs, kind):
        return Counter(c.get("name") for c in cs if kinds.get(c.get("name"), "write") == kind)
    ok_calls = [c for c, r in zip(calls, results) if r.get("ok")]
    gr, pr, gw, pw = names(gold, "read"), names(ok_calls, "read"), names(gold, "write"), names(ok_calls, "write")
    if pr - gr:
        codes.append("READ_EXTRA")
    if gr - pr:
        codes.append("READ_MISSING")
    if (pw - gw) and (gw - pw):
        codes.append("TOOL_WRONG")
    elif pw - gw:
        codes.append("WRITE_EXTRA")
    elif gw - pw:
        codes.append("WRITE_MISSING")
    for _, _, t, f in _arg_diffs(gold, ok_calls, tools):
        codes.append("FUZZY_LOW" if t == "fuzzy" else ARG_CODE.get(t, "ARG_OTHER"))
    return list(dict.fromkeys(codes))


def errors_table(samples, preds, per, traces, root, tools, kinds, gold_asr_per=None):
    by_id = {s["id"]: s for s in samples}
    rows, cnt, comp = [], Counter(), Counter()
    for x in progress(per, total=len(per), desc="bảng lỗi"):
        if x["score"] >= 1.0:
            continue
        s, calls = by_id[x["id"]], preds.get(x["id"], [])
        res = _replay(root, s["id"], calls)
        t = traces.get(x["id"])
        codes = error_codes(s, calls, res, x, t, tools, kinds, (gold_asr_per or {}).get(x["id"]))
        rows.append({"id": x["id"], "score": x["score"], "codes": codes,
                     "components": sorted({COMPONENT[c] for c in codes}),
                     "audio_text": s.get("audio_text"), "hyp": (t or {}).get("hyps", [None])[0],
                     "gold": s["label"]["tool_calls"], "pred": calls})
        cnt.update(codes)
        comp.update({COMPONENT[c] for c in codes})
    n_wrong = len(rows)
    top = [{"code": c, "component": COMPONENT[c], "n": k, "share": k / n_wrong,
            "examples": [{"id": r["id"], "audio_text": r["audio_text"], "hyp": r["hyp"]}
                         for r in rows if c in r["codes"]][:3]}
           for c, k in cnt.most_common(10)]
    return {"n": len(per), "n_wrong": n_wrong, "by_code": dict(cnt.most_common()),
            "by_component": dict(comp.most_common()), "top10": top}, rows


def summary_table(run_dir: Path, subset_name: str) -> str:
    base = run_dir / f"report_{subset_name}.json"
    if not base.exists():
        raise FileNotFoundError(f"chưa có {base}: chạy src.scorer cho baseline trước")
    b = json.load(open(base, encoding="utf-8"))["score"]["mean"]
    lines = [f"# Ablation oracle: {run_dir.name} / {subset_name}", "",
             "| Chế độ | Score | Điểm mất do component | Component |", "| --- | --- | --- | --- |",
             f"| baseline | {b:.4f} | | |"]
    for mode, comp in (("gold_asr", "ASR"), ("gold_args", "điền tham số (LLM + Normaliser)"), ("gold_route", "Router")):
        p = run_dir / "ablate" / mode / f"report_{subset_name}.json"
        if p.exists():
            sc = json.load(open(p, encoding="utf-8"))["score"]["mean"]
            lines.append(f"| {mode} | {sc:.4f} | {sc - b:+.4f} | {comp} |")
        else:
            lines.append(f"| {mode} | chưa chạy | | {comp} |")
    return "\n".join(lines) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--mode", required=True, choices=[*RUN_MODES, "hash_reasons", "errors", "summary"])
    ap.add_argument("--subset", default="dev_seen.jsonl")
    ap.add_argument("--run", default="b0")
    ap.add_argument("--outputs", default=str(REPO_ROOT / "outputs"))
    ap.add_argument("--limit", type=int)
    a = ap.parse_args(argv)
    cfg = load_config(a.config)
    root = cfg["data_root"]
    subset_name = Path(a.subset).stem
    run_dir = Path(a.outputs) / a.run
    samples = load_samples(root, "train", a.subset, limit=a.limit)
    if a.mode in RUN_MODES:
        out_dir = run_dir / "ablate" / a.mode
        run_mode(cfg, a.mode, samples, out_dir, subset_name, a.run)
        return
    if a.mode == "summary":
        md = summary_table(run_dir, subset_name)
        (run_dir / f"ablation_{subset_name}.md").write_text(md, encoding="utf-8")
        print(md)
        return
    pred = run_dir / f"{subset_name}.jsonl"
    preds = {r["id"]: r.get("tool_calls") or [] for r in read_jsonl(pred)}
    samples = [s for s in samples if s["id"] in preds]
    tools = catalog_tools(load_catalog(root, "train"))
    kinds = zaic_tools(root, "train").TOOLS
    per_path = run_dir / f"per_sample_{subset_name}.jsonl"
    if per_path.exists():
        per = [x for x in read_jsonl(per_path) if x["id"] in preds]
    else:
        _, per = make_report(root, pred, samples, run_dir / f"report_{subset_name}.json", run=a.run,
                             split_name=subset_name, per_sample_path=per_path)
    if a.mode == "hash_reasons":
        out = hash_reasons(samples, preds, per, root, tools, kinds)
        json.dump(out, open(run_dir / f"hash_reasons_{subset_name}.json", "w", encoding="utf-8"),
                  ensure_ascii=False, indent=1)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return
    ga_path = run_dir / "ablate" / "gold_asr" / f"per_sample_{subset_name}.jsonl"
    ga = {x["id"]: x for x in read_jsonl(ga_path)} if ga_path.exists() else None
    traces = read_traces(run_dir / "traces" / "train", set(preds))
    table, rows = errors_table(samples, preds, per, traces, root, tools, kinds, ga)
    json.dump(table, open(run_dir / f"errors_{subset_name}.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    write_jsonl(run_dir / f"errors_{subset_name}.jsonl", rows)
    if ga is None:
        print("(chưa có ablate/gold_asr: không gán được ASR_MISS)")
    print(json.dumps({k: table[k] for k in ("n", "n_wrong", "by_component", "by_code")}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
