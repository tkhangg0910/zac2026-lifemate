"""Scorer local theo công thức BTC (spec 5.6) và metric chẩn đoán (eval-metric 2.1, 2.2).

python -m src.scorer --split train --pred outputs/b0/dev_seen.jsonl --subset dev_seen.jsonl --report outputs/b0/report.json

Giả định (cần đối chiếu leaderboard): tham số có ở một bên mà thiếu ở bên kia là không match; giá trị rỗng
(None, "", [], {}) coi như không truyền, giống validator của zaic_tools.
"""
from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

from src.config import REPO_ROOT, load_config
from src.data import catalog_tools, load_catalog, load_samples, read_jsonl, sample_class
from src.env import gold_hashes, open_env, zaic_tools
from src.progress import progress

GOLD_HASH_CACHE = REPO_ROOT / "splits" / "gold_hashes.json"
EMPTY = (None, "", [], {})
FUZZY_THRESHOLD = 0.6
ASK = "sys.ask_missing_info"
CLASSES = ("exec", "ask", "oos")

_DATETIME = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}")
_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_TIME = re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$")


# ---------------------------------------------------------------- so khớp call

def _norm_str(s: str) -> str:
    return " ".join(unicodedata.normalize("NFC", s).lower().split())


def _tokens(s) -> list[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", str(s)).lower())


def token_f1(a, b) -> float:
    ta, tb = Counter(_tokens(a)), Counter(_tokens(b))
    if not ta and not tb:
        return 1.0
    common = sum((ta & tb).values())
    if common == 0:
        return 0.0
    p, r = common / sum(tb.values()), common / sum(ta.values())
    return 2 * p * r / (p + r)


def _scalar_key(v):
    return ("s", _norm_str(v)) if isinstance(v, str) else (type(v).__name__ if isinstance(v, bool) else "n", v)


def value_equal(a, b) -> bool:
    """So giá trị non-fuzzy: chuỗi chuẩn hoá; số/bool bằng nhau (bool khác số); list scalar như tập; còn lại so JSON."""
    if isinstance(a, str) and isinstance(b, str):
        return _norm_str(a) == _norm_str(b)
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return a == b
    if isinstance(a, list) and isinstance(b, list):
        if all(not isinstance(x, (dict, list)) for x in a + b):
            return {_scalar_key(x) for x in a} == {_scalar_key(x) for x in b}
        return json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)
    return json.dumps(a, sort_keys=True, ensure_ascii=False) == json.dumps(b, sort_keys=True, ensure_ascii=False)


def _args(call: dict) -> dict:
    return {k: v for k, v in (call.get("arguments") or {}).items() if v not in EMPTY}


def fuzzy_params(tools: dict, name: str) -> set[str]:
    props = ((tools.get(name) or {}).get("parameters") or {}).get("properties") or {}
    return {k for k, p in props.items() if p.get("x-match") == "fuzzy"}


def call_match(gold: dict, pred: dict, tools: dict) -> bool:
    if gold.get("name") != pred.get("name"):
        return False
    ga, pa = _args(gold), _args(pred)
    if gold["name"] == ASK:
        return ga.get("tool_name") == pa.get("tool_name") and ga.get("params") == pa.get("params")
    if set(ga) != set(pa):
        return False
    fz = fuzzy_params(tools, gold["name"])
    for k in ga:
        if k in fz:
            if token_f1(ga[k], pa[k]) <= FUZZY_THRESHOLD:
                return False
        elif not value_equal(ga[k], pa[k]):
            return False
    return True


def match_calls(gold_calls: list[dict], pred_calls: list[dict], tools: dict) -> list[tuple[int, int]]:
    """Ghép greedy một-một: duyệt gold theo thứ tự, lấy pred chưa dùng đầu tiên match. -> [(gold_i, pred_j)]"""
    used, pairs = set(), []
    for i, g in enumerate(gold_calls):
        for j, p in enumerate(pred_calls):
            if j not in used and call_match(g, p, tools):
                used.add(j)
                pairs.append((i, j))
                break
    return pairs


def prf(m: int, n_pred: int, n_gold: int) -> tuple[float, float, float]:
    p = m / n_pred if n_pred else 0.0
    r = m / n_gold if n_gold else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def score_sample(pred_calls: list[dict], pred_hash: str, gold_calls: list[dict], gold_hash: str, catalog: dict) -> dict:
    """{"score", "hash_ok", "m", "u", "p", "r", "f1"}; f1 là F1 bỏ qua hash (tie-break tầng 1)."""
    tools = catalog_tools(catalog) if "apps" in catalog else catalog
    if not gold_calls:
        ok = float(not pred_calls)
        return {"score": ok, "hash_ok": pred_hash == gold_hash, "m": 0, "u": len(pred_calls),
                "p": ok, "r": ok, "f1": ok}
    m = len(match_calls(gold_calls, pred_calls, tools))
    p, r, f1 = prf(m, len(pred_calls), len(gold_calls))
    hash_ok = pred_hash == gold_hash
    return {"score": f1 if hash_ok and m else 0.0, "hash_ok": hash_ok, "m": m, "u": len(pred_calls) - m,
            "p": p, "r": r, "f1": f1}


# ---------------------------------------------------------------- chẩn đoán cấp call

def arg_type(name: str, value, prop: dict) -> str:
    """Loại tham số non-fuzzy cho arg_exact: amount, datetime, date, time, id, enum, phone, number, bool, text."""
    if prop.get("enum"):
        return "enum"
    if prop.get("x-ref") or name == "id" or name.endswith("_id"):
        return "id"
    if "phone" in name:
        return "phone"
    if name == "amount":
        return "amount"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, (int, float)):
        return "number"
    if isinstance(value, str):
        if prop.get("format") == "date-time" or _DATETIME.match(value):
            return "datetime"
        if prop.get("format") == "date" or _DATE.match(value):
            return "date"
        if prop.get("format") == "time" or _TIME.match(value):
            return "time"
    return "text"


def _kind(name: str, kinds: dict) -> str:
    return kinds.get(name, "write")


def _name_pairs(gold_calls, pred_calls, tools):
    """Ghép theo tên tool (ưu tiên cặp match đầy đủ) để đo đối số trên các call đã khớp tên."""
    pairs = match_calls(gold_calls, pred_calls, tools)
    used_g, used_p = {i for i, _ in pairs}, {j for _, j in pairs}
    for i, g in enumerate(gold_calls):
        if i in used_g:
            continue
        for j, p in enumerate(pred_calls):
            if j not in used_p and p.get("name") == g["name"]:
                used_g.add(i), used_p.add(j)
                pairs.append((i, j))
                break
    return pairs


def _ids_seen(text_blobs: list[str], value: str) -> bool:
    return any(value in b for b in text_blobs)


def call_diagnostics(sample: dict, pred_calls: list[dict], pred_results: list[dict], tools: dict, kinds: dict) -> dict:
    gold = sample["label"]["tool_calls"]
    d = {}
    # tên tool, tách đọc/ghi
    for k in ("read", "write", "meta", "all"):
        gn = Counter(c["name"] for c in gold if k == "all" or _kind(c["name"], kinds) == k)
        pn = Counter(c.get("name") for c in pred_calls if k == "all" or _kind(c.get("name"), kinds) == k)
        d[f"name_{k}"] = (sum((gn & pn).values()), sum(pn.values()), sum(gn.values()))
    gr = Counter(c["name"] for c in gold if _kind(c["name"], kinds) == "read")
    pr = Counter(c.get("name") for c in pred_calls if _kind(c.get("name"), kinds) == "read")
    gw = Counter(c["name"] for c in gold if _kind(c["name"], kinds) == "write")
    pw = Counter(c.get("name") for c in pred_calls if _kind(c.get("name"), kinds) == "write")
    d["read_extra"], d["read_missing"] = bool(pr - gr), bool(gr - pr)
    d["write_extra"], d["write_missing"] = bool(pw - gw), bool(gw - pw)
    # đối số trên các call đã khớp tên
    arg, fz = [], []
    for i, j in _name_pairs(gold, pred_calls, tools):
        g, p = gold[i], pred_calls[j]
        if g["name"] == ASK:
            continue
        props = ((tools.get(g["name"]) or {}).get("parameters") or {}).get("properties") or {}
        fuzzy = fuzzy_params(tools, g["name"])
        pa = _args(p)
        for k, v in _args(g).items():
            if k in fuzzy:
                fz.append(token_f1(v, pa[k]) if k in pa else 0.0)
            else:
                arg.append((arg_type(k, v, props.get(k) or {}), k in pa and value_equal(v, pa[k])))
    d["arg"], d["fuzzy"] = arg, fz
    # ID bịa: giá trị tham số id của pred không có trong history hay kết quả các call trước nó
    blobs = [json.dumps(sample.get("history") or [], ensure_ascii=False)]
    n_id = n_fake = 0
    for c, res in zip(pred_calls, pred_results):
        props = ((tools.get(c.get("name")) or {}).get("parameters") or {}).get("properties") or {}
        for k, v in _args(c).items():
            if isinstance(v, str) and arg_type(k, v, props.get(k) or {}) == "id":
                n_id += 1
                n_fake += not _ids_seen(blobs, v)
        blobs.append(json.dumps(res, ensure_ascii=False))
    d["n_id"], d["n_id_fake"] = n_id, n_fake
    # hợp lệ
    d["n_calls"] = len(pred_calls)
    d["n_rejected"] = sum(not r.get("ok") for r in pred_results)
    d["n_not_installed"] = sum("không thuộc app đã cài" in (r.get("error") or "") for r in pred_results)
    d["n_done_false"] = sum(r.get("ok") is True and r.get("done") is False for r in pred_results)
    # ask
    g_ask = [c for c in gold if c["name"] == ASK]
    p_ask = [(j, c) for j, c in enumerate(pred_calls) if c.get("name") == ASK]
    if g_ask:
        ga = _args(g_ask[0])
        d["ask"] = {"tool_name": any(_args(c).get("tool_name") == ga.get("tool_name") for _, c in p_ask),
                    "params": any(_args(c) == ga for _, c in p_ask),
                    "last": bool(p_ask) and p_ask[-1][0] == len(pred_calls) - 1}
    return d


# ---------------------------------------------------------------- tổng hợp

def mean(xs) -> float:
    xs = list(xs)
    return statistics.mean(xs) if xs else 0.0


def bootstrap_ci(xs: list[float], n: int = 1000, seed: int = 1234) -> list[float]:
    if not xs:
        return [0.0, 0.0]
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(n))
    return [means[int(0.025 * n)], means[int(0.975 * n) - 1]]


def _prf_dict(m, np_, ng):
    p, r, f = prf(m, np_, ng)
    return {"p": p, "r": r, "f1": f}


def score_file(pred_path, gold_samples: list[dict], gold_hashes: dict, catalog: dict,
               root=None, split: str = "train") -> dict:
    """Chấm file submission trên gold_samples. Hash của pred lấy bằng replay tool_calls qua ToolEnv (như BTC)."""
    tools = catalog_tools(catalog)
    root = root or load_config(REPO_ROOT / "configs" / "baseline.yaml")["data_root"]
    kinds = zaic_tools(root, split).TOOLS
    preds = {r["id"]: r for r in read_jsonl(pred_path)}
    per = []
    for s in progress(gold_samples, total=len(gold_samples), desc="chấm điểm"):
        row = preds.get(s["id"], {"tool_calls": [], "state_hash": ""})
        calls = row.get("tool_calls") or []
        env = open_env(root, split, s["id"])
        results = [env.call(c.get("name", ""), c.get("arguments") or {}) for c in calls]
        h = env.get_state_hash()
        sc = score_sample(calls, h, s["label"]["tool_calls"], gold_hashes[s["id"]], tools)
        sc.update(id=s["id"], missing=s["id"] not in preds, hash_submitted_ok=row.get("state_hash") == h,
                  gold_class=sample_class(s["label"]["tool_calls"]), pred_class=sample_class(calls),
                  diag=call_diagnostics(s, calls, results, tools, kinds))
        per.append(sc)
    return {"summary": summarize(per), "per_sample": per}


def summarize(per: list[dict]) -> dict:
    scores = [x["score"] for x in per]
    act = [x for x in per if x["gold_class"] != "oos"]
    passed = [x for x in act if x["hash_ok"]]
    conf = {g: {p: sum(x["gold_class"] == g and x["pred_class"] == p for x in per) for p in CLASSES} for g in CLASSES}
    cls_pr = {}
    for c in ("ask", "oos"):
        tp = conf[c][c]
        np_, ng = sum(conf[g][c] for g in CLASSES), sum(conf[c].values())
        cls_pr[c] = {"p": tp / np_ if np_ else 0.0, "r": tp / ng if ng else 0.0}
    diags = [x["diag"] for x in per]
    name = {k: _prf_dict(*[sum(d[f"name_{k}"][i] for d in diags) for i in range(3)]) for k in ("all", "read", "write")}
    by_type = {}
    for d in diags:
        for t, ok in d["arg"]:
            by_type.setdefault(t, []).append(ok)
    fz = [f for d in diags for f in d["fuzzy"]]
    n_calls = sum(d["n_calls"] for d in diags)
    asks = [d["ask"] for d in diags if "ask" in d]
    return {
        "n": len(per),
        "missing_lines": sum(x["missing"] for x in per),
        "hash_submitted_mismatch": sum(not x["hash_submitted_ok"] for x in per),
        "score": {
            "mean": mean(scores), "ci95": bootstrap_ci(scores),
            "by_class": {c: mean(x["score"] for x in per if x["gold_class"] == c) for c in CLASSES},
            "n_by_class": {c: sum(x["gold_class"] == c for x in per) for c in CLASSES},
            "hash_pass": mean(x["hash_ok"] for x in act),
            "f1_given_hash": mean(x["f1"] for x in passed),
            "f1_ignore_hash": mean(x["f1"] for x in per),
            "confusion": conf, "class_pr": cls_pr,
        },
        "calls": {
            "tool_f1": name["all"]["f1"], "tool_name": name,
            "read_extra": mean(d["read_extra"] for d in diags), "read_missing": mean(d["read_missing"] for d in diags),
            "write_extra": mean(d["write_extra"] for d in diags), "write_missing": mean(d["write_missing"] for d in diags),
            "arg_exact": {t: mean(v) for t, v in sorted(by_type.items())},
            "arg_n": {t: len(v) for t, v in sorted(by_type.items())},
            "fuzzy_f1": mean(fz), "fuzzy_pass": mean(f > FUZZY_THRESHOLD for f in fz),
            "rejected": sum(d["n_rejected"] for d in diags) / n_calls if n_calls else 0.0,
            "not_installed": sum(d["n_not_installed"] for d in diags) / n_calls if n_calls else 0.0,
            "done_false": sum(d["n_done_false"] for d in diags) / n_calls if n_calls else 0.0,
            "id_hallucinated": (sum(d["n_id_fake"] for d in diags) / max(1, sum(d["n_id"] for d in diags))),
            "ask": {k: mean(a[k] for a in asks) for k in ("tool_name", "params", "last")} if asks else {},
        },
    }


def make_report(root, pred, samples: list[dict], report_path, run=None, split_name="train", mode="e2e",
                trace_dir=None, per_sample_path=None, split="train") -> tuple[dict, list[dict]]:
    """Chấm `pred` trên `samples`, gộp metric từ trace, ghi report.json (và per-sample jsonl nếu có)."""
    catalog = load_catalog(root, split)
    res = score_file(pred, samples, gold_hashes(root, samples, GOLD_HASH_CACHE), catalog, root, split)
    report = {"run": run or Path(pred).parent.name, "split": split_name, "mode": mode, **res["summary"]}
    from src import report as rep  # metric từ trace: ASR, latency, hợp lệ của vòng lặp
    trace_dir = Path(trace_dir) if trace_dir else Path(pred).parent / "traces" / split
    report.update(rep.from_traces(trace_dir, samples, res["per_sample"]))
    Path(report_path).parent.mkdir(parents=True, exist_ok=True)
    json.dump(report, open(report_path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if per_sample_path:
        with open(per_sample_path, "w", encoding="utf-8") as f:
            for x in res["per_sample"]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
    return report, res["per_sample"]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "baseline.yaml"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--pred", required=True)
    ap.add_argument("--subset")
    ap.add_argument("--report", required=True)
    ap.add_argument("--run")
    ap.add_argument("--mode", default="e2e")
    ap.add_argument("--traces", help="thư mục trace (mặc định <pred dir>/traces/<split>)")
    ap.add_argument("--per-sample", help="ghi điểm từng mẫu ra jsonl")
    ap.add_argument("--limit", type=int, help="chỉ chấm N mẫu đầu của subset (khớp src.main --limit)")
    a = ap.parse_args(argv)
    assert a.split == "train", "chỉ chấm được trên train/dev (public không có nhãn)"
    cfg = load_config(a.config)
    root = cfg["data_root"]
    samples = load_samples(root, a.split, a.subset, limit=a.limit)
    pred_ids = {r["id"] for r in read_jsonl(a.pred)}
    if not a.subset:
        samples = [s for s in samples if s["id"] in pred_ids]
    report, _ = make_report(root, a.pred, samples, a.report, run=a.run, split_name=Path(a.subset).stem if a.subset else a.split,
                            mode=a.mode, trace_dir=a.traces, per_sample_path=a.per_sample, split=a.split)
    s = report["score"]
    print(f"n={report['n']} score={s['mean']:.4f} ci95=[{s['ci95'][0]:.3f},{s['ci95'][1]:.3f}] "
          f"exec={s['by_class']['exec']:.3f} ask={s['by_class']['ask']:.3f} oos={s['by_class']['oos']:.3f} "
          f"hash_pass={s['hash_pass']:.3f} f1_ignore_hash={s['f1_ignore_hash']:.3f}")


if __name__ == "__main__":
    main()
