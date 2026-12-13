"""c5 bước cuối: gộp, replay kiểm, cân hỏi lại, tách holdout V-new2, bản ASR, đóng tar, thống kê.

    python -X utf8 finetune/data/distill/c5/c5_final.py
    (chạy với ZAIC_DATA_ROOT=c5/root ZAIC_SPLIT=public_test; phần d replay ở process con trên TRAIN root)

Vào: distill_a/b/c.jsonl (lượt 1/2/3, đã qua giám khảo), distill_n.jsonl (c), distill_d.jsonl (d).
Holdout: sha1(env gốc public_c5_NNNN) % 9 == 0, mọi lượt và bản nhiễu của env đó cùng phía; d luôn ở train.
Ra out/: c5_train.jsonl + c5_train_asr.jsonl, c5_all.jsonl + c5_all_asr.jsonl (cặp cho colab/distill_e1p.py),
vnew2_gold.tar, vnew2_asr.tar (cấu trúc y như vnew_*.tar), c5_stats.json.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import random
import re
import shutil
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "external"))
sys.path.insert(0, str(HERE / "root" / "public_test"))
from asr_style import asr  # noqa: E402
from distill_filter import dedupe  # noqa: E402
from synth import ASK, UNSEEN, WAIT  # noqa: E402
from zaic_tools import ToolEnv  # noqa: E402
from c5_env import NEW, DATA, REPO  # noqa: E402
from c5_gen import TRAIN  # noqa: E402

CATP = HERE / "root" / "public_test" / "public_test_tools_catalog.json"
KIND = {t["name"]: t["kind"] for a in json.load(open(CATP, encoding="utf-8"))["apps"] for t in a["tools"]}
OUT = HERE / "out"
ASK_TARGET = .143  # TRAIN không val: 14.3% mẫu kết thúc bằng sys.ask_missing_info
# bản ASR của d: ~30% từ báo hiệu tự sửa bị méo
MARK_NOISE = [("à nhầm", "à nhanh"), ("à không", "a hông"), ("ý lộn", "ý lốn"), ("à thôi", "a thôi")]


def replay(s):
    env = ToolEnv("public_test", s["distill"]["base_id"], root=HERE / "root")
    res = []
    for c in s["label"]["tool_calls"]:
        r = env.call(c["name"], c["arguments"])
        if c["name"] == ASK:
            r = WAIT
        elif r.get("ok") is not True or (KIND.get(c["name"]) == "write" and r.get("done") is False):
            return None, None, f"call lỗi: {c['name']}"
        res.append(r)
    return res, env.get_state_hash(), None


def check(s):
    calls = s["label"]["tool_calls"]
    names = [c["name"] for c in calls] + [c["name"] for t in s["history"] for c in t.get("tool_calls") or []]
    if any(n.split(".")[0] in UNSEEN for n in names):
        return "tool app unseen"
    asks = [i for i, c in enumerate(calls) if c["name"] == ASK]
    if asks and (asks != [len(calls) - 1] or len(calls[-1]["arguments"].get("params") or []) != 1):
        return "ask sai quy ước"
    if not calls:
        return "không call"
    inst = {t for a in s["context"]["installed_apps"].values() for t in a["tools"]} | {ASK}
    if any(n not in inst for n in names):
        return "tool không cài"
    if not any(n.split(".")[0] in NEW for n in names + [c["arguments"].get("tool_name") or "" for c in calls if c["name"] == ASK]):
        return "không dùng app mới"
    return None


def root_env(s):
    return re.match(r"public_c5_\d+", s["distill"]["base_id"]).group(0)


def is_hold(s):
    return int(hashlib.sha1(root_env(s).encode()).hexdigest(), 16) % 9 == 0


def kl(s):
    tc = s["label"]["tool_calls"]
    return "ask" if tc and tc[-1]["name"] == ASK else "exec"


def add_audio(s):
    """Lượt user tổng hợp trong history cần khoá audio (lifemate.history đọc lời user qua audio)."""
    for k, t in enumerate(s["history"]):
        if t["role"] == "user" and "audio" not in t:
            t["audio"] = f"audio/{s['id']}_h{k}.wav"
    return s


def asr_copy(s, text=None, mark_noise=False):
    r = json.loads(json.dumps(s, ensure_ascii=False))
    rng = random.Random(s["id"])
    r["id"] = s["id"] + ":asr"
    t = text if text is not None else s["audio_text"]
    if mark_noise:
        for a, b in MARK_NOISE:
            if a in t.lower():
                t = re.sub(re.escape(a), b, t, count=1, flags=re.I)
                break
    r["audio_text"] = asr(t, rng)
    for h in r["history"]:
        if h["role"] == "user" and h.get("audio_text") and not h["audio"].startswith("audio/train_"):
            h["audio_text"] = asr(h["audio_text"], rng)
    return r


def pack(rows, path, envs):
    """rows: mẫu (id = id chấm), envs: {id: state.json nguồn}. Cấu trúc như vnew_gold.tar."""
    tmp = OUT / ("_" + path.stem)
    shutil.rmtree(tmp, ignore_errors=True)
    (tmp / "train" / "train_environment").mkdir(parents=True)
    (tmp / "VERSION").write_text("c5holdout")
    shutil.copy(CATP, tmp / "train" / "train_tools_catalog.json")
    shutil.copytree(HERE / "root" / "public_test" / "zaic_tools", tmp / "train" / "zaic_tools",
                    ignore=shutil.ignore_patterns("__pycache__"))
    with open(tmp / "train" / "train.jsonl", "w", encoding="utf-8") as f:
        for s in rows:
            d = tmp / "train" / "train_environment" / s["id"]
            d.mkdir()
            st = json.load(open(envs[s["id"]], encoding="utf-8"))
            st["_meta"] = {**st.get("_meta", {}), "question_id": s["id"]}
            json.dump(st, open(d / "state.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    with tarfile.open(path, "w") as t:
        for p in sorted(tmp.rglob("*")):
            t.add(p, arcname=str(p.relative_to(tmp)).replace("\\", "/"), recursive=False)
    return tmp


def main():
    OUT.mkdir(exist_ok=True)
    why = Counter()
    rows = []
    for p in sorted(HERE.glob("distill_[abc]_*.jsonl")):  # lượt 1/2/3, lọc theo từng phần (part_req.py)
        rows += [json.loads(x) for x in open(p, encoding="utf-8")]
    kept = []
    for s in rows:
        res, h, err = replay(s)
        _, h2, _ = replay(s)
        err = err or (h != h2 and "replay khác hash") or check(s)
        if err:
            why[err.split(":")[0]] += 1
            continue
        s["label"]["tool_results"] = res
        s["distill"]["state_hash"] = h
        kept.append(s)
    kept, n_train, n_self = dedupe(kept, TRAIN)
    why["trùng train"], why["trùng trong tập"] = n_train, n_self
    # cân hỏi lại về tỉ lệ TRAIN: bỏ bớt mẫu ask (lượt đầu trước, giữ lượt trả lời ở sau không bị mồ côi vì lượt sau tự đủ)
    rng = random.Random("c5-ask")
    asks = [s for s in kept if kl(s) == "ask"]
    n_drop = max(0, round((len(asks) - ASK_TARGET * len(kept)) / (1 - ASK_TARGET)))
    drop = {id(s) for s in rng.sample(asks, n_drop)}
    why["bỏ bớt ask (cân 14%)"] = n_drop
    # thiếu ask: bỏ bớt mẫu exec không history (tầng thừa nhất so với phân bố history public 34/21/19/26)
    n_ex = max(0, round(len(kept) - len(asks) / ASK_TARGET))
    has_noisy = {json.loads(x)["distill"]["base_id"] for p in HERE.glob("distill_n*.jsonl") for x in open(p, encoding="utf-8")}
    pool = [s for s in kept if kl(s) == "exec" and not s["history"] and s["distill"]["base_id"] not in has_noisy]
    drop |= {id(s) for s in rng.sample(pool, min(n_ex, len(pool)))}
    why["bỏ bớt exec không history (cân 14%)"] = min(n_ex, len(pool))
    kept = [s for s in kept if id(s) not in drop]
    n = Counter()
    by_base = {}
    for s in kept:
        g = s["distill"]["group"]
        n[g] += 1
        s["id"] = f"c5_{g}_{n[g]}"
        add_audio(s)
        by_base[s["distill"]["base_id"]] = s
    # (c) bản nhiễu: gắn vào mẫu sạch còn giữ, replay kiểm hash bằng hash bản sạch
    noisy = {}
    for s in (json.loads(x) for p in sorted(HERE.glob("distill_n*.jsonl")) for x in open(p, encoding="utf-8")):
        src = by_base.get(s["distill"]["base_id"])
        if src is None:
            why["c: bản sạch bị loại"] += 1
            continue
        res, h, err = replay(s)
        if err or h != src["distill"]["state_hash"] or check(s):
            why["c: replay sai"] += 1
            continue
        s["label"]["tool_results"] = res
        s["id"] = src["id"] + "_n"
        s["history"] = src["history"]
        s["distill"]["state_hash"] = h
        noisy[src["id"]] = s
    # (d) TRAIN tự sửa lời: replay lại trên TRAIN root ở process con (zaic_tools mỗi split một process)
    d_rows = []
    p = HERE / "distill_d.jsonl"
    if p.exists():
        r = subprocess.run([sys.executable, "-X", "utf8", str(HERE / "c5_final_d.py")], capture_output=True, text=True,
                           encoding="utf-8", env={**os.environ, "ZAIC_DATA_ROOT": str(DATA), "ZAIC_SPLIT": "train"})
        assert r.returncode == 0, r.stderr[-2000:]
        d_rows = [json.loads(x) for x in open(OUT / "d_ok.jsonl", encoding="utf-8")]
        why["d: replay sai"] = int(r.stdout.split()[-1])
    for s in d_rows:
        s["id"] = "c5sc_" + s["distill"]["src_id"]

    hold = [s for s in kept if is_hold(s)]
    train = [s for s in kept if not is_hold(s)]
    assert not {root_env(s) for s in hold} & {root_env(s) for s in train}

    def typ(s):
        d = s["distill"]
        return f"{d['part']}/{d['sub']}"

    def pair(items, with_d):
        gold, asrs = [], []
        for s in items:
            gold.append(s)
            asrs.append(asr_copy(s))
            if s["id"] in noisy:
                gold.append(noisy[s["id"]])  # câu nhiễu đã ở dạng ASR: chỉ 1 bản
        if with_d:
            for k, s in enumerate(d_rows):
                gold.append(s)
                asrs.append(asr_copy(s, mark_noise=k % 10 < 3))
        return gold, asrs

    for name, items in (("train", train), ("all", kept)):
        g, a_ = pair(items, True)
        for suf, rr in (("", g), ("_asr", a_)):
            with open(OUT / f"c5_{name}{suf}.jsonl", "w", encoding="utf-8") as f:
                f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rr)

    envp = lambda s: HERE / "root" / "public_test" / "public_test_environment" / s["distill"]["base_id"] / "state.json"  # noqa: E731
    vg, va, envs = [], [], {}
    for s in hold:
        envs[s["id"]] = envp(s)
        base = {**s, "audio": f"audio/{s['id']}.wav", "c5_type": typ(s)}
        vg.append(base)
        if s["id"] in noisy:
            nz = noisy[s["id"]]
            va.append({**base, "audio_text": asr(nz["audio_text"]), "label": nz["label"], "c5_type": typ(s) + "+c"})
        else:
            va.append({**base, "audio_text": asr_copy(s)["audio_text"], "history": asr_copy(s)["history"]})
    pack(vg, OUT / "vnew2_gold.tar", envs)
    pack(va, OUT / "vnew2_asr.tar", envs)

    allr = kept + list(noisy.values()) + d_rows
    stats = {
        "new_app_samples": len(kept), "train": len(train), "holdout": len(hold),
        "noisy_c": len(noisy), "noisy_c_in_holdout": sum(s["id"] in noisy for s in hold), "selfcorr_d": len(d_rows),
        "loai": dict(why),
        "part": dict(Counter(typ(s) for s in kept)),
        "part_total": {"a": sum(s["distill"]["part"] == "a" for s in kept), "b": sum(s["distill"]["part"] == "b" for s in kept),
                       "c": len(noisy), "d": len(d_rows)},
        "ask_rate_new_app": round(100 * sum(kl(s) == "ask" for s in kept) / max(1, len(kept)), 1),
        "ask_rate_all": round(100 * sum(kl(s) == "ask" for s in allr) / max(1, len(allr)), 1),
        "ask_rate_train_noval": 14.3,
        "ask_rate_holdout": round(100 * sum(kl(s) == "ask" for s in hold) / max(1, len(hold)), 1),
        "history_len": dict(sorted(Counter(min(len(s["history"]), 8) for s in kept).items())),
        "apps_per_sample": round(sum(len(s["context"]["installed_apps"]) for s in kept) / max(1, len(kept)), 2),
        "by_focus_app": dict(Counter(s["distill"]["group"] for s in kept)),
        "holdout_by_type": dict(Counter(x["c5_type"] for x in va)),
        "read_before_write_pct": rbw(kept),
        "mixed_with_seen_app": sum(any(c["name"].split(".")[0] not in set(NEW) | {"sys"} for c in s["label"]["tool_calls"]) for s in kept),
        "tool_counts": dict(sorted(Counter(c["name"] for s in kept for c in s["label"]["tool_calls"]).items())),
    }
    json.dump(stats, open(HERE / "c5_stats.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in stats.items() if k != "tool_counts"}, ensure_ascii=False, indent=1))


def rbw(rows):
    n = rb = 0
    for s in rows:
        tc = s["label"]["tool_calls"]
        for i, c in enumerate(tc):
            if KIND.get(c["name"]) == "write":
                app = c["name"].split(".")[0]
                n += 1
                rb += any(KIND.get(x["name"]) == "read" and x["name"].split(".")[0] == app for x in tc[:i])
    return round(100 * rb / max(1, n), 1)


if __name__ == "__main__":
    main()
