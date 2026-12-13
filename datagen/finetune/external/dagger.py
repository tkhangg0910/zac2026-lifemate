"""DAgger (DISTILL_PLAN mục 11): thầy DeepSeek gán nhãn từ chỗ bản 4B đi lệch, trên chính trajectory của 4B.

Bước 1, bản 4B giải trên ToolEnv (GPU, vLLM phục vụ model 4B), dùng lại distill_solve.py với config của 4B:
    python -X utf8 /path/finetune/external/distill_solve.py --config /path/finetune/configs/sft_qwen35_datetable.yaml \
        --inp req.jsonl --out dag/learner/out.jsonl --workers 8 --budget 1e9      # budget: giá API không áp cho vLLM

Bước 2, chạy lại từng mẫu qua vòng lặp agent, mỗi bước hỏi thầy (chỉ cần API, chạy trên homeserver), 2 lần:
    python -X utf8 /path/finetune/external/dagger.py run --learner dag/learner \
        --learner-config /path/finetune/configs/sft_qwen35_datetable.yaml --teacher-config configs/deepseek.yaml \
        --inp req.jsonl --out dag/r1/out.jsonl --workers 4
    ... run ... --out dag/r2/out.jsonl --temperature 0.6 --seed 4321

    Ở bước t, thầy nhận đúng lịch sử do 4B tạo. Bước 4B chỉ đọc thì giữ (đọc không đổi state).
    Bước 4B có ghi, hỏi hoặc kết thúc: giống quyết định của thầy (cùng tập call ghi/hỏi sau normaliser) thì giữ,
    khác thì đó là điểm lệch: từ đây thầy giải tiếp tới hết trên ToolEnv. Prompt dựng theo config của 4B.

Bước 3, ghép 2 lần thành mẫu SFT (hội thoại + train_from = điểm lệch, chỉ học phần thầy làm):
    python -X utf8 /path/finetune/external/dagger.py build --learner dag/learner --runs dag/r1 dag/r2 \
        --learner-config /path/finetune/configs/sft_qwen35_datetable.yaml --inp req.jsonl --out dag/dagger_sft.jsonl
    Giữ mẫu khi: 2 lần lệch cùng bước, cùng state hash và khác hash của 4B; không call nào của thầy bị từ chối; dừng ở
    finish hoặc ask. Đưa vào train qua build_sft.py --extra (hàng đã có messages thì giữ nguyên).

Chạy từ thư mục baseline, ZAIC_DATA_ROOT trỏ tới data train. Chỉ môi trường train_sft, không dùng dev, public_test.
"""
from __future__ import annotations

import argparse
import json
import re
import os
import sys
from pathlib import Path

sys.path.insert(0, os.getcwd())
import src.main  # noqa: E402
from src.config import build, load_config  # noqa: E402
from src.data import catalog_tools, load_catalog, read_jsonl, sample_class  # noqa: E402
from src.env import zaic_tools  # noqa: E402
from src.llm import Step, ToolCall  # noqa: E402
from src.agent import Agent  # noqa: E402
from src.main import run  # noqa: E402
from src.prompt import ASK  # noqa: E402

DONE_TEXT = "Dạ, em đã làm xong."   # như finetune/sft_format.py
OOS_TEXT = "Dạ, việc này em không thực hiện ạ."


class DaggerLLM:
    """LLM giả cho Agent: phát lại bước của 4B tới điểm lệch, sau đó là thầy. meta[id] = điểm lệch."""

    def __init__(self, teacher, learner: dict, kinds: dict, normaliser, specs: dict, meta: dict):
        self.teacher, self.learner, self.kinds = teacher, learner, kinds
        self.normaliser, self.specs, self.meta = normaliser, specs, meta

    def reset_for(self, sample: dict) -> None:
        self.sample, self.queue, self.i, self.diverged = sample, list(self.learner.get(sample["id"], [])), 0, False
        self.reads = set()
        if hasattr(self.teacher, "reset_for"):
            self.teacher.reset_for(sample)

    def _decision(self, calls) -> list[str]:
        """Call ghi + hỏi sau normaliser, dạng chuỗi đã sắp: so quyết định, bỏ qua call đọc."""
        out = []
        for c in calls:
            if c.name == ASK or self.kinds.get(c.name, "write") == "write":
                c = self.normaliser.canonicalise(c, self.sample, self.specs.get(c.name) or {}, {})
                out.append(c.name + json.dumps(c.arguments, ensure_ascii=False, sort_keys=True))
        return sorted(out)

    def step(self, messages: list[dict], tools: list[dict], timeout: float | None = None) -> Step:
        if self.diverged:
            return self.teacher.step(messages, tools, timeout)
        t = None
        force = getattr(self.teacher, "diverge_at", lambda s: None)(self.sample)  # lời giải sửa tay: điểm lệch cho sẵn
        if force is not None:
            if self.i < force:
                rec = self.queue[self.i]
                self.i += 1
                lc = [ToolCall(c["name"], dict(c.get("arguments") or {}), json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                               f"l{self.i}_{j}") for j, c in enumerate(rec.get("calls") or [])]
                return Step(lc, rec.get("text") or "", finish=not lc, usage={})
        elif self.i < len(self.queue) and not self.queue[self.i].get("parse_errors"):
            rec = self.queue[self.i]
            lc = [ToolCall(c["name"], dict(c.get("arguments") or {}), json.dumps(c.get("arguments") or {}, ensure_ascii=False),
                           f"l{self.i}_{j}") for j, c in enumerate(rec.get("calls") or [])]
            ld = self._decision(lc)
            keys = {c.name + json.dumps(c.arguments, sort_keys=True) for c in lc}
            # bước chỉ đọc thì giữ, không cần hỏi thầy; trừ khi chỉ đọc lại cái đã đọc (4B kẹt, agent sắp dừng repeat_read)
            read_ok = lc and not ld and not keys <= self.reads
            if not read_ok:
                t = self.teacher.step(messages, tools, timeout)
            if read_ok or (not lc and t.finish) or (lc and ld and not t.finish and ld == self._decision(t.calls)):
                self.i += 1
                self.reads |= keys
                return Step(lc, rec.get("text") or "", finish=not lc, usage={})
        t = t or self.teacher.step(messages, tools, timeout)
        # lệch (hoặc 4B hết bước / lỗi parse): từ đây thầy làm; lượt assistant tiếp theo là messages[train_from]
        self.diverged = True
        self.meta[self.sample["id"]] = {"diverge": self.i, "train_from": len(messages)}
        return t


class ScriptTeacher:
    """Thầy theo lời giải viết tay (QC sửa khi DeepSeek sai có hệ thống): {id: {"diverge": k, "calls": [{name, arguments}]}}.
    Mỗi bước phát 1 call, hết thì kết thúc; kết quả lấy từ ToolEnv thật như mọi lần chạy."""

    def __init__(self, script: dict):
        self.script, self.queue = script, []

    def reset_for(self, sample: dict) -> None:
        self.queue = list((self.script.get(sample["id"]) or {}).get("calls") or [])

    def diverge_at(self, sample: dict):
        return (self.script.get(sample["id"]) or {}).get("diverge")

    def step(self, messages, tools, timeout=None) -> Step:
        if not self.queue:
            return Step([], "", finish=True, usage={})
        c = self.queue.pop(0)
        args = c.get("arguments") or {}
        return Step([ToolCall(c["name"], dict(args), json.dumps(args, ensure_ascii=False), f"s{len(messages)}")], "",
                    finish=False, usage={})


def load_learner(d: str) -> dict:
    return {p.stem: json.load(open(p, encoding="utf-8")) for p in Path(d, "traces", "train").glob("*.json")}


def cmd_run(a):
    lcfg, tcfg = load_config(a.learner_config), load_config(a.teacher_config)
    for k in ("temperature", "seed"):
        if getattr(a, k) is not None:
            tcfg["llm"][k] = getattr(a, k)
    root = lcfg["data_root"]
    learner = {i: t["steps"] for i, t in load_learner(a.learner).items()}
    samples = [s for s in read_jsonl(a.inp) if s["id"] in learner and (not a.ids or s["id"] in a.ids.split(","))]
    if a.hints:  # chỉ dẫn của meta-reviewer: nối vào system prompt lúc giải lại; build dựng lại system prompt sạch
        from src.prompt import PromptBuilder
        hints, orig_build = json.load(open(a.hints, encoding="utf-8")), PromptBuilder.build

        def build_hint(self, sample, *args, **kw):
            msgs, tools = orig_build(self, sample, *args, **kw)
            if sample.get("id") in hints:
                msgs[0] = {**msgs[0], "content": msgs[0]["content"] + "\n\nLưu ý khi giải: " + hints[sample["id"]]}
            return msgs, tools
        PromptBuilder.build = build_hint
    orig_open = src.main.open_env  # biến thể (id `<id nền>_b`, `_v3`, `_u`: distill_gen.py) dùng ToolEnv của mẫu nền
    src.main.open_env = lambda r, split, sid: orig_open(r, split, re.match(r"train_\d+", sid).group(0))
    agent = Agent.from_config(lcfg, "train", mode="text_oracle", llm=object())  # LLM của 4B không cần: thay ngay dưới
    agent.time_budget_s, agent.max_steps = 600.0, 12  # thầy qua API chậm; thêm bước cho đoạn thầy giải tiếp
    meta = {}
    teacher = ScriptTeacher(json.load(open(a.script, encoding="utf-8"))) if a.script else build("llm", tcfg)
    agent.llm = DaggerLLM(teacher, learner, zaic_tools(root, "train").TOOLS, agent.normaliser,
                          catalog_tools(load_catalog(root, "train")), meta)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    if a.budget:
        from distill_solve import track_usage
        total = track_usage(agent.llm.teacher, os.path.join(os.path.dirname(a.out) or ".", "usage.jsonl"), a.budget)
    run(lcfg, "train", samples, a.out, agent, workers=a.workers)
    json.dump(meta, open(Path(a.out).parent / "dagger_meta.json", "w", encoding="utf-8"), indent=0)
    print(f"{len(meta)}/{len(samples)} mẫu lệch" + (f", chi phí ước ${total[0]:.4f}" if a.budget else ""), flush=True)


def to_sft(messages: list[dict], train_from: int, calls: list[dict]) -> list[dict]:
    """Phần thầy tách thành lượt 1 call + kết quả như build_conversation; đánh lại id call_1, call_2..."""
    ids, out = {}, []
    nid = lambda old: ids.setdefault(old, f"call_{len(ids) + 1}")  # noqa: E731
    results = {m["tool_call_id"]: m for m in messages if m["role"] == "tool"}
    for k, m in enumerate(messages):
        if k < train_from:
            if m["role"] == "assistant" and m.get("tool_calls"):
                m = {**m, "tool_calls": [{**c, "id": nid(c["id"])} for c in m["tool_calls"]]}
            elif m["role"] == "tool":
                m = {**m, "tool_call_id": nid(m["tool_call_id"])}
            out.append(m)
        elif m["role"] == "assistant":
            if not m.get("tool_calls"):
                out.append({"role": "assistant", "content": DONE_TEXT if calls else OOS_TEXT})
                return out
            for c in m["tool_calls"]:
                out.append({"role": "assistant", "content": "", "tool_calls": [{**c, "id": nid(c["id"])}]})
                if c["function"]["name"] == ASK:  # agent dừng sau ask: không có kết quả, không có câu chốt
                    return out
                out.append({**results[c["id"]], "tool_call_id": nid(c["id"])})
    return out


def cmd_build(a):
    cfg = load_config(a.learner_config)
    root = cfg["data_root"]
    catalog, prompt = load_catalog(root, "train"), build("prompt", cfg)
    samples = {s["id"]: s for s in read_jsonl(a.inp)}
    learner = load_learner(a.learner)
    runs = [(json.load(open(Path(d, "dagger_meta.json"), encoding="utf-8")), load_learner(d)) for d in a.runs]
    rows, why = [], {}
    for sid, (m1, t1) in ((i, (runs[0][0].get(i), runs[0][1].get(i))) for i in samples):
        others = [(m.get(sid), t.get(sid)) for m, t in runs[1:]]
        lt = learner.get(sid)
        if not (m1 and t1 and lt):
            r = "không lệch"
        elif any(not (m and t) or m["diverge"] != m1["diverge"] or t["state_hash"] != t1["state_hash"] for m, t in others):
            r = "2 lần khác nhau"
        elif t1["state_hash"] == lt["state_hash"]:
            r = "cùng hash với 4B"
        elif t1.get("error") or t1["stop"] not in ("finish", "ask"):
            r = f"dừng {t1['stop']}"
        elif any(not v["ok"] for st in t1["steps"][m1["diverge"]:] for v in st["validate"]):
            r = "thầy bị từ chối"
        else:
            r = "giữ"
            fresh, tools = prompt.build(samples[sid], catalog, [samples[sid]["audio_text"]])
            msgs = to_sft(t1["messages_final"], m1["train_from"], t1["tool_calls"])
            msgs[0] = fresh[0]  # bỏ chỉ dẫn --hints khỏi system prompt (không đưa vào data train)
            rows.append({"id": f"{sid}:dagger", "class": sample_class(t1["tool_calls"]), "messages": msgs,
                         "tools": tools, "train_from": m1["train_from"], "diverge": m1["diverge"]})
        why[r] = why.get(r, 0) + 1
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{len(rows)} mẫu -> {a.out} | {why}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--learner", required=True, help="thư mục out của distill_solve.py chạy bằng model 4B")
    r.add_argument("--learner-config", required=True)
    r.add_argument("--teacher-config", required=True)
    r.add_argument("--inp", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--workers", type=int, default=4)
    r.add_argument("--temperature", type=float)
    r.add_argument("--seed", type=int)
    r.add_argument("--budget", type=float, default=5.0, help="USD cho thầy; 0 = không theo dõi (thầy giả lúc test)")
    r.add_argument("--ids", help="chỉ chạy các id này, cách nhau dấu phẩy (giải lại sau QC)")
    r.add_argument("--hints", help="json {id: chỉ dẫn}; chỉ nối vào system prompt lúc giải, không vào data")
    r.add_argument("--script", help="json {id: {diverge, calls}}: lời giải viết tay thay thầy (dùng với --budget 0)")
    b = sub.add_parser("build")
    b.add_argument("--learner", required=True)
    b.add_argument("--runs", nargs="+", required=True)
    b.add_argument("--learner-config", required=True)
    b.add_argument("--inp", required=True)
    b.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(Path(__file__).parent))
    {"run": cmd_run, "build": cmd_build}[a.cmd](a)


if __name__ == "__main__":
    main()
