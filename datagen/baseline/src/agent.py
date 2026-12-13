"""Agent: chạy một mẫu trên ToolEnv, trả (tool_calls, state_hash, trace) (spec mục 4, 5.5)."""
from __future__ import annotations

import copy
import json
import re
import time
from pathlib import Path

from src.config import build
from src.data import catalog_tools
from src.normaliser import spoken_email
from src.prompt import ASK, dumps, shorten
from src.trace import Trace

EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class OracleAgent:
    """Replay label.tool_calls trực tiếp lên env (chế độ oracle, chỉ train): kiểm tra skeleton và env."""

    def __init__(self, split: str = "train", **_):
        self.split = split
        self.trace: Trace | None = None

    def clone(self):
        a = copy.copy(self)
        a.trace = None
        return a

    def run(self, sample: dict, env, catalog: dict):
        t0 = time.perf_counter()
        self.trace = trace = Trace(sample["id"])
        results = []
        for c in sample["label"]["tool_calls"]:
            results.append(env.call(c["name"], c.get("arguments") or {}))
        trace.steps.append({"t": 0, "calls": sample["label"]["tool_calls"], "validate": [], "results": results})
        trace.timing["total"] = time.perf_counter() - t0
        return env.get_tool_calls(), env.get_state_hash(), trace


class Agent:
    """Vòng lặp ASR -> prompt -> LLM -> normaliser -> validate -> ToolEnv (spec 5.5).

    Các hook `get_hyps`, `adjust_call`, `finalize` để ablation (src.ablate) ghi đè mà không sửa vòng lặp.
    """

    def __init__(self, asr, prompt, llm, normaliser, policy, router, root: str, split: str, mode: str = "e2e",
                 max_steps: int = 8, time_budget_s: float = 22.0, max_live_items: int = 20, max_cache_hits: int = 2,
                 max_same_read: int = 0, hyps: dict | None = None):
        self.asr, self.prompt, self.llm = asr, prompt, llm
        self.normaliser, self.policy, self.router = normaliser, policy, router
        self.root, self.split, self.mode = Path(root), split, mode
        self.max_steps, self.time_budget_s = max_steps, time_budget_s
        self.max_live_items, self.max_cache_hits = max_live_items, max_cache_hits
        # > 0: cùng một tool đọc chạy tới N lần (khác tham số) thì dừng, chặn vòng lặp search mã không tồn tại
        self.max_same_read = max_same_read
        self.hyps = hyps          # {id: transcript} đã chạy ASR theo lô; None thì ASR từng mẫu trong get_hyps
        self.trace: Trace | None = None

    @classmethod
    def from_config(cls, cfg: dict, split: str, mode: str = "e2e", llm=None, asr=None, hyps: dict | None = None):
        """mode: e2e (ASR thật), text_oracle (hyps = audio_text), oracle_loop (text_oracle + GoldLLM)."""
        if mode == "oracle_loop":
            from src.llm import GoldLLM
            llm, mode = llm or GoldLLM(), "text_oracle"
        if asr is None and mode != "text_oracle" and hyps is None:
            asr = build("asr", cfg)
        return cls(asr=asr, prompt=build("prompt", cfg), llm=llm or build("llm", cfg),
                   normaliser=build("normaliser", cfg), policy=build("policy", cfg), router=build("router", cfg),
                   root=cfg["data_root"], split=split, mode=mode, hyps=hyps, **(cfg.get("loop") or {}))

    def clone(self):
        """Bản sao độc lập cho một worker: trace và bộ đếm call id riêng; module chỉ đọc dùng chung."""
        a = copy.copy(self)
        a.trace = None
        a.llm = copy.copy(self.llm)
        if hasattr(a.llm, "queue"):  # GoldLLM: reset_for gán list mới, nhưng tách sẵn cho chắc
            a.llm.queue = list(self.llm.queue)
        return a

    # ------------------------------------------------------------ hook

    def get_hyps(self, sample: dict, trace: Trace) -> list[str]:
        if self.mode == "text_oracle":
            return [sample["audio_text"]]
        path = str(self.root / self.split / sample["audio"])
        if self.hyps is not None:  # transcript đã chạy ASR theo lô trước vòng lặp
            trace.timing.update(getattr(self.asr, "timings", {}).get(path, {}))
            h = self.hyps.get(sample["id"], "")
            return h if isinstance(h, list) else [h]
        hyps = self.asr.transcribe(path)
        trace.timing.update(getattr(self.asr, "last_timing", {}))
        return hyps

    def adjust_call(self, call, sample: dict):
        return call

    def finalize(self, sample: dict, env, ctx: dict) -> None:
        pass

    # ------------------------------------------------------------ vòng lặp

    def warmup(self, sample: dict) -> None:
        if self.asr is not None and hasattr(self.asr, "warmup"):
            self.asr.warmup(str(self.root / self.split / sample["audio"]))

    def run(self, sample: dict, env, catalog: dict):
        t0 = time.perf_counter()
        self.trace = trace = Trace(sample["id"])
        trace.mode = self.mode
        specs = catalog_tools(catalog)
        if hasattr(self.llm, "reset_for"):
            self.llm.reset_for(sample)
        trace.hyps = hyps = self.get_hyps(sample, trace)
        t1 = time.perf_counter()
        messages, tools = self.prompt.build(sample, catalog, hyps)
        trace.timing["prompt"] = time.perf_counter() - t1
        # "seen": mọi chỗ ID/email có thể lấy ra: call + kết quả gốc của history (prompt đã cắt bớt trường) + lời người dùng
        users = [m["content"] for m in messages if m["role"] == "user" and isinstance(m["content"], str)]
        seen = dumps([[t.get("tool_calls"), t.get("tool_results")] for t in sample.get("history") or []]) + " ".join(
            users + [spoken_email(u) for u in users])
        ctx = {"cache": {}, "cache_hits": 0, "reads": {}, "parse_retry": False, "stopped": None, "seen": seen}
        if self.router.decide(hyps, sample, tools) == "OOS":
            ctx["stopped"] = "router_oos"
        else:
            self._loop(sample, env, specs, messages, tools, t0, ctx)
        self.finalize(sample, env, ctx)
        trace.messages_final = messages
        trace.stop = ctx["stopped"]
        if ctx["stopped"] == "timeout":
            trace.error = "timeout"
        return env.get_tool_calls(), env.get_state_hash(), trace

    def _loop(self, sample, env, specs, messages, tools, t0, ctx):
        trace = self.trace
        for t in range(self.max_steps):
            left = self.time_budget_s - (time.perf_counter() - t0)
            if left <= 0:
                ctx["stopped"] = "timeout"
                return
            try:
                out = self.llm.step(messages, tools, timeout=max(1.0, left))
            except Exception as e:  # lỗi request LLM: giữ các call đã chạy, ghi lý do vào trace
                if "Timeout" in type(e).__name__:
                    ctx["stopped"] = "timeout"
                else:
                    ctx["stopped"] = "llm_error"
                    trace.error = f"{type(e).__name__}: {e}"
                return
            trace.timing["prompt_tokens"] = max(trace.timing.get("prompt_tokens", 0),
                                                out.usage.get("prompt_tokens", 0))
            messages.append(out.as_assistant_message())
            rec = {"t": t, "text": out.text, "calls": [], "parse_errors": len(out.bad), "validate": [], "results": [],
                   "cached": []}
            if getattr(out, "reasoning", ""):
                rec["reasoning"] = out.reasoning
            trace.steps.append(rec)
            st = dict(out.timing)
            trace.timing["steps"].append(st)
            if out.finish:
                ctx["stopped"] = "finish"
                return
            t2 = time.perf_counter()
            stop = self._exec_calls(out, sample, env, specs, messages, rec, ctx)
            st["tools"] = time.perf_counter() - t2
            if stop:
                return
        ctx["stopped"] = "max_steps"

    def _exec_calls(self, out, sample, env, specs, messages, rec, ctx) -> bool:
        for b in out.bad:
            messages.append(self._tool_msg(b["id"], {"ok": False, "error": "arguments không phải JSON hợp lệ, hãy gọi lại"}))
        if out.bad and not out.calls:
            if ctx["parse_retry"]:
                ctx["stopped"] = "parse_error"
                return True
            ctx["parse_retry"] = True
            return False
        for i, call in enumerate(out.calls):
            spec = specs.get(call.name) or {}
            for pre in self.policy.reads_needed(call, ctx["cache"], spec):
                self._execute(env, pre, ctx)
            call = self.normaliser.canonicalise(call, sample, spec, ctx["cache"])
            call = self.adjust_call(call, sample)
            v = env.validate(call.name, call.arguments)
            if not v["ok"]:
                from src.coerce import repair
                fixed = repair(call.arguments, v["error"], spec)
                if fixed != call.arguments:
                    call.arguments = fixed
                    v = env.validate(call.name, call.arguments)
            if v["ok"] and env.kind(call.name) == "write" and (bad := self._unseen_ref(call, spec, ctx["seen"])):
                # chặn trước env: call bị env từ chối vẫn tính vào bài nộp
                v = {"ok": False, "error": f"{bad} không có trong kết quả tool nào: gọi tool đọc để lấy, "
                                           f"không tìm được thì gọi {ASK}"}
            rec["calls"].append({"name": call.name, "arguments": copy.deepcopy(call.arguments)})
            rec["validate"].append({"name": call.name, "ok": v["ok"], "error": v["error"]})
            if not v["ok"]:  # không gọi env
                rec["results"].append(None)
                messages.append(self._tool_msg(call.id, {"ok": False, "error": v["error"]}))
                continue
            if self.max_same_read and env.kind(call.name) == "read" and self._key(call) not in ctx["cache"] \
                    and ctx["reads"].get(call.name, 0) >= self.max_same_read:
                rec["results"].append(None)  # không gọi env: call đọc thừa bị tính vào bài nộp, làm giảm F1
                messages.append(self._tool_msg(call.id, {"ok": False, "error": "bỏ qua: đã dừng"}))
                ctx["stopped"] = "repeat_read"
                self._skip_rest(out.calls[i + 1:], messages)
                return True
            result, hit = self._execute(env, call, ctx)
            rec["results"].append(result)
            if hit:
                rec["cached"].append(i)
                result = {**result, "note": "đã có kết quả này từ lần gọi trước"}
            messages.append(self._tool_msg(call.id, shorten(result, self.max_live_items, filter_items=False)))
            if call.name == ASK:
                ctx["stopped"] = "ask"
                self._skip_rest(out.calls[i + 1:], messages)
                return True
            if ctx["cache_hits"] >= self.max_cache_hits:
                ctx["stopped"] = "repeat_read"
                self._skip_rest(out.calls[i + 1:], messages)
                return True
        return False

    def _skip_rest(self, calls, messages):
        for c in calls:
            messages.append(self._tool_msg(c.id, {"ok": False, "error": "bỏ qua: đã dừng"}))

    @staticmethod
    def _key(call):
        return call.name, json.dumps(call.arguments, sort_keys=True, ensure_ascii=False)

    def _execute(self, env, call, ctx):
        """Gọi env; call đọc trùng (name, args) trả kết quả cache, không gọi env. -> (result, cache_hit)"""
        key = self._key(call)
        is_read = env.kind(call.name) == "read"
        if is_read and key in ctx["cache"]:
            ctx["cache_hits"] += 1
            return ctx["cache"][key], True
        r = env.call(call.name, call.arguments)
        ctx["seen"] += dumps(r)
        if is_read:
            ctx["cache"][key] = r
            ctx["reads"][call.name] = ctx["reads"].get(call.name, 0) + 1
        return r, False

    @staticmethod
    def _unseen_ref(call, spec: dict, seen: str) -> str | None:
        """Tham số x-ref (ID lấy từ dữ liệu app) hoặc email không xuất hiện ở đâu trong seen -> "tên=giá trị".
        Email người dùng đọc bằng lời có trong seen ở dạng spoken_email."""
        props = (spec.get("parameters") or {}).get("properties") or {}
        for k, v in call.arguments.items():
            for x in v if isinstance(v, list) else [v]:
                if not isinstance(x, str):
                    continue
                if "x-ref" in props.get(k, {}) and f'"{x}"' not in seen or EMAIL.match(x) and x not in seen:
                    return f"{k}={x}"
        return None

    @staticmethod
    def _tool_msg(call_id: str, result) -> dict:
        return {"role": "tool", "tool_call_id": call_id, "content": dumps(result)}
