"""Client LLM qua vLLM OpenAI server (spec 5.3). Parse tool_calls, sửa JSON lỗi bằng json_repair,
fallback parse `<tool_call>...</tool_call>` trong content khi hermes parser không bắt được (spec mục 9)."""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field

_TOOL_TAG = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)


@dataclass
class ToolCall:
    name: str
    arguments: dict
    raw: str
    id: str = ""


@dataclass
class Step:
    calls: list[ToolCall]
    text: str
    finish: bool
    usage: dict
    bad: list[dict] = field(default_factory=list)      # [{id, name, raw}] call có arguments không parse được
    timing: dict = field(default_factory=dict)          # {llm, ttft?, decode?, gen_tokens, prefill_tokens}
    reasoning: str = ""                                 # reasoning_content của provider có thinking (DeepSeek), để distill
    keep_reasoning: bool = False

    def as_assistant_message(self) -> dict:
        m = {"role": "assistant", "content": self.text or ""}
        tc = [{"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.raw}} for c in self.calls]
        tc += [{"id": b["id"], "type": "function", "function": {"name": b["name"], "arguments": b["raw"]}}
               for b in self.bad]
        if tc:
            m["tool_calls"] = tc
        if self.keep_reasoning and self.reasoning:
            # nhét vào content: template Qwen3.5 tự tách <think>…</think> ra reasoning_content, không phụ thuộc
            # vLLM có nhận trường reasoning_content/reasoning của message gửi lên hay không
            m["content"] = f"<think>\n{self.reasoning.strip()}\n</think>\n\n{m['content']}"
        return m


def parse_arguments(raw) -> dict | None:
    if isinstance(raw, dict):
        return raw
    if raw is None or raw == "":
        return {}
    try:
        x = json.loads(raw)
    except (TypeError, ValueError):
        try:
            import json_repair
            x = json_repair.loads(raw)
        except Exception:
            return None
    return x if isinstance(x, dict) else None


def parse_content_calls(text: str) -> tuple[list[tuple[str, object]], str]:
    """Tool call kiểu hermes nằm trong content -> ([(name, arguments)], content còn lại)."""
    out = []
    for blob in _TOOL_TAG.findall(text or ""):
        x = parse_arguments(blob)
        if x and isinstance(x.get("name"), str):
            out.append((x["name"], x.get("arguments", {})))
    return out, _TOOL_TAG.sub("", text or "").strip()


class LLM:
    def __init__(self, base_url: str = "http://localhost:8000/v1", model: str = "Qwen/Qwen3-4B-Instruct-2507",
                 temperature: float = 0, top_p: float = 1, seed: int = 1234, max_tokens: int = 512,
                 api_key: str = "EMPTY", timeout_s: float = 60, extra_body: dict | None = None,
                 api_key_env: str | None = None, keep_reasoning: bool = False, **_):
        """extra_body: gửi thẳng cho vLLM, vd. {"chat_template_kwargs": {"enable_thinking": False}} cho Qwen3.5.
        api_key_env: tên biến môi trường chứa key (API ngoài), để key không nằm trong config.
        keep_reasoning: gửi lại think của các bước trước (model train với think trong lịch sử, finetune/sft_format.py)."""
        import os
        from openai import OpenAI

        api_key = os.environ[api_key_env] if api_key_env else api_key

        self.client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)
        self.model, self.temperature, self.top_p, self.seed, self.max_tokens = model, temperature, top_p, seed, max_tokens
        self.extra_body, self.keep_reasoning = extra_body, keep_reasoning
        self._n = 0

    def _id(self) -> str:
        self._n += 1
        return f"call_{self._n}"

    def warmup(self, messages: list[dict], tools: list[dict], n: int = 1, timeout: float = 600) -> float:
        """Gửi n request song song với prompt thật (max_tokens nhỏ) để vLLM khởi tạo xong kernel/CUDA graph
        trước khi đo mẫu đầu tiên. n nên bằng số worker để khởi tạo đúng kích thước batch. -> số giây."""
        from concurrent.futures import ThreadPoolExecutor

        t0 = time.perf_counter()
        one = lambda _: self.client.chat.completions.create(  # noqa: E731
            model=self.model, messages=messages, tools=tools, tool_choice="auto", temperature=self.temperature,
            top_p=self.top_p, seed=self.seed, max_tokens=16, timeout=timeout, extra_body=self.extra_body)
        with ThreadPoolExecutor(max_workers=max(1, n)) as ex:
            list(ex.map(one, range(max(1, n))))
        return time.perf_counter() - t0

    def step(self, messages: list[dict], tools: list[dict], timeout: float | None = None) -> Step:
        t0 = time.perf_counter()
        kw = {"timeout": timeout} if timeout else {}
        resp = self.client.chat.completions.create(
            model=self.model, messages=messages, tools=tools, tool_choice="auto", temperature=self.temperature,
            top_p=self.top_p, seed=self.seed, max_tokens=self.max_tokens, extra_body=self.extra_body, **kw)
        dt = time.perf_counter() - t0
        msg = resp.choices[0].message
        usage = {"prompt_tokens": getattr(resp.usage, "prompt_tokens", 0) or 0,
                 "completion_tokens": getattr(resp.usage, "completion_tokens", 0) or 0} if resp.usage else {}
        raw_calls = [(tc.id or self._id(), tc.function.name, tc.function.arguments) for tc in (msg.tool_calls or [])]
        text = msg.content or ""
        if not raw_calls and "<tool_call>" in text:
            found, text = parse_content_calls(text)
            raw_calls = [(self._id(), n, a) for n, a in found]
        calls, bad = [], []
        for cid, name, raw in raw_calls:
            args = parse_arguments(raw)
            raw_s = raw if isinstance(raw, str) else json.dumps(raw, ensure_ascii=False)
            if args is None:
                bad.append({"id": cid, "name": name, "raw": raw_s})
            else:
                calls.append(ToolCall(name, args, raw_s, cid))
        timing = {"llm": dt, "prefill_tokens": usage.get("prompt_tokens", 0),
                  "gen_tokens": usage.get("completion_tokens", 0)}
        return Step(calls, text, finish=not raw_calls, usage=usage, bad=bad, timing=timing,
                    reasoning=getattr(msg, "reasoning_content", None) or getattr(msg, "reasoning", None) or "",
                    keep_reasoning=self.keep_reasoning)


class GoldLLM:
    """LLM giả cho chế độ oracle qua vòng lặp: mỗi bước phát một call của label.tool_calls, hết thì finish.
    Agent gọi reset_for(sample) đầu mỗi mẫu."""

    def __init__(self, **_):
        self.queue: list[dict] = []
        self._n = 0

    def reset_for(self, sample: dict) -> None:
        self.queue = list(sample["label"]["tool_calls"])

    def step(self, messages: list[dict], tools: list[dict], timeout: float | None = None) -> Step:
        if not self.queue:
            return Step([], "Xong.", finish=True, usage={})
        c = self.queue.pop(0)
        self._n += 1
        args = c.get("arguments") or {}
        return Step([ToolCall(c["name"], dict(args), json.dumps(args, ensure_ascii=False), f"g{self._n}")], "",
                    finish=False, usage={})
