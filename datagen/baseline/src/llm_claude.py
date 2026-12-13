"""Client Claude (Anthropic SDK) cùng giao diện với src.llm.LLM, dùng làm mốc so sánh khi chấm LLM.
Agent giữ messages/tools theo OpenAI chat; module này đổi sang Messages API mỗi lần gọi.
Không có seed/temperature (API không nhận) nên kết quả không tất định như vLLM.
Cần ANTHROPIC_API_KEY. Kết quả chỉ để phân tích: vòng private chạy offline."""
from __future__ import annotations

import json
import time
from dataclasses import dataclass

from src.llm import Step, ToolCall


def _api_name(name: str) -> str:
    """Tên tool Anthropic chỉ nhận [a-zA-Z0-9_-]: 'smart_home.get_status' -> 'smart_home__get_status'."""
    assert "__" not in name, name
    return name.replace(".", "__")


def _orig_name(name: str) -> str:
    return name.replace("__", ".")


@dataclass
class ClaudeStep(Step):
    blocks: list | None = None   # content gốc của response (có thinking), gửi lại nguyên vẹn ở bước sau

    def as_assistant_message(self) -> dict:
        m = super().as_assistant_message()
        if self.blocks is not None:
            m["claude_blocks"] = self.blocks
        return m


def to_anthropic(messages: list[dict]) -> tuple[str, list[dict]]:
    """OpenAI chat -> (system, messages Anthropic). Các tool message liền nhau gộp vào một user message."""
    system, out = [], []
    for m in messages:
        role = m["role"]
        if role == "system":
            system.append(m["content"])
        elif role == "user":
            out.append({"role": "user", "content": m["content"] or "..."})
        elif role == "assistant":
            if m.get("claude_blocks") is not None:
                out.append({"role": "assistant", "content": m["claude_blocks"]})
                continue
            blocks = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            for tc in m.get("tool_calls") or []:
                try:
                    args = json.loads(tc["function"]["arguments"] or "{}")
                except ValueError:
                    args = {}
                blocks.append({"type": "tool_use", "id": tc["id"], "name": _api_name(tc["function"]["name"]),
                               "input": args if isinstance(args, dict) else {}})
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": "..."}]})
        elif role == "tool":
            res = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            last = out[-1] if out else None
            if last and last["role"] == "user" and isinstance(last["content"], list) \
                    and last["content"] and last["content"][0].get("type") == "tool_result":
                last["content"].append(res)
            else:
                out.append({"role": "user", "content": [res]})
    return "\n\n".join(system), out


def to_tools(tools: list[dict]) -> list[dict]:
    return [{"name": _api_name(t["function"]["name"]), "description": t["function"].get("description", ""),
             "input_schema": t["function"].get("parameters") or {"type": "object", "properties": {}}}
            for t in tools]


class ClaudeLLM:
    def __init__(self, model: str = "claude-haiku-5-5", effort: str = "low", max_tokens: int = 4096,
                 timeout_s: float = 60, **_):
        import anthropic

        self.client = anthropic.Anthropic(timeout=timeout_s)
        self.model, self.effort, self.max_tokens = model, effort, max_tokens

    def warmup(self, messages: list[dict], tools: list[dict], n: int = 1, timeout: float = 600) -> float:
        return 0.0  # API không cần khởi tạo

    def step(self, messages: list[dict], tools: list[dict], timeout: float | None = None) -> Step:
        system, msgs = to_anthropic(messages)
        client = self.client.with_options(timeout=timeout) if timeout else self.client
        t0 = time.perf_counter()
        resp = client.messages.create(
            model=self.model, max_tokens=self.max_tokens, system=system, messages=msgs, tools=to_tools(tools),
            output_config={"effort": self.effort}, cache_control={"type": "ephemeral"})
        dt = time.perf_counter() - t0
        u = resp.usage
        prompt = u.input_tokens + (u.cache_read_input_tokens or 0) + (u.cache_creation_input_tokens or 0)
        usage = {"prompt_tokens": prompt, "completion_tokens": u.output_tokens,
                 "cache_read_tokens": u.cache_read_input_tokens or 0}
        calls = [ToolCall(_orig_name(b.name), dict(b.input), json.dumps(b.input, ensure_ascii=False), b.id)
                 for b in resp.content if b.type == "tool_use"]
        text = "".join(b.text for b in resp.content if b.type == "text")
        timing = {"llm": dt, "prefill_tokens": prompt, "gen_tokens": u.output_tokens}
        # refusal / max_tokens: không có call -> loop dừng như model trả lời xong
        return ClaudeStep(calls, text, finish=not calls, usage=usage, timing=timing,
                          blocks=[b.model_dump(exclude_none=True) for b in resp.content])


CLI_SCHEMA = {"type": "object", "required": ["calls", "text"], "properties": {
    "text": {"type": "string"},
    "calls": {"type": "array", "items": {"type": "object", "required": ["name", "arguments"],
                                         "properties": {"name": {"type": "string"}, "arguments": {"type": "object"}}}}}}
CLI_RULES = ("\n\n# Cách trả lời\nBạn không gọi tool trực tiếp. Mỗi lượt, trả về JSON theo schema: `calls` là các tool cần gọi "
             "ở bước này (tên đúng như danh sách tool, arguments đúng schema), `text` là lời nói với người dùng. "
             "Kết quả tool sẽ có trong lượt sau. Khi không cần gọi thêm tool nào nữa thì trả `calls: []`.\n\n# Tool\n")


def render(messages: list[dict]) -> str:
    """Hội thoại OpenAI (bỏ system) -> văn bản, mỗi message một khối."""
    out = []
    for m in messages:
        if m["role"] == "user":
            out.append(f"[user]\n{m['content']}")
        elif m["role"] == "assistant":
            calls = [{"id": tc["id"], "name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}
                     for tc in m.get("tool_calls") or []]
            out.append(f"[assistant]\n{m.get('content') or ''}" + (f"\ncalls: {json.dumps(calls, ensure_ascii=False)}" if calls else ""))
        elif m["role"] == "tool":
            out.append(f"[tool {m['tool_call_id']}]\n{m['content']}")
    return "\n\n".join(out)


class ClaudeCLILLM:
    """Claude qua CLI `claude -p` (đăng nhập subscription, không cần API key). Mỗi step là một lần gọi không trạng thái:
    hội thoại render thành văn bản, tool call trả về qua structured output. Latency gồm cả thời gian khởi động CLI,
    nên không so được với vLLM."""

    def __init__(self, model: str = "haiku", effort: str = "low", timeout_s: float = 180, claude_bin: str = "claude", **_):
        self.model, self.effort, self.timeout_s, self.bin = model, effort, timeout_s, claude_bin
        self._n = 0

    def warmup(self, messages: list[dict], tools: list[dict], n: int = 1, timeout: float = 600) -> float:
        return 0.0

    def step(self, messages: list[dict], tools: list[dict], timeout: float | None = None) -> Step:
        import os
        import subprocess
        import tempfile

        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        system += CLI_RULES + json.dumps([t["function"] for t in tools], ensure_ascii=False)
        cmd = [self.bin, "-p", "--model", self.model, "--effort", self.effort, "--tools", "", "--output-format", "json",
               "--no-session-persistence", "--strict-mcp-config", "--disable-slash-commands", "--setting-sources", "",
               "--system-prompt-file", "system.md", "--json-schema", json.dumps(CLI_SCHEMA)]
        t0 = time.perf_counter()
        # cwd trống: CLI không đọc CLAUDE.md của repo. System prompt qua file vì Windows giới hạn dòng lệnh 32K ký tự
        with tempfile.TemporaryDirectory() as cwd:
            open(os.path.join(cwd, "system.md"), "w", encoding="utf-8").write(system)
            p = subprocess.run(cmd, input=render(messages), capture_output=True, text=True, encoding="utf-8",
                               timeout=self.timeout_s, cwd=cwd)
        dt = time.perf_counter() - t0
        res = json.loads(p.stdout)
        if res.get("is_error"):
            raise RuntimeError(f"claude CLI: {res.get('result') or p.stderr[-300:]}")
        out = res.get("structured_output") or {}
        u = res.get("usage") or {}
        prompt = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
        usage = {"prompt_tokens": prompt, "completion_tokens": u.get("output_tokens", 0),
                 "cost_usd": res.get("total_cost_usd", 0)}
        calls = []
        for c in out.get("calls") or []:
            self._n += 1
            args = c.get("arguments") if isinstance(c.get("arguments"), dict) else {}
            calls.append(ToolCall(c.get("name", ""), args, json.dumps(args, ensure_ascii=False), f"c{self._n}"))
        timing = {"llm": dt, "prefill_tokens": prompt, "gen_tokens": usage["completion_tokens"], "cost_usd": usage["cost_usd"]}
        return Step(calls, out.get("text") or "", finish=not calls, usage=usage, timing=timing)
