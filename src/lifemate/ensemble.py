"""Step-level ensemble of several LoRA agents on ONE ToolEnv (the kit allows exactly one ToolEnv per sample and counts every call).

At every turn each member sees the same trajectory (assistant calls + tool results so far) under its own orchestration (system
prompt and request message: E1, E1D or E1P), all members are asked in parallel, and the proposals are voted: a proposal is the
ordered list of (tool name, canonical arguments), or STOP when the member emits no call. The proposal with most votes wins;
ties go to the earliest member in the list. The agent loop (lifemate.agent.execute) then executes only the winning proposal, so
one trajectory is run, exactly as with a single model.

EnsembleChat has the LocalChat interface (complete(messages, tools, timeout)); bind() must be called once per sample with the
item, transcript and installed specs so each member's head messages can be rebuilt.
"""
from __future__ import annotations

import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from .agent import prompt_for, user_message
from .llm import LocalChat


def _proposal_key(response: dict) -> str:
    message = response["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    if not calls:
        return "STOP"
    out = []
    for call in calls:
        fn = call.get("function", {})
        try:
            args = json.loads(fn.get("arguments") or "{}")
        except (TypeError, ValueError):
            args = fn.get("arguments")
        out.append([fn.get("name"), args])
    return json.dumps(out, ensure_ascii=False, sort_keys=True)


class EnsembleChat:
    def __init__(self, url: str, members: list[tuple[str, str]], timeout: float = 25) -> None:
        """members: [(served model name, orchestration), ...]; the first is the tie-breaker."""
        if not members:
            raise ValueError("empty ensemble")
        self.members = [(LocalChat(url, name, timeout), name, orch) for name, orch in members]
        self.pool = ThreadPoolExecutor(max_workers=len(members))
        self.heads: dict[str, tuple[dict, dict]] = {}
        self.last_votes: list[dict] = []

    def bind(self, item: dict, transcript: str, specs: list[dict]) -> None:
        self.heads = {orch: ({"role": "system", "content": prompt_for(orch)}, user_message(item, transcript, orch, specs))
                      for _, _, orch in self.members}

    def _view(self, messages: list[dict], orch: str) -> list[dict]:
        """The agent's messages with the system prompt and the request message of this member's orchestration."""
        system, user = self.heads[orch]
        out = list(messages)
        out[0] = system
        idx = next(i for i, m in enumerate(out) if m.get("role") == "user")
        out[idx] = user
        return out

    def complete(self, messages: list[dict], tools: list[dict], timeout: float | None = None) -> dict:
        futures = [self.pool.submit(chat.complete, self._view(messages, orch), tools, timeout) for chat, _, orch in self.members]
        responses, errors = [], []
        for f in futures:
            try:
                responses.append(f.result())
            except Exception as exc:   # a failed member just loses its vote
                responses.append(None)
                errors.append(f"{type(exc).__name__}: {exc}")
        keys = [(_proposal_key(r) if r is not None else None) for r in responses]
        if not any(k is not None for k in keys):
            raise RuntimeError("every ensemble member failed: " + "; ".join(errors))
        flat = vote(keys, "flat")
        win = vote(keys, VOTE)
        self.last_votes.append({"members": [name for _, name, _ in self.members], "keys": keys, "winner": win, "flat_winner": flat,
                                "rule": VOTE, "agreement": f"{keys.count(keys[win])}/{len(self.members)}", "errors": errors})
        return responses[win]


VOTE = os.environ.get("LIFEMATE_VOTE", "flat")  # flat: phiếu theo cả chuỗi (tool + tham số); 2stage: theo dãy tên tool rồi tham số


def _sig(key: str) -> str:
    return "STOP" if key == "STOP" else json.dumps([c[0] for c in json.loads(key)])


def vote(keys: list[str | None], rule: str = "flat") -> int:
    """Index of the winning member. Ties go to the earliest member. None = failed member (no vote)."""
    live = [i for i, k in enumerate(keys) if k is not None]
    pool = live
    if rule == "2stage":  # tầng 1: dãy tên tool (hoặc STOP); tầng 2: tham số trong nhóm thắng
        sigs = Counter(_sig(keys[i]) for i in live)
        top = max(sigs.values())
        best_sig = next(_sig(keys[i]) for i in live if sigs[_sig(keys[i])] == top)
        pool = [i for i in live if _sig(keys[i]) == best_sig]
    counts = Counter(keys[i] for i in pool)
    top = max(counts.values())
    return next(i for i in pool if counts[keys[i]] == top)


def _selftest() -> None:
    X = lambda a: json.dumps([["app.x", {"a": a}]])
    k = ["STOP", "STOP", X(1), X(2), X(3)]
    assert vote(k, "flat") == 0 and vote(k, "2stage") == 2
    same = [X(1)] * 5
    assert vote(same, "flat") == vote(same, "2stage") == 0
    assert vote([None, X(1), X(2), X(2)], "2stage") == 2 and vote([None, "STOP"], "2stage") == 1
    # ghi chú `Tính:` (member vn/cn*) là content đứng trước call: khoá phiếu chỉ tính call, nên có/không ghi chú cùng một phiếu
    R = lambda content, calls: {"choices": [{"message": {"content": content, "tool_calls": calls}}]}
    call = [{"type": "function", "id": "c1", "function": {"name": "calendar__update_event", "arguments": '{"start": "2026-11-29T09:00"}'}}]
    keys = [_proposal_key(R(c, call)) for c in (None, "", "Tính: 08:00 + 1 giờ = 2026-11-29T09:00\n\n")]
    assert len(set(keys)) == 1 and _proposal_key(R("Tính: mưa=false = không làm", None)) == _proposal_key(R(" ", [])) == "STOP"
    # không member nào ghi chú: khoá và người thắng y như trước (cùng chuỗi khoá cũ)
    assert keys[0] == json.dumps([["calendar__update_event", {"start": "2026-11-29T09:00"}]], ensure_ascii=False, sort_keys=True)
    assert vote([keys[2], keys[0], X(1)], "flat") == 0 and vote([X(1), keys[2], keys[0]], "flat") == 1


_selftest()
