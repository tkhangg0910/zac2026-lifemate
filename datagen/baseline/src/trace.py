"""Trace mỗi mẫu (spec mục 3.2, eval-metric mục 3.1), ghi ra traces/<split>/<id>.json."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class Trace:
    id: str
    mode: str = "e2e"
    hyps: list[str] = field(default_factory=list)
    messages_final: list[dict] = field(default_factory=list)
    steps: list[dict] = field(default_factory=list)       # [{t, calls, validate, results}]
    tool_calls: list[dict] = field(default_factory=list)
    state_hash: str = ""
    timing: dict = field(default_factory=lambda: {"steps": []})
    stop: str | None = None                               # finish | ask | max_steps | timeout | repeat_read | ...
    error: str | None = None
    retried: bool = False                                 # đã chạy lại vì timeout lúc LLM chưa trả bước nào

    def to_dict(self) -> dict:
        d = asdict(self)
        if d["error"] is None:
            d.pop("error")
        return d

    def write(self, trace_dir: str | Path) -> None:
        p = Path(trace_dir) / f"{self.id}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        json.dump(self.to_dict(), open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


def read_traces(trace_dir: str | Path, ids=None) -> dict:
    """{id: trace dict} của các file trong trace_dir (lọc theo ids nếu có)."""
    out = {}
    for p in sorted(Path(trace_dir).glob("*.json")):
        if ids is None or p.stem in ids:
            out[p.stem] = json.load(open(p, encoding="utf-8"))
    return out
