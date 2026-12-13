"""Router baseline: luôn CONTINUE, để LLM tự quyết OOS/ask (spec 4)."""
from __future__ import annotations

from typing import Literal


class Router:
    def __init__(self, **_):
        pass

    def decide(self, hyps: list[str], sample: dict, tools: list[dict]) -> Literal["OOS", "CONTINUE"]:
        return "CONTINUE"
