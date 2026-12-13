"""ReadPolicy baseline: không chèn call đọc nào (spec 4). Pha 2 thay bằng bảng policy đọc."""
from __future__ import annotations


class ReadPolicy:
    def __init__(self, **_):
        pass

    def reads_needed(self, call, cache: dict, spec: dict) -> list:
        return []
