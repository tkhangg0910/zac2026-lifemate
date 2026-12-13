"""Import zaic_tools đúng split, mở ToolEnv, tính gold hash (spec mục 3.3, 5.6).

train/zaic_tools và public_test/zaic_tools là hai gói khác nhau cùng tên module: mỗi process chỉ dùng một split.
"""
from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path


def zaic_tools(root: str | Path, split: str):
    """Module zaic_tools của <root>/<split>; raise nếu process đã nạp gói của split khác."""
    pkg_parent = (Path(root) / split).resolve()
    mod = sys.modules.get("zaic_tools")
    if mod is None:
        sys.path.insert(0, str(pkg_parent))
        mod = importlib.import_module("zaic_tools")
    loaded = Path(mod.__file__).resolve().parent.parent
    if loaded != pkg_parent:
        raise RuntimeError(f"zaic_tools đã nạp từ {loaded}, không phải {pkg_parent}: mỗi process chỉ chạy một split")
    return mod


def open_env(root: str | Path, split: str, sample_id: str):
    return zaic_tools(root, split).ToolEnv(split, sample_id, root=root)


def replay(env, calls: list[dict]) -> list[dict]:
    return [env.call(c["name"], c.get("arguments") or {}) for c in calls]


def gold_hash(root: str | Path, sample: dict) -> str:
    """Hash state sau khi replay label.tool_calls trên state ban đầu (split train)."""
    env = open_env(root, "train", sample["id"])
    replay(env, sample["label"]["tool_calls"])
    return env.get_state_hash()


def gold_hashes(root: str | Path, samples: list[dict], cache_path: str | Path) -> dict:
    """{id: gold hash}, đọc từ cache và bổ sung mẫu còn thiếu."""
    cache_path = Path(cache_path)
    cache = json.load(open(cache_path, encoding="utf-8")) if cache_path.exists() else {}
    missing = [s for s in samples if s["id"] not in cache]
    from src.progress import progress
    for s in progress(missing, total=len(missing), desc="gold hash"):
        cache[s["id"]] = gold_hash(root, s)
    if missing:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        json.dump(dict(sorted(cache.items())), open(cache_path, "w", encoding="utf-8"), indent=0)
    return {s["id"]: cache[s["id"]] for s in samples}
