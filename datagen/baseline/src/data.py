"""Đọc jsonl, catalog, subset dev (spec mục 3.1, 5.7)."""
from __future__ import annotations

import json
from pathlib import Path

from src.config import REPO_ROOT

SPLITS_DIR = REPO_ROOT / "splits"


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_split(root: str | Path, split: str) -> list[dict]:
    return read_jsonl(Path(root) / split / f"{split}.jsonl")


SPLIT_OF_PREFIX = {"train": "train", "public": "public_test", "private": "private_test"}


def env_state(sample_id: str, root: str | Path | None = None) -> dict:
    """state.json ban đầu của mẫu (split suy từ tiền tố id); root mặc định ZAIC_DATA_ROOT hoặc gốc repo. Không có thì {}."""
    import os

    split = SPLIT_OF_PREFIX.get(sample_id.split("_")[0], "")
    p = Path(root or os.environ.get("ZAIC_DATA_ROOT") or REPO_ROOT) / split / f"{split}_environment" / sample_id / "state.json"
    return json.load(open(p, encoding="utf-8")) if p.exists() else {}


def load_catalog(root: str | Path, split: str) -> dict:
    return json.load(open(Path(root) / split / f"{split}_tools_catalog.json", encoding="utf-8"))


def catalog_tools(catalog: dict) -> dict:
    """{tool_name: tool spec} cho mọi app của catalog."""
    return {t["name"]: t for a in catalog["apps"] for t in a["tools"]}


def resolve_subset(subset: str | Path) -> Path:
    """`dev_seen.jsonl` -> splits/dev_seen.jsonl nếu không có file ở đường dẫn đã cho."""
    p = Path(subset)
    if p.exists():
        return p
    q = SPLITS_DIR / p.name
    if q.exists():
        return q
    raise FileNotFoundError(f"không thấy subset {subset} (đã tìm cả {q})")


def load_samples(root, split, subset=None, ids=None, limit=None) -> list[dict]:
    """Mẫu của split, lọc theo subset (file jsonl có trường id) hoặc danh sách id, giữ thứ tự của subset/split."""
    samples = load_split(root, split)
    if subset:
        by_id = {s["id"]: s for s in samples}
        samples = [by_id[r["id"]] for r in read_jsonl(resolve_subset(subset))]
    if ids:
        keep = set(ids)
        samples = [s for s in samples if s["id"] in keep]
    if limit:
        samples = samples[:limit]
    return samples


def sample_class(calls: list[dict]) -> str:
    """Lớp của một chuỗi call: oos ([]), ask (có sys.ask_missing_info), exec."""
    if not calls:
        return "oos"
    if any(c["name"] == "sys.ask_missing_info" for c in calls):
        return "ask"
    return "exec"
