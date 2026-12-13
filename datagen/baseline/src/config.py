"""Đọc config YAML và dựng module theo tên class (spec mục 4, 6).

`cls: ASR` tra trong module mặc định của mục (asr -> src.asr); `cls: pkg.mod:MyASR` để dùng class ở module khác.
Các khoá còn lại của mục được truyền làm kwargs cho constructor.
Biến môi trường ZAIC_DATA_ROOT (nếu có) ghi đè data_root: gói dữ liệu không nằm trong git.
"""
from __future__ import annotations

import importlib
import os
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
MODULES = {"asr": "src.asr", "llm": "src.llm", "prompt": "src.prompt",
           "normaliser": "src.normaliser", "policy": "src.policy", "router": "src.router"}


def load_config(path: str | Path) -> dict:
    cfg = yaml.safe_load(open(path, encoding="utf-8")) or {}
    root = Path(os.environ.get("ZAIC_DATA_ROOT") or cfg.get("data_root", "."))
    cfg["data_root"] = str(root if root.is_absolute() else (REPO_ROOT / root).resolve())
    return cfg


def build(section: str, cfg: dict, **extra):
    """Dựng module của `section` từ cfg[section]; `extra` ghi đè kwargs."""
    conf = dict(cfg.get(section) or {})
    cls_name = conf.pop("cls")
    mod_name, _, cls_name = cls_name.rpartition(":") if ":" in cls_name else (MODULES[section], "", cls_name)
    cls = getattr(importlib.import_module(mod_name), cls_name)
    conf.update(extra)
    return cls(**conf)
