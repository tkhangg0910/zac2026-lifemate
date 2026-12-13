"""Progress bar (tqdm) cho các vòng lặp dài; thiếu tqdm hoặc PROGRESS=0 thì trả iterable gốc.

Không phải terminal (log của notebook) thì cập nhật thưa hơn (mặc định 5 s, đổi bằng PROGRESS_INTERVAL) để log không bị dài.
"""
from __future__ import annotations

import os
import sys


def progress(iterable, total: int | None = None, desc: str = "", unit: str = "mẫu"):
    if os.environ.get("PROGRESS", "1") == "0":
        return iterable
    try:
        from tqdm import tqdm
    except ImportError:
        return iterable
    tty = sys.stderr.isatty()
    interval = float(os.environ.get("PROGRESS_INTERVAL", 0.5 if tty else 5))
    return tqdm(iterable, total=total, desc=desc, unit=unit, mininterval=interval, file=sys.stderr,
                dynamic_ncols=tty, ncols=None if tty else 100, leave=True)
