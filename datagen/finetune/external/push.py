"""Đẩy bộ external đã trộn lên HF Hub, repo dataset private.

    HF_TOKEN=... python -X utf8 external/push.py --repo zalo101/lifemate-external

Đẩy data/ext/mix_v1/ (train, val, replay, stats.md), các file theo nguồn data/ext/*.jsonl, stats.json, và README.
"""
from __future__ import annotations

import argparse

from common import FT

EXT = FT / "data" / "ext"
CARD = """---
license: other
private: true
---
# LifeMate external SFT data

Data ngoài cho fine-tune Qwen3-4B, track LifeMate của Zalo AI Challenge 2026. Format giống `build_sft.py`:
`{{id, class, messages, tools, train_from, source, lang}}`, system prompt giống các run trước.
Không có data ZAIC; ZAIC `train_sft` nhân 3 được nối vào lúc train.

- `mix_v1/train.jsonl`, `mix_v1/val.jsonl`: dùng cho giai đoạn 1.
- `mix_v1/replay.jsonl`: replay cho giai đoạn 2, ưu tiên ask và oos.
- `<source>.jsonl`: từng nguồn sau khi chuyển format. `<source>_vi.jsonl`: bản đã dịch.

| nguồn | license |
|---|---|
| nvidia/When2Call | CC BY 4.0 |
| holi-lab/ToolDial | MIT |
| AmazonScience/massive vi-VN | CC BY 4.0 |
| Salesforce xLAM-60k, qua 5CD-AI bản dịch Google | gốc CC BY 4.0, bản dịch không ghi |
| Team-ACE/ToolACE | Apache-2.0 |
| Agent-Ark/Toucan-1.5M | Apache-2.0 |

{stats}
"""


def main():
    from huggingface_hub import HfApi

    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="zalo101/lifemate-external")
    a = ap.parse_args()
    stats = "\n".join(p.read_text(encoding="utf-8").replace("# mix_", "## mix_") for p in sorted(EXT.glob("mix_v*/stats.md")))
    (EXT / "README.md").write_text(CARD.format(stats=stats), encoding="utf-8")
    api = HfApi()
    api.create_repo(a.repo, repo_type="dataset", private=True, exist_ok=True)
    api.upload_folder(repo_id=a.repo, repo_type="dataset", folder_path=str(EXT),
                      allow_patterns=["*.jsonl", "stats.json", "README.md", "mix_v*/*"], ignore_patterns=["raw/*", ".cache/*", "old_vi/*"],
                      commit_message="external data")
    print(f"đã đẩy lên https://huggingface.co/datasets/{a.repo}")


if __name__ == "__main__":
    main()
