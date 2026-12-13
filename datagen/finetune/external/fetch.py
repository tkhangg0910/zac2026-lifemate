"""Tải data thô của các nguồn external về data/ext/raw/<source>/. File đã có thì bỏ qua.

    python -X utf8 external/fetch.py                 # mọi nguồn
    python -X utf8 external/fetch.py when2call massive

Cần HF_TOKEN trong môi trường cho các bộ trên HF. ToolDial tải từ Google Drive của tác giả (cần gdown).
"""
from __future__ import annotations

import sys
import tarfile
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parent.parent / "data" / "ext" / "raw"

HF = {  # source -> [(repo, file trong repo, tên lưu)]
    "when2call": [("nvidia/When2Call", "train/when2call_train_sft.jsonl", "train_sft.jsonl")],
    "xlam_vi": [("5CD-AI/Vietnamese-Salesforce-xlam-function-calling-60k-gg-translated",
                 "xlam_function_calling_60k_restruct_vi (1).json", "xlam_vi.json")],
    "toolace": [("Team-ACE/ToolACE", "data.json", "data.json")],
    "glaive": [("glaiveai/glaive-function-calling-v2", "glaive-function-calling-v2.json", "data.json")],
    "toucan": [("Agent-Ark/Toucan-1.5M", f"SFT/train-0000{i}-of-00003.parquet", f"sft{i}.parquet") for i in range(3)],
}
TOOLDIAL = {"train_dialogue.json": "1CKzaYzRZ7JU5TCZBsp_av9YOfVEjF6_k",
            "val_dialogue.json": "1qryNe8rLb2_Qz_NGJsMBlB-Y4x4if8Gc"}
MASSIVE_URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
SOURCES = [*HF, "tooldial", "massive"]


def fetch(source: str):
    out = RAW / source
    out.mkdir(parents=True, exist_ok=True)
    if source in HF:
        from huggingface_hub import hf_hub_download
        for repo, file, name in HF[source]:
            if not (out / name).exists():
                p = hf_hub_download(repo, file, repo_type="dataset", local_dir=out / ".hf")
                Path(p).rename(out / name)
    elif source == "tooldial":
        import gdown
        for name, fid in TOOLDIAL.items():
            if not (out / name).exists():
                gdown.download(id=fid, output=str(out / name), quiet=True)
    elif source == "massive":
        if not (out / "vi-VN.jsonl").exists():
            tgz = out / "massive.tar.gz"
            urllib.request.urlretrieve(MASSIVE_URL, tgz)
            with tarfile.open(tgz) as t:
                m = next(x for x in t.getmembers() if x.name.endswith("vi-VN.jsonl"))
                (out / "vi-VN.jsonl").write_bytes(t.extractfile(m).read())
            tgz.unlink()
    else:
        sys.exit(f"không biết nguồn {source}")
    print(f"{source}: {sorted(p.name for p in out.iterdir() if p.is_file())}")


if __name__ == "__main__":
    for s in sys.argv[1:] or SOURCES:
        fetch(s)
