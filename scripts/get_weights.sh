#!/usr/bin/env bash
# Tải trọng số của bản ens5zr (public 70.03) về đúng bố cục mà scripts/infer/serve.sh, colab/p1_repro.sh và docker/build.sh mong đợi:
#   outputs/release/lifemate-final/{llm-lora-p1 (= adapter cz), llm-lora-cz2, llm-lora-cz3, llm-lora-e1, llm-lora-dx, asr-gipformer (= r42)}
#   models/qwen3.5-4b  (Qwen/Qwen3.5-4B, revision cố định như lúc train)
# ASR: HF asr-gipformer-r42 = Gipformer final train nhiễu, bản train lại 15/11 đúng là bản đã nộp 70.03 (asr-gipformer là bản cũ không nhiễu).
# Repo HF của team là PRIVATE: cần token có quyền đọc (xin chủ repo thêm vào). Không bao giờ commit token.
#   export HF_TOKEN=<token của bạn>; bash scripts/get_weights.sh
set -euo pipefail
cd "$(dirname "$0")/.."
: "${HF_TOKEN:?đặt HF_TOKEN (token đọc được repo private) trước khi chạy}"
export HFR=${HFR:-tkhangg0910/lifemate-p1-repro}
python - <<'PY'
import os
import shutil
from pathlib import Path
from huggingface_hub import snapshot_download

repo, dest = os.environ["HFR"], Path("outputs/release/lifemate-final")
# thư mục trên HF -> thư mục trong release (ghế LEAD luôn tên llm-lora-p1, xem configs/release.sh)
folders = {"llm-lora-cz": "llm-lora-p1", "llm-lora-cz2": "llm-lora-cz2", "llm-lora-cz3": "llm-lora-cz3",
           "llm-lora-e1": "llm-lora-e1", "llm-lora-dx": "llm-lora-dx", "asr-gipformer-r42": "asr-gipformer"}
snapshot_download(repo, allow_patterns=[f"{k}/*" for k in folders], ignore_patterns=["*.pt"], local_dir="outputs/_hf")
for src, dst in folders.items():
    need = "tokens.txt" if src.startswith("asr") else "adapter_config.json"
    if not (Path("outputs/_hf") / src / need).is_file():
        raise SystemExit(f"thiếu {src}/{need} trên {repo}")
    shutil.copytree(Path("outputs/_hf") / src, dest / dst, dirs_exist_ok=True)
    print("ok", dest / dst)
snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", local_dir="models/qwen3.5-4b")
print("ok models/qwen3.5-4b")
PY
