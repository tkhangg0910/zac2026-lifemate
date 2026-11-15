#!/usr/bin/env bash
# Tải trọng số của bản ens5nr (public 68.40) về đúng bố cục mà scripts/infer/serve.sh, colab/p1_repro.sh và docker/build.sh mong đợi:
#   outputs/release/lifemate-final/{llm-lora-p1 (= adapter cn), llm-lora-cn2, llm-lora-cn3, llm-lora-e1, llm-lora-dx, asr-gipformer}
#   models/qwen3.5-4b  (Qwen/Qwen3.5-4B, revision cố định như lúc train)
# Lưu ý ASR: asr-gipformer trên HF là ASR final CŨ (dùng cho ens5n 67.65). ONNX của ASR train nhiễu r42 (ens5nr 68.40) chưa lên HF;
# chỉ có transcript public ở asr_pub/gip_final_r42. Muốn có model: SEED=42 NOISE=1 bash colab/p1_repro.sh asrfinal
# (GPU, khoảng 1.5 giờ, kết quả có thể lệch nhẹ vì train không tất định) rồi chép models/gip_final_r42 vào asr-gipformer.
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
folders = {"llm-lora-cn": "llm-lora-p1", "llm-lora-cn2": "llm-lora-cn2", "llm-lora-cn3": "llm-lora-cn3",
           "llm-lora-e1": "llm-lora-e1", "llm-lora-dx": "llm-lora-dx", "asr-gipformer": "asr-gipformer"}
snapshot_download(repo, allow_patterns=[f"{k}/*" for k in folders], local_dir="outputs/_hf")
for src, dst in folders.items():
    need = "tokens.txt" if src.startswith("asr") else "adapter_config.json"
    if not (Path("outputs/_hf") / src / need).is_file():
        raise SystemExit(f"thiếu {src}/{need} trên {repo}")
    shutil.copytree(Path("outputs/_hf") / src, dest / dst, dirs_exist_ok=True)
    print("ok", dest / dst)
snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", local_dir="models/qwen3.5-4b")
print("ok models/qwen3.5-4b")
PY
