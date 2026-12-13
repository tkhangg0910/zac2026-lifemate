#!/usr/bin/env bash
# Dựng bộ external từ đầu tới cuối: tải -> chuyển format -> dịch -> kiểm -> trộn -> đẩy HF.
#
#   ZAIC_DATA_ROOT=/data/zaic bash external/run_external.sh             # đọc LLM_API_KEY, HF_TOKEN từ ../.env
#   SKIP_BUILD=1 bash external/run_external.sh      # đã có data/ext/<source>.jsonl: chỉ dịch, kiểm, trộn, đẩy
#   TRANSLATE_LIMIT=20 SKIP_PUSH=1 bash external/run_external.sh   # thử nhanh bước dịch, không đẩy
#   BACKEND=vllm bash external/run_external.sh      # dịch bằng model mở trên GPU thay vì API
#
# Biến môi trường:
#   ZAIC_DATA_ROOT  thư mục chứa train/ của gói data ZAIC (bắt buộc, trừ khi SKIP_BUILD=1)
#   LLM_API_KEY     key của API dịch; LLM_API_URL, TRANSLATE_MODEL để đổi endpoint, model
#   HF_TOKEN        cần cho tải HF và đẩy lên HF; HF_DATASET repo đích (mặc định zalo101/lifemate-external)
#   PY              python có huggingface_hub, pyarrow, gdown, transformers, jinja2 (mặc định python)
#   BACKEND         api (mặc định) hoặc vllm; VLLM_PY python có vLLM (mặc định ../baseline/.venv-vllm/bin/python)
#   SKIP_TRANSLATE=1  bỏ bước dịch
set -euo pipefail
cd "$(dirname "$0")/.."
[ -f ../.env ] && { set -a; . ../.env; set +a; }
PY="${PY:-python}"
BACKEND="${BACKEND:-api}"

if [ "${SKIP_BUILD:-0}" != "1" ]; then
  : "${ZAIC_DATA_ROOT:?đặt ZAIC_DATA_ROOT}"
  "$PY" -X utf8 external/fetch.py
  "$PY" -X utf8 external/build_external.py
fi
if [ "${SKIP_TRANSLATE:-0}" != "1" ]; then
  ARGS=(--backend "$BACKEND"); [ -n "${TRANSLATE_LIMIT:-}" ] && ARGS+=(--limit "$TRANSLATE_LIMIT")
  [ -n "${TRANSLATE_MODEL:-}" ] && ARGS+=(--model "$TRANSLATE_MODEL")
  TPY="$PY"; [ "$BACKEND" = "vllm" ] && TPY="${VLLM_PY:-../baseline/.venv-vllm/bin/python}"
  "$TPY" -X utf8 external/translate.py "${ARGS[@]}"
fi
"$PY" -X utf8 external/check.py data/ext/*.jsonl
"$PY" -X utf8 external/mix.py
[ "${SKIP_PUSH:-0}" = "1" ] || "$PY" -X utf8 external/push.py --repo "${HF_DATASET:-zalo101/lifemate-external}"
