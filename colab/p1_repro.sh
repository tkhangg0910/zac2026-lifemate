#!/bin/bash
# Bản trong repo best_baseline: chạy ngay trên code của repo này (đã vá sẵn ensemble/asr/docker_predict/train_gipformer,
# llm.py max_tokens 512 như bản ens5c4), không clone Datyth, không tải extra/*.py từ HF. Chạy: cd <repo> && bash colab/p1_repro.sh <bước>
# W=<thư mục làm việc ngoài repo> (mặc định /marimo trên molab), HFR=<repo HF> (mặc định repo private của team; cần quyền ghi để
# backup checkpoint / đẩy kết quả, chỉ đọc thì các bước tải về vẫn chạy nhưng bước upload sẽ báo lỗi).
#
# Tái lập recipe "p1 + ASR final" của repo công khai Datyth/ZaloAI-Challenge-lifemate (MIT, public 61.26) trên molab:
# train trên TOÀN BỘ TRAIN (1545 task), mỗi task 2 bản (transcript chuẩn + transcript Gipformer gốc), 2 epoch cố định.
# Không dùng checkpoint họ phát hành (ra sau 26/10): tự train lại từ model gốc bằng code của họ.
# Dùng: bash p1_repro.sh <bước>...   bước: data | train | asr | predict   (cần HF_TOKEN; mọi bước chạy lại được)
#   data     transcript Gipformer gốc cho audio TRAIN, quỹ đạo E1P, dòng recovery x2 -> outputs/sft/data_full_p1
#   train    LoRA p1 (2 epoch, lr 1e-4, bf16, trọng số chữ tự do 0.3); checkpoint mới nhất đẩy lên HF, chạy lại là train tiếp
#   asr      Gipformer fine-tune trên mọi audio TRAIN (3 epoch, nhãn số v3, augmentation), xuất ONNX
#   predict  vLLM + agent một luồng trên public_test (đúng đường chạy Docker của họ), validate, đẩy submission lên HF
# Sandbox molab hay chết: sản phẩm từng bước nằm ở repo HF $HFR, bước nào có rồi thì tải về thay vì làm lại.
# NAME=<tên bản nộp> ASR_SRC=<thư mục ONNX khác> để chạy predict với ASR khác.
set -uo pipefail
export W=${W:-/marimo} HFR=${HFR:-tkhangg0910/lifemate-p1-repro}
R=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd); V=/tmp/lmv  # venv ở /tmp: uv không tạo được venv trong /marimo (gVisor)
REV=6ef76e00647bf44e14bcb084b58ef0c503584f55
export PYTHONUNBUFFERED=1 PYTHONPATH=$R/src

hf() { python - "$@" <<'PY'
import os, sys
from huggingface_hub import HfApi, snapshot_download
a, repo = HfApi(), os.environ["HFR"]
cmd, *x = sys.argv[1:]
if cmd == "init":
    a.create_repo(repo, private=True, exist_ok=True)
elif cmd == "up":      # up <thư mục hoặc file local> <đường dẫn trong repo>
    (a.upload_folder if os.path.isdir(x[0]) else a.upload_file)(
        **({"folder_path": x[0]} if os.path.isdir(x[0]) else {"path_or_fileobj": x[0]}), path_in_repo=x[1], repo_id=repo,
        commit_message=x[1])
elif cmd == "down":    # down <tiền tố trong repo> <thư mục local>: in 1 nếu có file
    files = [f for f in a.list_repo_files(repo) if f.startswith(x[0])]
    if files:
        snapshot_download(repo, allow_patterns=[x[0] + "*"], local_dir=x[1])
    print(1 if files else 0)
PY
}

base() {  # model gốc, venv; code đã nằm sẵn trong repo này
  cd $R && { hf init 2>/dev/null || echo "không tạo/kiểm được repo HF $HFR (chỉ có quyền đọc?)"; }
  python -c "import uv" 2>/dev/null || python -m pip install -q uv huggingface_hub
  mkdir -p $W $V models outputs
}
qwen() { [ -f models/qwen3.5-4b/config.json ] || python -c "
from huggingface_hub import snapshot_download as d
d('Qwen/Qwen3.5-4B', revision='851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a', local_dir='models/qwen3.5-4b')"; }
gip() { [ -f models/gipformer1.5-68m-rnnt/tokens.txt ] || python -c "
from huggingface_hub import snapshot_download as d
d('g-group-ai-lab/gipformer1.5-68M-rnnt', revision='dd9227dcd8705c13f33bdbe59728d546ab94480f', local_dir='models/gipformer1.5-68m-rnnt')"; }
kit() {  # $1 = 1: cần cả audio TRAIN. Kit có hàng nghìn file nhỏ nên HF trả 429: tải lại tới khi đủ, rồi gói 1 file tar lên $HFR cho lần sau
  python - "${1:-0}" <<'PY'
import os, subprocess, sys, time
from huggingface_hub import HfApi, hf_hub_download, snapshot_download as d
root, repo, a = "data/train+public_test", os.environ["HFR"], HfApi()
need_audio = sys.argv[1] == "1"
have = lambda: os.path.exists(f"{root}/.ok_full") or (not need_audio and os.path.exists(f"{root}/.ok_noaudio"))  # tải dở không tính
def retry(fn):
    for k in range(40):
        try:
            return fn()
        except Exception as e:
            print(f"tải lỗi lần {k + 1}: {type(e).__name__}, đợi 150 s", flush=True)
            time.sleep(150)
    raise SystemExit("tải kit thất bại")
if not have():
    names = retry(lambda: a.list_repo_files(repo))
    tar = "kit/kit_full.tar" if "kit/kit_full.tar" in names else "kit/kit_noaudio.tar" if not need_audio and "kit/kit_noaudio.tar" in names else None
    if tar:
        os.makedirs(root, exist_ok=True)
        subprocess.run(["tar", "-xf", retry(lambda: hf_hub_download(repo, tar)), "-C", root], check=True)
    else:
        src = "triet-bit/zaic-lifemate-data"
        retry(lambda: d(src, repo_type="dataset", local_dir=root, allow_patterns=["public_test/**"], max_workers=4))
        retry(lambda: d(src, repo_type="dataset", local_dir=root, allow_patterns=["train/**"], max_workers=4,
                        ignore_patterns=[] if need_audio else ["train/audio/**"]))
        out = "/tmp/kit_full.tar" if need_audio else "/tmp/kit_noaudio.tar"
        subprocess.run(["tar", "-cf", out, "--exclude=.cache", "-C", root, "train", "public_test"], check=True)
        retry(lambda: a.upload_file(path_or_fileobj=out, path_in_repo="kit/" + os.path.basename(out), repo_id=repo, commit_message="kit"))
    open(f"{root}/.ok_full" if need_audio or tar == "kit/kit_full.tar" else f"{root}/.ok_noaudio", "w").close()
PY
}
venv() {  # venv <tên> <lệnh cài...>: tạo một lần, link vào repo như script của họ mong đợi
  local n=$1; shift
  [ -f $V/$n/.ok ] || { uv venv -q --clear --python 3.12 $V/$n && "$@" && touch $V/$n/.ok; } || return 1
  ln -sfn $V/$n $R/.venv${n:+-$n}; [ $n = infer ] && ln -sfn $V/infer $R/.venv; return 0
}

data() {
  [ -s outputs/sft/data_full_p1/train.jsonl ] && return 0
  mkdir -p outputs/sft/data_full_p1
  if [ "$(hf down data_full_p1/ outputs/sft/_hf)" = 1 ]; then cp outputs/sft/_hf/data_full_p1/train.jsonl outputs/sft/data_full_p1/; return 0; fi
  kit 1 && gip || return 1
  python -c "import sherpa_onnx, soundfile" 2>/dev/null || python -m pip install -q sherpa-onnx soundfile
  mkdir -p outputs/asr
  if [ "$(hf down asr_cache/gipformer_train/ outputs/asr/_hf)" = 1 ]; then mkdir -p outputs/asr/gipformer_train; cp outputs/asr/_hf/asr_cache/gipformer_train/* outputs/asr/gipformer_train/
  else python scripts/infer/asr_cache.py --split train --output-dir outputs/asr/gipformer_train --workers $(( $(nproc) > 12 ? 12 : $(nproc) )) | tail -3
       hf up outputs/asr/gipformer_train asr_cache/gipformer_train; fi
  rm -rf outputs/sft/e1p_all
  python scripts/data/prepare_agent_sft.py --orchestration E1P --include-validation --output-dir outputs/sft/e1p_all || return 1
  cat outputs/sft/e1p_all/train.jsonl outputs/sft/e1p_all/dev.jsonl > outputs/sft/e1p_all/all.jsonl  # script tách 10% ra dev.jsonl, bản cuối train cả
  python scripts/data/inject_recovery.py --input outputs/sft/e1p_all/all.jsonl --output outputs/sft/e1p_all/recovery.jsonl || return 1
  cat outputs/sft/e1p_all/all.jsonl outputs/sft/e1p_all/recovery.jsonl outputs/sft/e1p_all/recovery.jsonl > outputs/sft/data_full_p1/train.jsonl
  wc -l outputs/sft/e1p_all/all.jsonl outputs/sft/e1p_all/recovery.jsonl outputs/sft/data_full_p1/train.jsonl  # họ: 3090, 92, 3274
  hf up outputs/sft/data_full_p1/train.jsonl data_full_p1/train.jsonl
}

train() {
  local O=outputs/sft/q35_full_p1
  [ -f $O/adapter/adapter_model.safetensors ] && return 0
  if [ "$(hf down llm-lora-p1/ outputs/_hf)" = 1 ]; then mkdir -p $O; cp -r outputs/_hf/llm-lora-p1 $O/adapter; return 0; fi
  data && qwen && venv train uv pip install -q --python $V/train/bin/python -e "$R[sft]" || return 1
  mkdir -p $O
  if ! ls -d $O/checkpoint-* >/dev/null 2>&1 && [ "$(hf down ckpt_p1/ outputs/_hf)" = 1 ]; then  # sandbox mới: lấy checkpoint đã backup
    cp -r outputs/_hf/ckpt_p1/checkpoint-* $O/ && ls -d $O/checkpoint-*; fi
  ( while sleep 240; do  # backup: chỉ giữ checkpoint mới nhất trên HF (ghi đè cùng thư mục)
      c=$(ls -d $O/checkpoint-* 2>/dev/null | sort -V | tail -1); [ -n "$c" ] && [ "$c" != "${last:-}" ] && [ -f $c/trainer_state.json ] || continue
      rm -rf outputs/_up && mkdir -p outputs/_up && cp -r $c outputs/_up/ && python - <<'PY' && last=$c && echo "backup $c"
import os
from huggingface_hub import HfApi
HfApi().upload_folder(repo_id=os.environ["HFR"], folder_path="outputs/_up", path_in_repo="ckpt_p1", delete_patterns=["checkpoint-*/**"],
                      commit_message="checkpoint p1")
PY
    done ) & local bk=$!
  $V/train/bin/python scripts/train/train_agent_sft.py --data-dir outputs/sft/data_full_p1 --out $O --model models/qwen3.5-4b \
    --epochs 2 --lr 1e-4 --save-steps 50 --fuzzy-weight 0.3 --bf16-base --grad-ckpt on --resume; local rc=$?
  kill $bk 2>/dev/null
  [ $rc = 0 ] && [ -f $O/adapter/adapter_model.safetensors ] && hf up $O/adapter llm-lora-p1 && echo TRAIN_P1_DONE
  return $rc
}

member() {  # adapter thứ hai/ba cho bỏ phiếu: M=<tên> ORCH=E1|E1D|E1P REC=0|1 SEED=<số>; cùng công thức p1, khác prompt/seed
  local M=${M:?} D=outputs/sft/data_full_$M O=outputs/sft/q35_full_$M
  [ -f $O/adapter/adapter_model.safetensors ] && return 0
  if [ "$(hf down llm-lora-$M/ outputs/_hf)" = 1 ]; then mkdir -p $O; cp -r outputs/_hf/llm-lora-$M $O/adapter; return 0; fi
  if [ ! -s $D/train.jsonl ] && [ "$(hf down data_full_$M/ outputs/sft/_hf)" = 1 ]; then mkdir -p $D; cp outputs/sft/_hf/data_full_$M/train.jsonl $D/; fi
  if [ ! -s $D/train.jsonl ] && [ -n "${BASE:-}" ]; then  # BASE=<member>: data của member đó + EXTRA
    [ "$(hf down data_full_$BASE/ outputs/sft/_hf)" = 1 ] || return 1
    mkdir -p $D; cp outputs/sft/_hf/data_full_$BASE/train.jsonl $D/train.jsonl
    if [ -n "${EXTRA:-}" ]; then [ "$(hf down extra/$EXTRA outputs/sft/_hf)" = 1 ] && cat outputs/sft/_hf/extra/$EXTRA >> $D/train.jsonl || return 1; fi
    wc -l $D/train.jsonl; hf up $D/train.jsonl data_full_$M/train.jsonl
  fi
  if [ ! -s $D/train.jsonl ]; then
    kit 0 || return 1
    [ -s outputs/asr/gipformer_train/asr_outputs.jsonl ] || { [ "$(hf down asr_cache/gipformer_train/ outputs/asr/_hf)" = 1 ] &&
      mkdir -p outputs/asr/gipformer_train && cp outputs/asr/_hf/asr_cache/gipformer_train/* outputs/asr/gipformer_train/; } || return 1
    python -c "import sherpa_onnx, soundfile" 2>/dev/null || python -m pip install -q sherpa-onnx soundfile
    rm -rf outputs/sft/m_$M && mkdir -p $D
    local iv=--include-validation; [ "${NOVAL:-0}" = 1 ] && iv=""  # NOVAL=1: giữ val sạch để đo
    local ac=outputs/asr/gipformer_train/asr_outputs.jsonl  # ACACHE=<tiền tố HF>: nguồn nhiễu khác (cross-fit) thay Gipformer gốc
    if [ -n "${ACACHE:-}" ]; then [ "$(hf down $ACACHE/ outputs/_hf)" = 1 ] || return 1; ac=outputs/_hf/$ACACHE/asr_outputs.jsonl; fi
    python scripts/data/prepare_agent_sft.py --orchestration ${ORCH:?} $iv --asr-cache $ac --output-dir outputs/sft/m_$M || return 1
    cat outputs/sft/m_$M/train.jsonl outputs/sft/m_$M/dev.jsonl > outputs/sft/m_$M/all.jsonl
    if [ "${REC:-1}" = 1 ]; then
      python scripts/data/inject_recovery.py --input outputs/sft/m_$M/all.jsonl --output outputs/sft/m_$M/recovery.jsonl || return 1
      cat outputs/sft/m_$M/all.jsonl outputs/sft/m_$M/recovery.jsonl outputs/sft/m_$M/recovery.jsonl > $D/train.jsonl
    else cp outputs/sft/m_$M/all.jsonl $D/train.jsonl; fi
    local x; for x in ${EXTRA:-}; do [ "$(hf down extra/$x outputs/sft/_hf)" = 1 ] && cat outputs/sft/_hf/extra/$x >> $D/train.jsonl || return 1; done  # EXTRA nhiều file, cách nhau dấu cách
    wc -l outputs/sft/m_$M/all.jsonl $D/train.jsonl; hf up $D/train.jsonl data_full_$M/train.jsonl
  fi
  qwen && venv train uv pip install -q --python $V/train/bin/python -e "$R[sft]" || return 1
  mkdir -p $O
  if ! ls -d $O/checkpoint-* >/dev/null 2>&1 && [ "$(hf down ckpt_$M/ outputs/_hf)" = 1 ]; then cp -r outputs/_hf/ckpt_$M/checkpoint-* $O/; fi
  ( while sleep 240; do
      c=$(ls -d $O/checkpoint-* 2>/dev/null | sort -V | tail -1); [ -n "$c" ] && [ "$c" != "${last:-}" ] && [ -f $c/trainer_state.json ] || continue
      rm -rf outputs/_up_$M && mkdir -p outputs/_up_$M && cp -r $c outputs/_up_$M/ && python - "$M" <<'PY' && last=$c && echo "backup $c"
import os, sys
from huggingface_hub import HfApi
m = sys.argv[1]
HfApi().upload_folder(repo_id=os.environ["HFR"], folder_path=f"outputs/_up_{m}", path_in_repo=f"ckpt_{m}", delete_patterns=["checkpoint-*/**"],
                      commit_message=f"checkpoint {m}")
PY
    done ) & local bk=$!
  $V/train/bin/python scripts/train/train_agent_sft.py --data-dir $D --out $O --model models/qwen3.5-4b \
    --epochs 2 --lr 1e-4 --save-steps 50 --fuzzy-weight 0.3 --bf16-base --grad-ckpt on --seed ${SEED:-3407} --resume; local rc=$?
  kill $bk 2>/dev/null
  [ $rc = 0 ] && [ -f $O/adapter/adapter_model.safetensors ] && hf up $O/adapter llm-lora-$M && echo "MEMBER_DONE $M"
  return $rc
}

asr() {
  local M=models/gipformer-lm-final
  [ -f $M/encoder.onnx ] && return 0
  if [ "$(hf down asr-gipformer/ outputs/_hf)" = 1 ]; then mkdir -p $M; cp outputs/_hf/asr-gipformer/* $M/; return 0; fi
  kit 1 && gip || return 1
  [ -x .venv-asr/bin/python ] || { sed -i "s#uv venv .venv-asr#uv venv $V/asr#; s#\.venv-asr/bin/python#$V/asr/bin/python#g" scripts/setup/setup_asr_env.sh
    bash scripts/setup/setup_asr_env.sh && ln -sfn $V/asr $R/.venv-asr; } || return 1
  [ -f $V/asr/.deps ] || { for p in urllib3 requests $(grep -vE '^\s*(#|$|-|torch|k2|kaldifeat)' models/.research/icefall/requirements.txt | sed 's/[ ;#].*//'); do
      uv pip install -q --python $V/asr/bin/python "$p" || echo "bỏ qua $p"; done; touch $V/asr/.deps; }  # icefall import nhiều gói; setup_asr_env thiếu
  [ -s outputs/asr/gipformer_train/asr_outputs.jsonl ] || { python -c "import sherpa_onnx, soundfile" 2>/dev/null || python -m pip install -q sherpa-onnx soundfile
    if [ "$(hf down asr_cache/gipformer_train/ outputs/asr/_hf)" = 1 ]; then mkdir -p outputs/asr/gipformer_train; cp outputs/asr/_hf/asr_cache/gipformer_train/* outputs/asr/gipformer_train/
    else python scripts/infer/asr_cache.py --split train --output-dir outputs/asr/gipformer_train --workers 8 | tail -3; fi; }
  [ -f outputs/asr_sft/asr_full/train.jsonl ] || .venv-asr/bin/python scripts/data/prepare_gipformer_sft.py --output-dir outputs/asr_sft/asr_full --final || return 1
  .venv-asr/bin/python -c "import sherpa_onnx, soundfile" 2>/dev/null || uv pip install -q --python $V/asr/bin/python sherpa-onnx soundfile  # export kiểm tra bằng sherpa
  [ -f outputs/asr_sft/gip_final/best.pt ] || .venv-asr/bin/python scripts/train/train_gipformer.py --data-dir outputs/asr_sft/asr_full --output-dir outputs/asr_sft/gip_final \
    --physical-gpu 0 --epochs 3 --learning-rate 2e-5 --train-all --accum 4 --targets v3 --augment --final \
    --hyp-cache outputs/asr/gipformer_train/asr_outputs.jsonl --eval-every 2000 --patience 99 --max-dev-audio 300 || return 1
  .venv-asr/bin/python scripts/train/export_gipformer.py --best outputs/asr_sft/gip_final/best.pt --output-dir $M || return 1
  hf up $M asr-gipformer && echo ASR_DONE
}

asr_env() {  # môi trường ASR (venv, deps, sherpa) + cache Gipformer gốc của TRAIN
  kit 1 && gip || return 1
  [ -x .venv-asr/bin/python ] || { sed -i "s#uv venv .venv-asr#uv venv $V/asr#; s#\.venv-asr/bin/python#$V/asr/bin/python#g" scripts/setup/setup_asr_env.sh
    bash scripts/setup/setup_asr_env.sh && ln -sfn $V/asr $R/.venv-asr; } || return 1
  [ -f $V/asr/.deps ] || { for p in urllib3 requests $(grep -vE '^\s*(#|$|-|torch|k2|kaldifeat)' models/.research/icefall/requirements.txt | sed 's/[ ;#].*//'); do
      uv pip install -q --python $V/asr/bin/python "$p" || echo "bỏ qua $p"; done; touch $V/asr/.deps; }
  python -c "import sherpa_onnx, soundfile" 2>/dev/null || python -m pip install -q sherpa-onnx soundfile
  .venv-asr/bin/python -c "import sherpa_onnx, soundfile" 2>/dev/null || uv pip install -q --python $V/asr/bin/python sherpa-onnx soundfile
  [ -s outputs/asr/gipformer_train/asr_outputs.jsonl ] || { [ "$(hf down asr_cache/gipformer_train/ outputs/asr/_hf)" = 1 ] &&
    mkdir -p outputs/asr/gipformer_train && cp outputs/asr/_hf/asr_cache/gipformer_train/* outputs/asr/gipformer_train/; } || return 1
  ( flock 9; [ -f outputs/asr_sft/asr_noval/train.jsonl ] || .venv-asr/bin/python scripts/data/prepare_gipformer_sft.py --output-dir outputs/asr_sft/asr_noval ) 9>$W/asrdata.lock
}

asrfold() {  # FOLD=<0..4>: ASR NOVAL (công thức s33) train trên 4 fold recording còn lại, nhận dạng recording fold này -> HF asr_xfit/f<k>
  local K=${FOLD:?} D=outputs/asr_sft/asr_noval_f${FOLD} M=models/gip_f${FOLD} C=outputs/asr/xf_${FOLD}
  asr_env || return 1
  python - outputs/asr_sft/asr_noval $D $K <<'PY' || return 1
import hashlib, json, shutil, sys
from pathlib import Path
src, dst, k = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
fold = lambda a: int(hashlib.sha1(a.encode()).hexdigest(), 16) % 5
dst.mkdir(parents=True, exist_ok=True); shutil.copy(src / "manifest.json", dst / "manifest.json")
for b in ("train", "dev"):
    rows = [r for r in map(json.loads, open(src / f"{b}.jsonl", encoding="utf-8")) if fold(r["audio"]) != k]
    open(dst / f"{b}.jsonl", "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    print(b, len(rows))
PY
  [ -f outputs/asr_sft/gip_f$K/best.pt ] || .venv-asr/bin/python scripts/train/train_gipformer.py --data-dir $D --output-dir outputs/asr_sft/gip_f$K     --physical-gpu 0 --epochs 3 --learning-rate 2e-5 --accum 4 --targets v3 --augment --seed 33     --hyp-cache outputs/asr/gipformer_train/asr_outputs.jsonl --eval-every 2000 --patience 99 --max-dev-audio 300 || return 1
  [ -f $M/encoder.onnx ] || .venv-asr/bin/python scripts/train/export_gipformer.py --best outputs/asr_sft/gip_f$K/best.pt --output-dir $M || return 1
  python - data/train+public_test/train/train.jsonl configs/splits/validation_ids.json $K $W/xf_ids_$K.json <<'PY' || return 1
import hashlib, json, sys
tr, vids, k, out = sys.argv[1], set(json.load(open(sys.argv[2]))), int(sys.argv[3]), sys.argv[4]
fold = lambda a: int(hashlib.sha1(a.encode()).hexdigest(), 16) % 5
ids = []
for it in map(json.loads, open(tr, encoding="utf-8")):
    auds = [it["audio"], *(t["audio"] for t in it["history"] if t.get("role") == "user" and "audio" in t)]
    if it["id"] not in vids and any(fold(a) == k for a in auds):
        ids.append(it["id"])
json.dump(ids, open(out, "w")); print("ids", len(ids))
PY
  rm -rf $C && python scripts/infer/asr_cache.py --split train --ids $W/xf_ids_$K.json --model-dir $M --output-dir $C --workers 8 | tail -2 || return 1
  python - $C/asr_outputs.jsonl $K <<'PY' || return 1
import hashlib, json, sys
p, k = sys.argv[1], int(sys.argv[2])
fold = lambda a: int(hashlib.sha1(a.encode()).hexdigest(), 16) % 5
rows = [r for r in map(json.loads, open(p, encoding="utf-8")) if fold(r["audio"]) == k]
open(p, "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)); print("fold rows", len(rows))
PY
  hf up $C asr_xfit/f$K && echo "ASRFOLD_DONE $K"
}

asrseed() {  # SEED=<n>: ASR công thức final nhưng KHÔNG audio val (bỏ --final --train-all), rồi cache transcript trên 200 câu val
  local S=${SEED:?} M=models/gip_s${SEED} C=outputs/asr/gip_s${SEED}_val w
  [ -z "${HOTW:-}" ] && [ -s $C/asr_outputs.jsonl ] && { hf up $C asr_val/gip_s$S; echo "ASRSEED_DONE $S"; return 0; }
  if [ ! -f $M/encoder.onnx ] && [ "$(hf down asr-seed/gip_s$S/ outputs/_hf)" = 1 ]; then mkdir -p $M; cp outputs/_hf/asr-seed/gip_s$S/* $M/; fi
  kit 1 && gip || return 1
  [ -x .venv-asr/bin/python ] || { sed -i "s#uv venv .venv-asr#uv venv $V/asr#; s#\.venv-asr/bin/python#$V/asr/bin/python#g" scripts/setup/setup_asr_env.sh
    bash scripts/setup/setup_asr_env.sh && ln -sfn $V/asr $R/.venv-asr; } || return 1
  [ -f $V/asr/.deps ] || { for p in urllib3 requests $(grep -vE '^\s*(#|$|-|torch|k2|kaldifeat)' models/.research/icefall/requirements.txt | sed 's/[ ;#].*//'); do
      uv pip install -q --python $V/asr/bin/python "$p" || echo "bỏ qua $p"; done; touch $V/asr/.deps; }
  python -c "import sherpa_onnx, soundfile" 2>/dev/null || python -m pip install -q sherpa-onnx soundfile
  .venv-asr/bin/python -c "import sherpa_onnx, soundfile" 2>/dev/null || uv pip install -q --python $V/asr/bin/python sherpa-onnx soundfile
  [ -s outputs/asr/gipformer_train/asr_outputs.jsonl ] || { [ "$(hf down asr_cache/gipformer_train/ outputs/asr/_hf)" = 1 ] &&
    mkdir -p outputs/asr/gipformer_train && cp outputs/asr/_hf/asr_cache/gipformer_train/* outputs/asr/gipformer_train/; } || return 1
  ( flock 9; [ -f outputs/asr_sft/asr_noval/train.jsonl ] || .venv-asr/bin/python scripts/data/prepare_gipformer_sft.py --output-dir outputs/asr_sft/asr_noval ) 9>$W/asrdata.lock || return 1
  [ -f outputs/asr_sft/gip_s$S/best.pt ] || .venv-asr/bin/python scripts/train/train_gipformer.py --data-dir outputs/asr_sft/asr_noval --output-dir outputs/asr_sft/gip_s$S \
    --physical-gpu 0 --epochs 3 --learning-rate 2e-5 --accum 4 --targets v3 --augment --seed $S \
    --hyp-cache outputs/asr/gipformer_train/asr_outputs.jsonl --eval-every 2000 --patience 99 --max-dev-audio 300 || return 1
  [ -f $M/encoder.onnx ] || { .venv-asr/bin/python scripts/train/export_gipformer.py --best outputs/asr_sft/gip_s$S/best.pt --output-dir $M && hf up $M asr-seed/gip_s$S; } || return 1
  if [ -n "${HOTW:-}" ]; then  # HOTW="0.5 1.0": giải mã lại val với hotword ngữ cảnh từng mẫu -> asr_val/gip_s<S>_hw<w>
    [ -f $M/bpe.vocab ] || { [ "$(hf down asr-gipformer/bpe.vocab outputs/_hf)" = 1 ] && cp outputs/_hf/asr-gipformer/bpe.vocab $M/; } || return 1
    for w in $HOTW; do rm -rf ${C}_hw$w  # w=0: giải mã thường bằng đúng model này (mốc so sánh cùng model)
      python scripts/infer/asr_cache.py --split train --ids configs/splits/validation_ids.json --model-dir $M --output-dir ${C}_hw$w --workers 8 \
        $([ "$w" = 0 ] || echo --context-hotwords --hotwords-score $w) | tail -2 || return 1
      hf up ${C}_hw$w asr_val/gip_s${S}_hw$w && echo "ASRSEED_HW_DONE $S $w"; done
    return 0; fi
  python scripts/infer/asr_cache.py --split train --ids configs/splits/validation_ids.json --model-dir $M --output-dir $C --workers 8 | tail -2 || return 1
  hf up $C asr_val/gip_s$S && echo "ASRSEED_DONE $S"
}

ens_cfg() {  # ENS="e1:E1 d1:E1D": bỏ phiếu từng bước adapter ghế p1 (LEAD, phá hoà) + các member; ghi vào configs/release.sh
  [ -n "${ENS:-}" ] || { export ENSEMBLE=""; return 0; }  # không ENS: 1 adapter (release.sh mặc định là ens5c4)
  local e="lifemate:E1P" ad="" m
  for m in $ENS; do M=${m%%:*} member || return 1
    cp -rL outputs/sft/q35_full_${m%%:*}/adapter outputs/release/lifemate-final/llm-lora-${m%%:*}
    e="$e,lifemate_${m%%:*}:${m#*:}"; ad="$ad \"lifemate_${m%%:*}=llm-lora-${m%%:*}\""; done
  printf 'ENSEMBLE="%s"\nLORA_ADAPTERS=("$LORA_NAME=$LORA_DIRNAME"%s)\nVLLM_LORA_FLAGS=(--enable-lora --max-lora-rank 32 --max-loras "${#LORA_ADAPTERS[@]}")\nAGENT_FLAGS+=(--ensemble "$ENSEMBLE")\n' "$e" "$ad" >> configs/release.sh
  tail -2 configs/release.sh
}

predict() {
  local NAME=${NAME:-p1full_asrfinal} A=${ASR_SRC:-models/gipformer-lm-final} O S=${SPLIT:-public_test}  # SPLIT=private_test: vòng 2
  train && { [ -n "${ASR_SRC:-}" ] || asr; } && kit 0 && qwen || return 1
  if [ $S = private_test ] && [ ! -s data/train+public_test/private_test/private_test.jsonl ]; then  # tải thẳng từ BTC, không qua HF
    curl -sfL -o /tmp/private_test.zip https://dl-challenge.zalo.ai/2026/lifemate_argfzdgert/private_test.zip &&
      python -c "import zipfile; zipfile.ZipFile('/tmp/private_test.zip').extractall('/tmp/pt')" || return 1
    local j=$(find /tmp/pt -name private_test.jsonl | head -1); [ -n "$j" ] || { echo "zip không có private_test.jsonl"; return 1; }
    rm -rf data/train+public_test/private_test && cp -r "$(dirname "$j")" data/train+public_test/private_test; fi
  # ASR_SRC=models/gip_final_<k>: thiếu thì tải HF asr-gipformer-<k> (sau train/base vì base có thể dựng lại $R)
  if [ -n "${ASR_SRC:-}" ] && [ ! -f $A/encoder.onnx ]; then local k=$(basename $A); k=${k#gip_final_}
    [ "$(hf down asr-gipformer-$k/ outputs/_hf)" = 1 ] && mkdir -p $A && find outputs/_hf/asr-gipformer-$k -maxdepth 1 -type f ! -name '*.pt' -exec cp {} $A/ \; || return 1; fi
  [ -f $A/encoder.onnx ] || { echo "thiếu ASR $A"; return 1; }
  venv infer uv pip install -q --python $V/infer/bin/python -e "$R[infer]" || return 1
  local L=${LEAD:-p1}  # LEAD=<member>: adapter phá hoà (ghế llm-lora-p1, prompt E1P) là member này thay cho p1
  [ $L = p1 ] || M=$L member || return 1
  rm -rf outputs/release/lifemate-final && mkdir -p outputs/release/lifemate-final
  cp -rL outputs/sft/q35_full_$L/adapter outputs/release/lifemate-final/llm-lora-p1 && cp -rL $A outputs/release/lifemate-final/asr-gipformer
  git checkout -q -- configs/release.sh
  ens_cfg || return 1
  pkill -f '[v]llm serve' || true
  export VLLM_USE_FLASHINFER_SAMPLER=0  # sampler FlashInfer cần build JIT, không chạy được trên molab
  GPU_MEM=${GPU_MEM:-0.5} bash scripts/infer/serve.sh > $W/lm_vllm.log 2>&1 & local vp=$!
  for _ in $(seq 180); do curl -sf 127.0.0.1:8000/health >/dev/null && break; kill -0 $vp 2>/dev/null || { tail -20 $W/lm_vllm.log; return 1; }; sleep 5; done
  O=outputs/pub_$NAME; rm -rf $O
  if [ -n "${HOTW:-}" ]; then local a=outputs/release/lifemate-final/asr-gipformer  # HOTW=<w>: hotword ngữ cảnh trong đường predict
    [ -f $a/bpe.vocab ] || { [ "$(hf down asr-gipformer/bpe.vocab outputs/_hf)" = 1 ] && cp outputs/_hf/asr-gipformer/bpe.vocab $a/; } || return 1
    export LIFEMATE_HOTWORDS_SCORE=$HOTW; fi
  bash scripts/infer/docker_local.sh $S $O; local rc=$?
  kill $vp 2>/dev/null
  [ $rc = 0 ] || return $rc
  (cd data/train+public_test/$S && python -m zaic_tools --split $S --root .. --validate $R/$O/submission.jsonl) || echo "validate lỗi môi trường, kiểm lại ở local"  # venv train có thể ghi đè, mất zaic_tools
  python -c "
import json,sys; ids=[json.loads(l)['id'] for l in open('$O/submission.jsonl',encoding='utf-8')]
n=sum(1 for _ in open('data/train+public_test/$S/$S.jsonl',encoding='utf-8'))
print('số dòng',len(ids),'/',n,'id trùng',len(ids)-len(set(ids))); assert len(ids)==n==len(set(ids))" || return 1
  hf up $O submissions/$NAME && echo "PREDICT_DONE $NAME"
}

asrfinal() {  # SEED=<n> [NOISE=1 NP NSNR]: ASR bản cuối (công thức final, có audio val) khác seed, rồi cache transcript public_test; SEED=0: ASR final hiện có
  local S=${SEED:?} M C K=s nz=""
  [ "${NOISE:-0}" = 1 ] && { K=r; nz="--noise-p ${NP:-0.6} --noise-snr ${NSNR:-3 25}"; }  # ens5nr: SEED=42 NOISE=1 -> gip_final_r42
  M=models/gip_final_$K$S; C=outputs/asr/gip_final_$K${S}_pub; [ "$S" = 0 ] && M=models/gipformer-lm-final
  [ -s $C/asr_outputs.jsonl ] && { hf up $C asr_pub/gip_final_$K$S; echo "ASRFINAL_DONE $K$S"; return 0; }
  kit 1 && gip || return 1
  [ -x .venv-asr/bin/python ] || { sed -i "s#uv venv .venv-asr#uv venv $V/asr#; s#\.venv-asr/bin/python#$V/asr/bin/python#g" scripts/setup/setup_asr_env.sh
    bash scripts/setup/setup_asr_env.sh && ln -sfn $V/asr $R/.venv-asr; } || return 1
  [ -f $V/asr/.deps ] || { for p in urllib3 requests $(grep -vE '^\s*(#|$|-|torch|k2|kaldifeat)' models/.research/icefall/requirements.txt | sed 's/[ ;#].*//'); do
      uv pip install -q --python $V/asr/bin/python "$p" || echo "bỏ qua $p"; done; touch $V/asr/.deps; }
  python -c "import sherpa_onnx, soundfile" 2>/dev/null || python -m pip install -q sherpa-onnx soundfile
  .venv-asr/bin/python -c "import sherpa_onnx, soundfile" 2>/dev/null || uv pip install -q --python $V/asr/bin/python sherpa-onnx soundfile
  if [ "$S" = 0 ]; then asr || return 1; else
    [ -s outputs/asr/gipformer_train/asr_outputs.jsonl ] || { [ "$(hf down asr_cache/gipformer_train/ outputs/asr/_hf)" = 1 ] &&
      mkdir -p outputs/asr/gipformer_train && cp outputs/asr/_hf/asr_cache/gipformer_train/* outputs/asr/gipformer_train/; } || return 1
    ( flock 9; [ -f outputs/asr_sft/asr_full/train.jsonl ] || .venv-asr/bin/python scripts/data/prepare_gipformer_sft.py --output-dir outputs/asr_sft/asr_full --final ) 9>$W/asrdata.lock || return 1
    [ -f outputs/asr_sft/gip_final_$K$S/best.pt ] || .venv-asr/bin/python scripts/train/train_gipformer.py --data-dir outputs/asr_sft/asr_full --output-dir outputs/asr_sft/gip_final_$K$S \
      --physical-gpu 0 --epochs 3 --learning-rate 2e-5 --train-all --accum 4 --targets v3 --augment --final --seed $S $nz \
      --hyp-cache outputs/asr/gipformer_train/asr_outputs.jsonl --eval-every 2000 --patience 99 --max-dev-audio 300 || return 1
    [ -f $M/encoder.onnx ] || .venv-asr/bin/python scripts/train/export_gipformer.py --best outputs/asr_sft/gip_final_$K$S/best.pt --output-dir $M || return 1
    hf up $M asr-gipformer-$K$S || return 1
  fi
  python scripts/infer/asr_cache.py --split public_test --model-dir $M --output-dir $C --workers 8 | tail -2 || return 1
  hf up $C asr_pub/gip_final_$K$S && echo "ASRFINAL_DONE $K$S"
}

vasr() {  # V-seen với transcript ASR có sẵn trên HF: ASRC=<tiền tố HF chứa asr_outputs.jsonl> VTAG=<tên> M=<lead> [ENS=...]
  local M=${M:?} T=${VTAG:?} C=${ASRC:?} r
  member && kit 0 && qwen && asr || return 1   # asr: chỉ cần thư mục ONNX tồn tại cho cờ --asr-dir; transcript lấy từ cache
  [ -f data/train+public_test/VERSION ] || echo "release: v3.2.0" > data/train+public_test/VERSION
  venv infer uv pip install -q --python $V/infer/bin/python -e "$R[infer]" || return 1
  [ "$(hf down $C/ outputs/_hf)" = 1 ] || return 1
  rm -rf outputs/asr/vasr_$T && mkdir -p outputs/asr/vasr_$T && cp outputs/_hf/$C/asr_outputs.jsonl outputs/asr/vasr_$T/
  python - outputs/asr/vasr_$T/asr_outputs.jsonl "$(realpath models/gipformer-lm-final)" <<'PY'
import json, sys  # cli đòi trường model == --asr-dir; transcript vẫn là của ASR nguồn
p, m = sys.argv[1:]
rows = [{**json.loads(l), "model": m} for l in open(p, encoding="utf-8") if l.strip()]
open(p, "w", encoding="utf-8").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
PY
  rm -rf outputs/release/lifemate-final && mkdir -p outputs/release/lifemate-final
  cp -rL outputs/sft/q35_full_$M/adapter outputs/release/lifemate-final/llm-lora-p1
  git checkout -q -- configs/release.sh
  ens_cfg || return 1
  pkill -f '[v]llm serve' || true
  export VLLM_USE_FLASHINFER_SAMPLER=0
  GPU_MEM=${GPU_MEM:-0.5} bash scripts/infer/serve.sh > $W/lm_vllm_vasr.log 2>&1 & local vp=$!
  for _ in $(seq 180); do curl -sf 127.0.0.1:8000/health >/dev/null && break; kill -0 $vp 2>/dev/null || { tail -20 $W/lm_vllm_vasr.log; return 1; }; sleep 5; done
  rm -rf outputs/runs/vsa_${T}_s*
  SPLIT=train CACHE=$R/outputs/asr/vasr_$T/asr_outputs.jsonl ASR_DIR=$R/models/gipformer-lm-final \
    bash scripts/infer/run_shards.sh vsa_$T configs/splits/validation_ids.json 4 asr sft >/dev/null
  r=$($R/.venv/bin/python colab/vnew_score.py data/train+public_test $R outputs/runs/vsa_$T | tr '\n' ' ')
  kill $vp 2>/dev/null
  tar czf $W/vsa_$T.tgz outputs/runs/vsa_${T}_s* && hf up $W/vsa_$T.tgz vasr_runs/vsa_$T.tgz  # kết quả theo mẫu (vòng 6)
  echo "VASR $T $r"; echo "VASR $T $r" >> $W/val_results.txt; hf up $W/val_results.txt val/val_results_vasr_$T.txt
}

val() {  # M=<member> ở ghế p1: V-seen = 200 câu val transcript chuẩn; V-new = c4 holdout (gold, asr). In dòng "VAL ..."
  # ENS=...: đo cả ensemble (M làm LEAD), chỉ V-new (V-seen đã lẫn vào train của member cũ); VTAG = tên lần đo
  local M=${M:?} r="" T=${VTAG:-$M}
  member && kit 0 && qwen || return 1
  [ -f data/train+public_test/VERSION ] || echo "release: v3.2.0" > data/train+public_test/VERSION  # cli ghi VERSION vào run_config; tar kit không có
  venv infer uv pip install -q --python $V/infer/bin/python -e "$R[infer]" || return 1
  local VN=${VNEW:-vnew}  # VNEW=vnew2: holdout c4 thế hệ 2 (c5)
  for f in ${VN}_gold.tar ${VN}_asr.tar; do [ "$(hf down extra/$f outputs/_hf)" = 1 ] || return 1; done
  rm -rf $W/vnew && mkdir -p $W/vnew && for v in gold asr; do mkdir -p $W/vnew/$v && tar -xf outputs/_hf/extra/${VN}_$v.tar -C $W/vnew/$v; done
  rm -rf outputs/release/lifemate-final && mkdir -p outputs/release/lifemate-final
  cp -rL outputs/sft/q35_full_$M/adapter outputs/release/lifemate-final/llm-lora-p1
  git checkout -q -- configs/release.sh
  ens_cfg || return 1
  pkill -f '[v]llm serve' || true
  export VLLM_USE_FLASHINFER_SAMPLER=0
  GPU_MEM=${GPU_MEM:-0.5} bash scripts/infer/serve.sh > $W/lm_vllm_val.log 2>&1 & local vp=$!
  for _ in $(seq 180); do curl -sf 127.0.0.1:8000/health >/dev/null && break; kill -0 $vp 2>/dev/null || { tail -20 $W/lm_vllm_val.log; return 1; }; sleep 5; done
  rm -rf outputs/runs/vs_${T}_s* outputs/runs/vn_${T}_*
  if [ -z "${ENS:-}" ] || [ "${VSEEN:-0}" = 1 ]; then  # VSEEN=1: chỉ khi mọi member đều NOVAL
    SPLIT=train bash scripts/infer/run_shards.sh vs_$T configs/splits/validation_ids.json 4 oracle sft >/dev/null
    r=$($R/.venv/bin/python colab/vnew_score.py data/train+public_test $R outputs/runs/vs_$T | tr '\n' ' ')
  fi
  for v in gold asr; do
    python -c "import json;json.dump([json.loads(l)['id'] for l in open('$W/vnew/$v/train/train.jsonl',encoding='utf-8')],open('$W/vnew/ids_$v.json','w'))"
    SPLIT=train EXTRA="--data-root $W/vnew/$v" bash scripts/infer/run_shards.sh vn_${T}_$v $W/vnew/ids_$v.json 4 oracle sft >/dev/null
    r="$r | $($R/.venv/bin/python colab/vnew_score.py $W/vnew/$v $R outputs/runs/vn_${T}_$v | tr '\n' ' ')"
  done
  kill $vp 2>/dev/null
  echo "VAL $T $r"; echo "VAL $T $r" >> $W/val_results.txt; hf up $W/val_results.txt val/val_results_$T.txt
}

base || exit 1
for s in "$@"; do echo "=== $s $(date +%H:%M)"; $s; echo "STEP $s rc=$?"; done
echo P1_REPRO_END
