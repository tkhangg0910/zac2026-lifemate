#!/bin/bash
# c5: final -> kiểm tar -> đổi sang E1P/E1D/E1 (tr = không holdout, all = cả holdout) -> đẩy HF private (chỉ thêm, không xoá).
#   bash finetune/data/distill/c5/build_upload.sh [noup]
set -eo pipefail
G=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)  # datagen/
REPO=$(cd "$G/.." && pwd); Z=$G; C=$G/finetune/data/distill/c5; O=$(cygpath -m $C/out 2>/dev/null || echo $C/out)
cd $Z
export PYTHONIOENCODING=utf-8 ZAIC_DATA_ROOT=$C/root ZAIC_SPLIT=public_test
python -X utf8 $C/c5_final.py > $C/final.log
S=${TMPDIR:-/tmp}/vt
bash $C/verify_tar.sh $S | tee $C/verify.log
[ "$(grep -c 'score=100.00' $C/verify.log)" = 2 ] || { echo "tar KHÔNG qua"; exit 1; }
for o in E1P E1D E1; do l=$(echo $o | tr A-Z a-z)
  for p in tr:train all:all; do
    ORCH=$o python -X utf8 $REPO/colab/distill_e1p.py $REPO ${ZAIC_TRAIN_ROOT:-$REPO/data/train+public_test} \
      ${ASR_OUT:?đặt ASR_OUT=asr_outputs.jsonl của Gipformer trên TRAIN} $O/c5${p%%:*}_$l.jsonl $O/c5_${p##*:}.jsonl::$O/c5_${p##*:}_asr.jsonl | tee -a $C/e1p.log
  done
done
wc -l $O/c5tr_*.jsonl $O/c5all_*.jsonl
[ "${1:-}" = noup ] && exit 0
set -a; . "${ENV_FILE:-$REPO/.env}"; set +a  # HF_TOKEN
O=$O python -X utf8 - <<'EOF'
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
R = "tkhangg0910/lifemate-p1-repro"
assert api.repo_info(R).private, "repo không private"
O = os.environ["O"]
fs = ["vnew2_gold.tar", "vnew2_asr.tar"] + [f"c5{p}_{o}.jsonl" for p in ("tr", "all") for o in ("e1p", "e1d", "e1")]
for f in fs:
    api.upload_file(path_or_fileobj=os.path.join(O, f), path_in_repo=f"extra/{f}", repo_id=R, commit_message=f"c5 gen2: {f}")
    print("up", f)
have = set(api.list_repo_files(R))
print("missing:", [f for f in fs if f"extra/{f}" not in have])
EOF
