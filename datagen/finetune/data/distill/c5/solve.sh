#!/bin/bash
# c5: DeepSeek giải req_<tag>.jsonl 2 lần song song (t=0 seed 1234; t=0.6 seed 4321) bằng harness baseline, như gen-1.
#   bash finetune/data/distill/c5/solve.sh <tag> [train]     # train: env TRAIN thật (phần d)
# Phần b được nối chỉ dẫn tra lại / hỏi lại vào system prompt lúc giải (--hints, không vào data).
set -e
G=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)  # datagen/
REPO=$(cd "$G/.." && pwd); Z=$G; C=$G/finetune/data/distill/c5; T=$1
set -a; . "${ENV_FILE:-$REPO/.env}"; set +a  # LLM_API_KEY
export PYTHONIOENCODING=utf-8 PROGRESS=0
if [ "${2:-}" = train ]; then export ZAIC_DATA_ROOT=${ZAIC_TRAIN_ROOT:-$REPO/data/train+public_test} ZAIC_SPLIT=train
else export ZAIC_DATA_ROOT=$C/root ZAIC_SPLIT=public_test; fi
cd $C && python -X utf8 -c "
import json,sys; sys.path.insert(0,'.')
from c5_gen import HINT_B
h={r['id']:HINT_B for r in map(json.loads,open('req_$T.jsonl',encoding='utf-8')) if r['distill'].get('part')=='b'}
json.dump(h,open('hints_$T.json','w',encoding='utf-8'),ensure_ascii=False); print('hints',len(h))"
cd $Z/baseline
S=$Z/finetune/external/distill_solve.py
${PY:-python} -X utf8 $S --config configs/deepseek.yaml --inp $C/req_$T.jsonl --out $C/$T/r1/out.jsonl --workers ${W:-6} --budget 30 --hints $C/hints_$T.json > $C/${T}_r1.log 2>&1 &
if [ "${ONE:-}" != 1 ]; then
${PY:-python} -X utf8 $S --config configs/deepseek.yaml --inp $C/req_$T.jsonl --out $C/$T/r2/out.jsonl --workers ${W:-6} --budget 30 --hints $C/hints_$T.json --temperature 0.6 --seed 4321 > $C/${T}_r2.log 2>&1 &
fi
wait
tail -1 $C/${T}_r1.log; tail -1 $C/${T}_r2.log 2>/dev/null || true
