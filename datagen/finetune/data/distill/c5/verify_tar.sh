#!/bin/bash
# Kiểm vnew2_*.tar đầu cuối: giải nén vào thư mục mới, dựng run giả = gold (state_hash từ replay của c5_final), chấm bằng
# colab/vnew_score.py y như p1_repro.sh. Phải ra score=100.00, state_match=n/n.
#   bash finetune/data/distill/c5/verify_tar.sh <thư mục tạm>
set -e
G=$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd)  # datagen/
REPO=$(cd "$G/.." && pwd); Z=$G; C=$G/finetune/data/distill/c5; W=$(cygpath -m "$1" 2>/dev/null || echo "$1")
export PYTHONIOENCODING=utf-8
for v in gold asr; do
  rm -rf $W/$v && mkdir -p $W/$v/runs $W/$v/root && tar -xf $C/out/vnew2_$v.tar -C $W/$v/root
  python -X utf8 -c "
import json,os
os.makedirs('$W/$v/runs/fake',exist_ok=True)
with open('$W/$v/runs/fake/predictions.jsonl','w',encoding='utf-8') as f:
    for l in open('$W/$v/root/train/train.jsonl',encoding='utf-8'):
        x=json.loads(l); f.write(json.dumps({'id':x['id'],'tool_calls':x['label']['tool_calls'],'state_hash':x['distill']['state_hash'],'status':'ok'})+'\n')"
  (cd $W/$v && python -X utf8 -I $REPO/colab/vnew_score.py $W/$v/root $REPO $W/$v/runs/fake)
done
