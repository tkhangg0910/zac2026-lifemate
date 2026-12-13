# datagen: sinh data tổng hợp cho các adapter

Code sinh 3 nhóm data mà các adapter trong bản final dùng. Thư mục giữ nguyên bố cục lúc làm, nên các import tương đối vẫn chạy:
`finetune/` chứa script sinh data, `baseline/` chứa harness gọi LLM teacher trên ToolEnv.
Repo **không** kèm data BTC và data đã sinh. Data đã sinh nằm trên HF private `tkhangg0910/lifemate-p1-repro`, thư mục `extra/`.

| Nhóm | Thư mục | Dùng cho adapter | File trên HF |
|---|---|---|---|
| distill + askread | `finetune/external/` | `dx` | `extra/dx_distill.jsonl` (2420 dòng) |
| c4: 11 app chỉ có ở public | `finetune/data/distill/c4/` | `cx`, `cx2`, `cx3` | `extra/c4all_{e1p,e1d}.jsonl` |
| c5: c4 thế hệ 2 + tự sửa lời | `finetune/data/distill/c5/` | `cz`, `cz2`, `cz3` | `extra/c5all_{e1p,e1d,e1}.jsonl`, `extra/vnew2_*.tar` |

Teacher là DeepSeek V4.1 Flash qua API kiểu OpenAI, cấu hình ở `baseline/configs/deepseek.yaml`. Key đặt trong `.env` ở gốc repo, biến `LLM_API_KEY`.

## Chuẩn bị

```bash
# data BTC ở <repo>/data/train+public_test/{train,public_test}, hoặc đặt ZAIC_TRAIN_ROOT
cd datagen/baseline && pip install -r requirements.txt
ZAIC_DATA_ROOT=../../data/train+public_test python scripts/make_dev_split.py   # -> baseline/splits/{train_sft,dev_seen,dev_unseen}.jsonl, unseen_apps.json
```

Luật dữ liệu đã giữ suốt cuộc thi:
- Ví dụ đưa cho teacher chỉ lấy từ TRAIN, bỏ 200 câu val trong `configs/splits/validation_ids.json`.
- c4 và c5 chỉ đọc **catalog** của public, tức danh sách tool. Không đọc mẫu, state hay audio của public.
- c4 và c5 cần một thư mục giả `root/public_test/` gồm `public_test_tools_catalog.json` và gói `zaic_tools`, chép từ kit BTC.

## Quy trình chung

Mọi nhóm đều đi theo cùng một vòng:
1. **Sinh đề:** dựng env, tức state các app, rồi cho DeepSeek viết câu người dùng.
2. **Giải 2 lần:** DeepSeek giải trên ToolEnv. Lần 1 dùng t=0 seed 1234, lần 2 dùng t=0.6 seed 4321.
3. **Lọc máy:** mọi call phải chạy ok. Hai lần giải phải ra cùng state hash. Có giám khảo LLM chấm thêm.
4. **QC:** Claude đọc mẫu, sửa hoặc bỏ. File `qc_fixes.json` hoặc `qc_decisions.json`.
5. **Replay:** chạy lại mọi mẫu 2 lần. Lệch hash thì bỏ.
6. **Đổi prompt:** `colab/distill_e1p.py` đổi sang E1P, E1D hoặc E1. Mỗi mẫu tạo 2 bản, transcript chuẩn và kiểu ASR.

## distill + askread → `dx`

Chạy trong `finetune/`. Chi tiết ở `finetune/reports/DISTILL_PLAN.md`.
```bash
python -X utf8 external/distill_gen.py --tag full              # đề mới bám khung mẫu train_sft
(cd ../baseline && python -X utf8 ../finetune/external/distill_solve.py --config configs/deepseek.yaml ...)   # giải 2 lần
python -X utf8 external/distill_filter.py --tag full --r1 ... --r2 ... --balance 1000
python -X utf8 external/distill_askread.py gen | build | final # mẫu hỏi lại khi thiếu tham số, mẫu đọc trước khi ghi
python -X utf8 external/asr_style.py ...                       # thêm bản kiểu ASR
```

## c4 → `cx*`

Chạy ở gốc `datagen/`, với `ZAIC_DATA_ROOT=finetune/data/distill/c4/root ZAIC_SPLIT=public_test`.
```bash
python -X utf8 finetune/data/distill/c4/make_env.py --n 1400   # env cho 11 app mới
python -X utf8 finetune/data/distill/c4/c4_gen.py --tag a       # lượt đơn; --tag b --followup ... cho lượt 2
#   giải 2 lần bằng distill_solve.py, lọc bằng distill_filter.py
python -X utf8 finetune/data/distill/c4/qc_fix.py distill_p.jsonl distill_a.jsonl distill_b.jsonl
python -X utf8 finetune/data/distill/c4/c4_final.py distill_p.jsonl distill_a.jsonl distill_b.jsonl   # -> c4_qc.jsonl
```

## c5 → `cz*`

c5 là c4 thế hệ 2, thêm 4 dạng mẫu:
- **(a)** dạng bài giống TRAIN.
- **(b)** tìm kiếm trước rồi mới ghi.
- **(c)** tên thực thể bị ASR làm hỏng.
- **(d)** câu TRAIN có chèn chỗ người dùng tự sửa lời.

Holdout V-new2 tách theo env: lấy env có `sha1 % 9 == 0`.
```bash
python -X utf8 finetune/data/distill/c5/c5_env.py --n 1150
python -X utf8 finetune/data/distill/c5/c5_gen.py --tag a      # rồi --tag b --followup distill_a.jsonl, --tag c
python -X utf8 finetune/data/distill/c5/c5_rewrite.py selfcorr --n 460                         # (d)
python -X utf8 finetune/data/distill/c5/c5_rewrite.py noisy distill_a.jsonl distill_b.jsonl --n 420   # (c)
bash finetune/data/distill/c5/solve.sh <tag> [train]          # giải 2 lần song song
python -X utf8 finetune/data/distill/c5/c5_check.py d|n        # (c)(d): phải ra đúng hash gold bản gốc
ASR_OUT=<asr_outputs.jsonl> bash finetune/data/distill/c5/build_upload.sh [noup]   # final, kiểm tar, đổi prompt, đẩy HF
```

## Biến môi trường

| Biến | Ý nghĩa | Mặc định |
|---|---|---|
| `ZAIC_TRAIN_ROOT` | kit BTC có `train/` | `<repo>/data/train+public_test` |
| `ZAIC_DATA_ROOT`, `ZAIC_SPLIT` | root và split mà harness mở ToolEnv | phải tự đặt |
| `ENV_FILE` | file chứa `LLM_API_KEY`, `HF_TOKEN` | `<repo>/.env` |
| `PY` | python có cài harness baseline | `python` |
| `ASR_OUT` | transcript Gipformer trên TRAIN, để tạo bản kiểu ASR | phải tự đặt |

Các script này chỉ mới được chạy trên máy dev Windows + Git Bash, theo bố cục thư mục cũ.
Sau khi chuyển sang repo này, đường dẫn đã được sửa, nhưng **chưa chạy lại từ đầu**.
