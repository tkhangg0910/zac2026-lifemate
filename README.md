# ZAC 2026 LifeMate: solution final ens5zr

Zalo AI Challenge 2026, Track 1 (LifeMate). Đầu vào: yêu cầu nói tiếng Việt (audio) + ngữ cảnh (hồ sơ, lịch sử, app đã cài).
Đầu ra: chuỗi tool call chạy trên ToolEnv mô phỏng của mẫu. Chấm: state hash là cổng, rồi F1 của call.

Repo gom trọn solution final của team: inference, Docker đã nộp, train ASR, train 5 adapter, sinh data tổng hợp và nhật ký thí nghiệm.
Code gốc: [Datyth/ZaloAI-Challenge-lifemate](https://github.com/Datyth/ZaloAI-Challenge-lifemate) @ `6ef76e0` (MIT, xem `LICENSE`),
cộng các bản vá của team, liệt kê ở mục 8. Repo không chứa data BTC, trọng số hay token.

## Kết quả cuối

| Vòng | Bản | Điểm |
|---|---|---|
| Public | ens5zr, nộp 15/11 | 70.03 |
| Public | ens5zr chạy lại đúng cấu hình, 16/11 | **70.15**, cao nhất |
| Docker | ens5zr, nộp 16/11 | MD5 `ef230d9a8d374c9c9ed7150333bd5286` |
| Private | ens5zr trên private_test 625 mẫu, nộp 20/11 | **59.22** |

Lịch sử mọi lượt nộp: `docs/SUBMISSIONS.md`. Hướng đã thử: `docs/DIRECTIONS.md`. Bài học sau cuộc thi: `docs/COMPETITION_LESSONS.md`.

## 1. Hệ thống

```
audio --(Gipformer 68M RNN-T fine-tune, sherpa-onnx, CPU)--> transcript (viết thường)
      --> agent loop trên ToolEnv duy nhất của mẫu (tối đa 10 lượt, retry cap 2, không lặp call giống hệt, deadline 27 s)
          mỗi lượt: 5 LoRA cùng đề xuất -> bỏ phiếu từng bước (luật flat) -> chạy call thắng
      --> submission.jsonl (id, tool_calls, state_hash, time)
```

### Cấu hình ens5zr (chính xác như file đã nộp)

| Thành phần | Giá trị |
|---|---|
| LLM gốc | Qwen3.5-4B (`Qwen/Qwen3.5-4B` rev `851bf6e8`), vLLM 0.32.0, `--language-model-only`, non-thinking, greedy (temperature 0, seed 42), **max_tokens 640**, context 16k |
| LoRA | r16, 2 epoch, lr 1e-4, bf16, trọng số chữ tự do 0.3 (`--fuzzy-weight 0.3`) |
| Bỏ phiếu | từng bước, luật `flat` (so nguyên chuỗi tool + tham số; hoà → ghế đứng trước). `LIFEMATE_VOTE` không đặt |
| Ghế 1 (LEAD, phá hoà) | `cz`, prompt E1P (thư mục `llm-lora-p1`) |
| Ghế 2-5 | `cz2:E1P`, `cz3:E1D`, `e1:E1`, `dx:E1P` |
| ASR | Gipformer final **train có nhiễu** `gip_final_r42` (seed 42, nhiễu p 0.6, SNR 3-25 dB, vang 0.2), **hotword TẮT** |
| Cấu hình | `configs/release.sh` (Docker và chạy local cùng đọc file này) |

ASR r42 trên HF `asr-gipformer-r42` là bản train lại 15/11, đúng bản đã dùng cho 70.03 (bản r42 của ens5nr 68.40 bị mất, chưa lên HF).
`get_weights.sh` tải nó về thư mục `asr-gipformer` của release.

Công thức từng adapter:

| Adapter | Data | Prompt | Seed |
|---|---|---|---|
| `cz`, `cz2`, `cz3` | = data của `cx`, `cx2`, `cx3` + `c5all_e1p.jsonl` (cz, cz2) / `c5all_e1d.jsonl` (cz3): c4 thế hệ 2, 1399 mẫu app public-only + 347 mẫu tự sửa lời. Data có sẵn ở HF `data_full_cz*` | như cx* | 3407 / 4242 / 777 |
| `cn`, `cn2`, `cn3` | = `cx`, `cx2`, `cx3` + dòng ghi chú `Tính: <phép tính> = <giá trị>` trước call ghi (DeepSeek, 493 mẫu TRAIN, `colab/notes_gen.py` + `colab/add_notes.py`; 200 câu val không có ghi chú). Data có sẵn ở HF `data_full_cn*` | như cx* | như cx* |
| `cx` | data p1 (toàn TRAIN + 200 val, 2 bản transcript chuẩn / Gipformer gốc, recovery ×2) + `c4all_e1p.jsonl` | E1P | 3407 |
| `cx2` | data `dx` + `c4all_e1p.jsonl` | E1P | 4242 |
| `cx3` | data `d1` (E1D + recovery) + `c4all_e1d.jsonl` | E1D | 777 |
| `e1` | data p1 dựng bằng prompt E1 (vòng 12/11) | E1 | `ORCH=E1 REC=0 SEED=1234` (adapter có sẵn `llm-lora-e1`) |
| `dx` | data p1 + 2420 dòng distill / askread của team, đổi sang E1P bằng `colab/distill_e1p.py` | E1P | `ORCH=E1P SEED=2026` + `extra/dx_distill.jsonl` (2420 dòng; adapter có sẵn `llm-lora-dx`) |

`c4all_*` = 993 mẫu tổng hợp cho **11 app chỉ có ở public** (sinh từ catalog public + simulator, không dùng mẫu / env public), mỗi
mẫu 2 bản (gold, kiểu ASR). Tham số: Qwen3.5-4B phần ngôn ngữ 4.66B + 0.032B mỗi LoRA r16; 5 adapter = **4.82B** (< 5B cho LLM); + ASR 0.068B.

### Kết quả

| Bản | Public | Ghi chú |
|---|---|---|
| p1 (1 adapter, tái lập Datyth) | 60.62 | |
| ens3 (p1 + e1 + dx) | 63.07 | |
| ens5 (+ d1 + dx2) | 64.70 | |
| ens5c4 (cx, cx2, cx3, e1, dx) | 67.23 | 3/5 ghế biết c4; molab TB 3.49 s, max 9.14 s / mẫu |
| ens7 (7 ghế) | 66.91 | không hơn, xem docs/DIRECTIONS.md |
| ens5n (cx* → cn*, max_tokens 640) | 67.65 | ghi chú `Tính:`; TB 3.68 s, max 12.69 s |
| ens5nr (ens5n + ASR r42) | 68.40 | ASR train nhiễu; TB 3.69 s, max 8.59 s |
| **ens5zr** (3 ghế cz = cx + c5, e1, dx, ASR r42) | **70.03** | TB 3.55 s, max 9.34 s; 634 dòng, rỗng 39, hỏi lại 15.0% |

Chạy lại không trùng từng bit (vLLM greedy vẫn lệch theo batch / prefix cache): ensemble lệch khoảng ±0.3, một member khoảng ±2 trên 200 câu val.

## 2. Lấy trọng số

Trọng số nằm ở repo HF **private** `tkhangg0910/lifemate-p1-repro` (thư mục `llm-lora-cn`, `llm-lora-cn2`, `llm-lora-cn3`,
`llm-lora-e1`, `llm-lora-dx`, `asr-gipformer`; bản cũ `llm-lora-cx*` vẫn còn; data SFT ở `extra/*.jsonl` và `data_full_{vc,vn,cx*,cn*}/`; data của member khác đã xoá để tiết kiệm chỗ, dựng lại bằng lệnh dưới). Cần quyền đọc: **hỏi chủ repo**
thêm tài khoản HF của bạn, rồi tạo token đọc của chính bạn.

```bash
pip install huggingface_hub
export HF_TOKEN=<token của bạn>          # không ghi token vào file nào trong repo
bash scripts/get_weights.sh              # -> outputs/release/lifemate-final/*, models/qwen3.5-4b
```

Data BTC (kit `train+public_test`) tự tải theo luật cuộc thi, đặt ở `data/train+public_test/{train,public_test}`.

## 3. Chạy predict

### Local (Linux + 1 GPU ≥ 24 GB)

```bash
uv venv .venv --python 3.12 && uv pip install --python .venv/bin/python -e ".[infer]"
GPU_MEM=0.85 bash scripts/infer/serve.sh                      # terminal 1: vLLM + 5 adapter của configs/release.sh
bash scripts/infer/docker_local.sh public_test outputs/pub_ens5zr   # terminal 2: đúng đường chạy của Docker
.venv/bin/python scripts/infer/compare_submissions.py outputs/pub_ens5zr/submission.jsonl <file khác>   # so 2 file
```

Một adapter (để đo một member): `ENSEMBLE="" bash scripts/infer/serve.sh` và `ENSEMBLE="" bash scripts/infer/docker_local.sh ...`.

### molab / Colab (script `colab/p1_repro.sh`)

Script tự tải những gì đã có trên HF (adapter, data, cache ASR), thiếu mới dựng / train; mọi bước chạy lại được. Chạy trong repo:

```bash
export HF_TOKEN=... W=/marimo            # W = thư mục làm việc (molab: /marimo)
SEED=42 NOISE=1 bash colab/p1_repro.sh asrfinal          # ASR r42 (bỏ qua nếu đã có models/gip_final_r42)
ASR_SRC=models/gip_final_r42 LEAD=cz ENS='cz2:E1P cz3:E1D e1:E1 dx:E1P' NAME=ens5zr bash colab/p1_repro.sh predict
```

Chạy trên private_test: thêm `SPLIT=private_test`. Script tự tải zip từ link BTC, link này có thể đã hết hạn.

`predict` dựng `outputs/release/lifemate-final`, ghi ENS vào `configs/release.sh` (rồi `git checkout` lại ở lần sau), chạy vLLM +
`docker_local.sh` trên public_test, kiểm đủ số dòng của split / 0 trùng, đẩy `submissions/<NAME>` lên HF (cần quyền ghi; chỉ đọc thì lấy file
ở `outputs/pub_<NAME>/`).

## 4. Docker (nộp private test)

Máy chấm: A30 24 GB, giới hạn **30 s / mẫu** (gồm ASR), LLM < 5B (ens5zr: 4.82B). Cần Linux + Docker + NVIDIA runtime.

```bash
HF_TOKEN=... bash scripts/get_weights.sh
TEAM=<team> bash docker/build.sh build    # image zac2026_lifemate_<team>:v1 (kiểm đủ 5 adapter + ASR + base)
TEAM=<team> bash docker/build.sh test     # chạy /code/predict.sh trên public_test, --network none -> result_docker/
TEAM=<team> bash docker/build.sh export   # zac2026_<team>.tar.gz + .md5
```

Trong image: `/code/predict.sh` → `flags.sh` → `configs/release.sh`. Deadline mỗi mẫu 27 s (`LIFEMATE_DEADLINE`), vLLM
`--gpu-memory-utilization 0.85 --max-num-seqs 8`. **Chưa ai đo trên A30 thật**: khi build xong phải chạy `test` và xem
thời gian TB / max trong log (molab: TB 3.49 s, max 9.14 s).

## 5. Train từng member

Tất cả qua `colab/p1_repro.sh` (bản thường chỉ cần `M`; data có sẵn trên HF `data_full_<M>/` thì dùng lại đúng data đó):

```bash
bash colab/p1_repro.sh data train                     # p1: data E1P toàn TRAIN + recovery ×2, LoRA 2 epoch
bash colab/p1_repro.sh asr                            # Gipformer final: 3 epoch, lr 2e-5, nhãn số v3, augment, mọi audio TRAIN
M=cx  ORCH=E1P REC=1 SEED=3407 EXTRA=c4all_e1p.jsonl bash colab/p1_repro.sh member
M=cx2 BASE=dx  SEED=4242 EXTRA=c4all_e1p.jsonl       bash colab/p1_repro.sh member
M=cx3 BASE=d1  SEED=777  EXTRA=c4all_e1d.jsonl       bash colab/p1_repro.sh member
M=e1 ORCH=E1 REC=0 SEED=1234 bash colab/p1_repro.sh member
M=dx ORCH=E1P SEED=2026 EXTRA=dx_distill.jsonl bash colab/p1_repro.sh member
M=d1 ORCH=E1D REC=1 SEED=777 bash colab/p1_repro.sh member   # chỉ cần làm BASE cho cx3
M=cz  BASE=cx  EXTRA=c5all_e1p.jsonl SEED=3407 bash colab/p1_repro.sh member   # ens5zr: dùng lại data_full_cz* trên HF
M=cz2 BASE=cx2 EXTRA=c5all_e1p.jsonl SEED=4242 bash colab/p1_repro.sh member
M=cz3 BASE=cx3 EXTRA=c5all_e1d.jsonl SEED=777  bash colab/p1_repro.sh member
M=cn  ORCH=E1P REC=1 SEED=3407 bash colab/p1_repro.sh member   # cn*: dùng lại data_full_cn* trên HF (= cx* + ghi chú Tính:)
M=cn2 SEED=4242 bash colab/p1_repro.sh member
M=cn3 ORCH=E1D SEED=777 bash colab/p1_repro.sh member
SEED=42 NOISE=1 bash colab/p1_repro.sh asrfinal              # ASR final train nhiễu (cần scripts/train/noise_bench.py)
```

Dựng lại ghi chú `Tính:` từ đầu (chỉ gửi mẫu TRAIN không thuộc val lên DeepSeek, `LLM_API_KEY` trong env):
`colab/calc_label.py` gắn nhãn mẫu cần tính, `colab/notes_gen.py` sinh ghi chú, `colab/add_notes.py <train nguồn> <notes> <train đích>`.

Biến của `member`: `ORCH` (E1 / E1D / E1P), `REC=0|1` (recovery ×2), `SEED`, `NOVAL=1` (bỏ 200 câu val để đo sạch),
`BASE=<member>` (lấy data của member đó), `EXTRA="<file trong HF extra/> ..."` (nối thêm). Checkpoint backup lên HF `ckpt_<M>/`
mỗi 4 phút; sandbox chết thì chạy lại đúng lệnh là train tiếp. Một member ~1.3-3.5 giờ trên GPU molab (RTX Pro 6000).
Đổi data c4 sang prompt khác: `ORCH=E1D python -X utf8 colab/distill_e1p.py <repo> <data/train+public_test> <asr_outputs.jsonl> <out> <gold.jsonl::asr.jsonl>`.

## 6. Giao thức validation

Mọi adapter bản cuối đã thấy 200 câu val, nên **đo trên member NOVAL** (train với `NOVAL=1`, không thấy val, không thấy c4-holdout):

- **V-seen**: 200 câu val Datyth (`configs/splits/validation_ids.json`). Transcript chuẩn (`val`) hoặc transcript ASR từ ASR chưa
  thấy audio val (`vasr`, cache HF `asr_val/gip_s11|s22|s33`). Lợi ích của ensemble chỉ hiện trên đầu vào ASR → dùng `vasr` × 3 seed.
- **V-new**: c4-holdout 116 mẫu (11 app public-only, bản gold và asr; HF `extra/vnew_*.tar`), chấm bằng `colab/vnew_score.py`.
- Chấm: `analysis/score.py` (hash là cổng rồi F1), in thêm tỷ lệ hỏi lại (gold 12.0% V-seen, 8.6% V-new).
- Theo mẫu: `colab/g6_persample.py` (tốt lên / xấu đi / ròng giữa 2 cấu hình, trên điểm TB nhiều lần chạy).
- Bàn thử chuẩn (T5, tương ứng ens5c4): `M=vc ENS='vd:E1P vg:E1D vb:E1P vh:E1P'`.

```bash
VSEEN=1 VTAG=T5a M=vc ENS='vd:E1P vg:E1D vb:E1P vh:E1P' bash colab/p1_repro.sh val
for S in 11 22 33; do ASRC=asr_val/gip_s$S VTAG=T5_s$S M=vc ENS='vd:E1P vg:E1D vb:E1P vh:E1P' bash colab/p1_repro.sh vasr; done
```

Ghi ngưỡng cổng TRƯỚC khi chạy. 1 điểm V-seen ≈ 2 mẫu; một member chạy lại lệch tới 2.15, ensemble ~0.3 → so TB ≥ 2 lần / 3 seed.
Bài học: G5 +1.13 trên val ASR mà public −0.32, nên +1 trên 200 câu chưa đủ để kỳ vọng public tăng.

## 7. Bẫy đã gặp

- **Sandbox molab chết** vài giờ một lần: mọi bước resume từ HF; vào lại session kiểm process trước khi restart (ô "queued" chưa chắc là chết).
- **Không chạy train và vLLM cùng lúc trên một sandbox** (14/11: 2/3 sandbox chết trong 30 phút). Chạy tuần tự.
- Train 2 member song song trên 1 GPU: 14 s/bước thay vì 6.5 s.
- Không đo thời gian trên T4 (1 adapter đã chạm deadline 27 s); thời gian tham chiếu là molab một mình trên 1 GPU.
- Tất định: greedy vẫn lệch ±0.3 (ensemble) / ±2 (một member); không chọn cấu hình theo 1 lần chạy.
- `VLLM_USE_FLASHINFER_SAMPLER=0` trên molab (sampler FlashInfer cần build JIT).
- `max_tokens` của bản này là **640** (chỗ cho dòng `Tính:`). Tái lập ens5c4 thì đổi về 512 trong `src/lifemate/llm.py`.
- HF private có hạn mức dung lượng; không xoá gì trên HF khi chưa hỏi chủ repo.

## 8. Bố cục và bản vá so với Datyth @6ef76e0

```
src/lifemate/        agent, ensemble, asr, llm, toolenv, docker_predict ...
scripts/             data/ (prepare_agent_sft, inject_recovery, prepare_gipformer_sft), train/, infer/, setup/, get_weights.sh
colab/               p1_repro.sh (driver molab), distill_e1p.py, vnew_score.py, g6_persample.py, calc_label.py, notes_gen.py, add_notes.py
configs/release.sh   cấu hình ens5zr;  configs/splits/validation_ids.json
docker/              Dockerfile, build.sh, predict.sh, flags.sh
analysis/            score.py (chấm), noise_analysis.py, hotword_eval.py

- `src/lifemate/ensemble.py`: tách hàm `vote`, thêm `LIFEMATE_VOTE=2stage` (mặc định `flat` = hành vi cũ) + tự kiểm assert.
- `src/lifemate/asr.py`, `docker_predict.py`: hotword ngữ cảnh qua `LIFEMATE_HOTWORDS_SCORE` (mặc định tắt).
- `scripts/train/train_gipformer.py`: thêm `--seed`, `--noise-p/--noise-snr/--noise-reverb` (nhiễu babble/màu/hum + vang từ pool TRAIN,
  `scripts/train/noise_bench.py`); `scripts/infer/asr_cache.py`: thêm `--root` (bàn thử nhiễu).
- `src/lifemate/llm.py`: `max_tokens` 640.
- `configs/release.sh`: ENSEMBLE = ens5zr (ghi đè được bằng biến môi trường `ENSEMBLE`); `docker/flags.sh`: `--max-num-seqs 8`;
  `docker/build.sh`: kiểm đủ mọi adapter; `colab/p1_repro.sh`: chạy ngay trong repo này thay vì clone Datyth.

datagen/             sinh data tổng hợp distill, askread, c4, c5 bằng DeepSeek + ToolEnv; xem datagen/README.md
docs/                SUBMISSIONS.md, DIRECTIONS.md, COMPETITION_LESSONS.md
```

Hướng đã thử / đang làm / còn mở: **docs/DIRECTIONS.md**.
