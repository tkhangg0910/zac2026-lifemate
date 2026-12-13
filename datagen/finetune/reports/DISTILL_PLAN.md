# Kế hoạch distill DeepSeek vào Qwen3.5-4B

Trạng thái: **đã chạy bản full 1000 mẫu** → `ext2stage_q35_v5`, soup_v4_v5_0.5 là bản 4B tốt nhất (dev_seen 0.699, dev_unseen 0.700; xem LLM_REPORT).
Bước tiếp theo: mục 11.
Bối cảnh và số liệu các bản trước: [LLM_REPORT.md](LLM_REPORT.md).

## 1. Mục tiêu

Kéo bản 4B lên gần `haiku_high` (dev_seen 0.717, dev_unseen 0.691) bằng data do DeepSeek giải trên ToolEnv thật.

| run | dev_seen | dev_unseen | hash% seen / unseen |
|---|---|---|---|
| soup_v4_0.7, bản 4B tốt nhất hiện tại | 0.685 | 0.702 | 81.6 / 79.0 |
| haiku_high | 0.717 | 0.691 | 89.4 / 82.0 |
| deepseek (V4.1 Flash qua API) | 0.783 | 0.786 | 96.1 / 94.5 |

Khoảng cách nằm gần như hết ở cổng state hash: khi đã đúng hash, F1 của bản 4B ngang hoặc hơn Haiku.
DeepSeek đúng hash 95% nên là nguồn nhãn tốt cho các tình huống mà 4B còn sai.

## 2. Vì sao distill theo chuỗi hành động

- Không distill theo logit được: API không trả phân bố token, tokenizer hai model cũng khác.
- Cho DeepSeek giải lại `train_sft` thì vô ích: các mẫu đó đã có gold, học theo DeepSeek ở chỗ khác gold còn làm lệch quy ước tham số của ZAIC.
- Giá trị thật là **gán nhãn đầu vào mới**: yêu cầu mới viết trên trạng thái app thật của train, DeepSeek giải bằng chính harness của mình.

So với data tổng hợp `synth_v2`, `synth_v3` hiện có:

| | synth (DeepSeek viết cả lời giải) | distill (DeepSeek giải trên ToolEnv thật) |
|---|---|---|
| kết quả tool | bịa, ID kiểu `evt_31`, tên trùng cố ý | thật, đúng phân bố data ZAIC |
| lời giải | DeepSeek viết sẵn, không ai thực thi | ToolEnv thực thi, kiểm state hash |
| gold sai khi đọc tay | khoảng 7% | dự kiến thấp hơn, DeepSeek đúng hash 95% trên dev |
| giọng câu user | phải viết lại theo persona | vẫn cần viết lại theo persona |

## 3. Quy trình

1. **Chọn môi trường.** Lấy mẫu `train_sft` làm nền: `context` (giờ, hồ sơ, app đã cài) và trạng thái app trong `train/train_environment`.
   Không dùng môi trường của dev_seen, dev_unseen. Không dùng tool của 7 app trong `baseline/splits/unseen_apps.json`.
2. **Sinh yêu cầu mới.** DeepSeek đọc trạng thái app (danh bạ, lịch, hoá đơn, thiết bị...) và một persona bốc từ câu train,
   viết một yêu cầu mới theo giọng ZAIC. Phân bổ theo nhóm lỗi còn lại của v3/v4 (xem mục 6), cộng một phần yêu cầu thường để giữ phân bố.
3. **DeepSeek giải.** Chạy `src.main` của baseline với `configs/deepseek.yaml`, chế độ text_oracle, ToolEnv của đúng mẫu nền.
   Harness đã sửa (chặn ID/email chưa thấy, normaliser bỏ tham số tuỳ chọn hiếm) áp dụng như lúc chấm.
4. **Lọc.**
   - Chạy giải 2 lần (seed khác). Chỉ giữ mẫu 2 lần ra cùng state hash.
   - Bỏ mẫu có call bị env từ chối, timeout, parse lỗi.
   - Ask phải là call cuối, `params` đúng 1 phần tử.
   - LLM giám khảo đọc câu user, trạng thái app, lời giải: đáp án có đúng và duy nhất không; câu có mơ hồ quá không.
5. **Viết lại giọng câu user** bằng `external/synth_rewrite.py` (giữ giá trị tham số, so nghĩa, giám khảo).
6. **Chuyển thành mẫu ZAIC** `{id, audio_text, context, history, label{tool_calls, tool_results}}` lấy từ trajectory và kết quả ToolEnv,
   id dạng `distill_<nhóm>_<n>`. `build_sft.py --extra` dựng hội thoại train như data tổng hợp.
7. **Audit:** thống kê qua lọc theo nhóm và lý do loại, đọc tay ít nhất 30 mẫu, so phân bố giọng nói với train,
   kiểm không câu nào trùng nguyên văn dev (so bằng code local), không có tool app unseen.

Chạy trên homeserver: chỉ gọi API, harness và ToolEnv chạy local nhẹ (lần chấm DeepSeek 475 mẫu: load gần 0, RAM khoảng 600 MB).
Code có sẵn: `baseline/configs/deepseek.yaml`, `LLM(api_key_env=...)`, `finetune/external/synth.py`, `synth_rewrite.py`.
Cần viết mới: bước 2 (sinh yêu cầu từ trạng thái ToolEnv), bước 4 (chạy 2 lần + so hash + giám khảo), bước 6 (đổi trajectory thành mẫu ZAIC).

## 4. Ràng buộc

- Chỉ môi trường và câu mẫu của `train_sft`. dev_seen, dev_unseen không gửi cho LLM, không làm hạt giống.
- Không dùng `public_test` làm đầu vào distill: gán nhãn lên tập test có thể vi phạm luật thi.
- Key nạp từ `.env` (`set -a; . ./.env; set +a`), không in ra log.
- Output của Claude không dùng làm data train. DeepSeek thì được (quyết định 2026-11-03).

## 5. Chi phí

Giá provider: input $0.10/1M, output $0.35/1M, cache $0.003/1M.

Đo từ lần chấm DeepSeek 475 mẫu dev: mỗi lần giải trung bình 14.3K token input (p90 21.8K, mỗi bước gửi lại cả prompt),
340 token output, 2.7 bước. Cả lần chấm tốn khoảng $0.74. Yêu cầu distill nhắm nhóm khó nên ước gấp 1.5 lần.

| bước, cho 1 yêu cầu | input | output |
|---|---|---|
| sinh yêu cầu từ trạng thái app | khoảng 6K | khoảng 0.3K |
| giải 2 lần | khoảng 42K | khoảng 1.0K |
| giám khảo | khoảng 8K | khoảng 0.2K |
| viết lại giọng | khoảng 3K | khoảng 0.3K |
| **tổng** | **khoảng 59K** | **khoảng 1.8K** |

Giả định khoảng 60% yêu cầu qua lọc:

| quy mô (mẫu giữ) | yêu cầu sinh | input | output | không cache | cache khoảng 50% input |
|---|---|---|---|---|---|
| thử 200 | khoảng 340 | 20M | 0.6M | khoảng $2.2 | khoảng $1.2 |
| full 1000 | khoảng 1700 | 100M | 3.1M | khoảng $11 | khoảng $6 |
| lớn 3000 | khoảng 5000 | 300M | 9M | khoảng $33 | khoảng $18 |

Input chiếm khoảng 90% chi phí. Chưa kiểm provider có tự cache prefix không: bản thử sẽ cho biết qua usage.
Qua lọc chỉ 40% thì chi phí tăng khoảng 1.5 lần; bản full vẫn dưới khoảng $20.

## 6. Nhắm nhóm lỗi nào

Theo phân loại lỗi `analysis/hf_eval/primary.py` trên v4 (mẫu lệch hash theo nguyên nhân chính, v3 → v4):

| nhóm | dev_seen | dev_unseen | ghi chú |
|---|---|---|---|
| sai tham số | 13 → 8 | 21 → **29** | dev_unseen: ngày giờ 8, tên mục kèm số đo 6, ID 6. Distill trên trạng thái thật giúp số liệu lấy từ kết quả tool |
| thiếu ghi, ghi thừa (điều kiện, lọc đủ, nhiều mục) | 17 → **19** | 8 → 6 | 3 bản synth không cải thiện được: nhóm chính cho distill |
| không hỏi mà tự làm | 4 → 10 | 1 → 4 | synth_v3 bớt hỏi nên lệch ngược lại; distill giữ tỉ lệ ask tự nhiên của DeepSeek |
| hỏi thừa, hỏi bỏ phần làm được | 16 → 4 | 13 → 0 | synth_v3 đã sửa |
| hash đúng nhưng F1 thấp | (v3) 19 đến 23 | (v3) 7 đến 10 | tham số tuỳ chọn, nội dung text, đọc thừa/thiếu |

Nền để train v5: soup_v4_0.7 (dev_seen 0.685, dev_unseen 0.702) hoặc v4 (0.695, 0.690).

## 7. Kế hoạch chạy

1. **Thử 200 mẫu** (khoảng $2): đo tỉ lệ qua lọc, chi phí thật mỗi mẫu, cache có hoạt động không; đọc tay 30 mẫu.
   Đạt khi: qua lọc từ 50%, đọc tay sai dưới 5%, giọng câu gần train như synth_v2.
2. **Full 1000 mẫu** nếu bản thử đạt.
3. **Train v5:** giai đoạn 2 trên `ext_s1_q35_v2`, data `train_sft` + distill (+ synth_v3 nếu v4 cho thấy có ích), bảng ngày.
   Chấm text_oracle, so theo cặp với soup_0.7 và v4, phân loại lỗi theo nhóm.
4. Thử soup v5 với v2/v4 như soup_0.7.

## 8. Rủi ro

- DeepSeek có thói quen riêng (đọc thêm để chắc, đặt tham số tuỳ chọn) khác gold ZAIC: normaliser của harness lọc bớt tham số hiếm,
  nhưng thói quen đọc thừa vẫn có thể lọt vào data. Theo dõi chỉ số "đọc thừa" và F1|hash sau khi train.
- 2 lần cùng hash không bảo đảm đúng: DeepSeek có thể sai giống nhau ở yêu cầu mơ hồ. Giám khảo và đọc tay để bắt.
- Yêu cầu do LLM viết có thể dễ hơn hoặc khác phân bố câu thật của ZAIC: so độ dài, số call, tỉ lệ exec/ask/oos với train.
- Không có mẫu oos trong distill (DeepSeek luôn cố làm): giữ oos từ ZAIC và replay, theo dõi oos P/R.

## 9. Bản full: bám khung mẫu ZAIC thật

Bản thử để DeepSeek tự nghĩ yêu cầu theo nhóm lỗi. Bản full giữ "khung" của từng mẫu `train_sft` thật, chỉ đổi nội dung, để phân bố khớp data ZAIC:

| giữ nguyên từ mẫu nền | đổi mới |
|---|---|
| môi trường ToolEnv | đối tượng được nhắc tới (người, sự kiện, thiết bị khác) |
| khung chuỗi tool, vd `list_events → update_event → create` | giá trị: giờ, số tiền, nội dung |
| lớp exec/ask/oos, số call | điều kiện: ngưỡng khác, nhánh khác |
| có history không, số lượt history | câu chữ, persona lấy từ chính câu mẫu nền |

- Tỉ lệ lớp theo train (exec/ask/oos khoảng 79/14/7%). Mẫu oos chỉ giữ khi DeepSeek không gọi tool cả 2 lần.
- Mẫu nhiều lượt: giữ history thật của mẫu nền, chỉ thay lượt cuối.
- Ưu tiên mẫu nền thuộc nhóm lỗi (mục 6) nhưng tối đa khoảng 50%, phần còn lại theo phân bố tự nhiên.
- Quy ước: tập tham số mỗi tool so với `arg_rates.json`; nội dung text không dài quá 2 lần trung vị train.
- Trước khi train: so histogram app, tool, số call, lớp, độ dài, history với `train_sft` và lấy mẫu lại cho khớp;
  lọc trùng Jaccard 3-gram từ 0.5. Khi train giữ data ZAIC ít nhất ngang số mẫu distill.

## 10. QC bằng reviewer Claude (quyết định 2026-11-04)

Quy tắc: Claude chỉ chấm và chẩn đoán, **không viết nội dung đưa vào data train**. Data train chỉ do DeepSeek + ToolEnv tạo.

1. Chia mẫu đã qua lọc tự động thành chunk khoảng 25 mẫu, dựng dạng dễ đọc: câu user, giờ, hồ sơ, trạng thái app liên quan,
   từng call kèm kết quả ToolEnv.
2. Mỗi chunk một reviewer **Sonnet**, checklist cố định: đúng ý câu nói, đáp án duy nhất, nhánh điều kiện, lọc đủ, ngày giờ,
   quy ước ZAIC (ask cuối và 1 params, ID lấy từ kết quả, không thêm tham số tuỳ chọn), nội dung text, câu tiếng Việt.
   Trả mỗi mẫu `{id, verdict: ok | bad | unsure, lỗi, ghi chú}`.
   Khoảng 10% mẫu chấm chéo bởi 2 reviewer để đo đồng thuận; so thêm với giám khảo DeepSeek.
3. Meta-reviewer **Opus** đọc các mẫu bad/unsure cùng ghi chú và quyết:
   - **loại** nếu câu mơ hồ hoặc không có đáp án duy nhất;
   - **giải lại** nếu lời giải sai: Opus viết chỉ dẫn ngắn mô tả lỗi, DeepSeek giải lại trên ToolEnv thật kèm chỉ dẫn,
     lời giải mới phải qua lọc lại (cùng state hash 2 lần) và được 1 reviewer kiểm lại.
4. Tổng hợp lỗi theo loại để sửa prompt sinh yêu cầu trước bản full.

Quy mô: bản thử khoảng 8 reviewer (chạy song song bằng workflow); bản full khoảng 1000 mẫu thì chunk 50 mẫu, khoảng 20 reviewer, chạy theo đợt.

## 11. Bước tiếp theo (sau v5, ghi 2026-11-06)

Điểm yếu còn lại của soup_v4_v5_0.5 và v5:

- exec dev_seen tụt (v5 0.644 so với v4 0.686).
- Thiếu đọc dev_unseen khoảng 15%, không đổi từ v2.
- Ask precision dev_unseen 46%: hỏi thừa ở app mới.
- Lỗi dây chuyền nhiều bước (thiếu ghi, ghi thừa).

Distill theo chuỗi hành động (mục 3) chỉ cho model thấy các trajectory "sạch" do DeepSeek tự đi. Khi bản 4B lỡ một bước giữa chừng, nó chưa từng thấy cách gỡ.

Thầy giữ là **DeepSeek API**, không dùng bản local trên molab. Bản local UD-Q2_K_XL chạy qua llama.cpp chấm thấp hơn API khoảng 0.04–0.05 trên cùng mẫu: dev_seen 0.786 so với 0.822 (n=69), dev_unseen 0.795 so với 0.846 (n=85). Bản local còn rất chậm, decode 1–4 tok/s.

Các hướng, theo thứ tự ưu tiên:

| # | cách | nhắm lỗi | chi phí | trạng thái |
|---|---|---|---|---|
| 1 | **DAgger, distill on-policy** | dây chuyền nhiều bước, thiếu đọc/ghi | API thấp + GPU chạy 4B | đề xuất làm tiếp |
| 2 | **Cặp ưu tiên + DPO/KTO** trên adapter v5 | ghi thừa, tự làm thay vì hỏi, hỏi thừa | rất thấp | làm sau 1, dùng chung data |
| 3 | Mở rộng distill theo chuỗi (mục 3, 9) lên khoảng 3000 mẫu, dồn vào nhóm yếu ở trên | exec dev_seen, hỏi thừa | khoảng $18–33 | dự phòng |
| 4 | RL phần thưởng kiểm được (GRPO), thưởng = state hash đúng + F1 tool call từ ToolEnv | mọi nhóm | GPU nhiều, cần viết vòng rollout | sau 1–2 |
| 5 | Distill theo logit (API có top_logprobs tới 100, chỉ trên output của DeepSeek) | điểm quyết định làm/hỏi, chọn tool | thấp, nhưng phải xử lý khác tokenizer | ưu tiên thấp; lưu logprob ngay từ bây giờ |

**1. DAgger**

1. Sinh đầu vào mới như `distill_gen.py`: khung mẫu `train_sft`, không dùng môi trường dev.
2. Bản 4B tốt nhất (soup_v4_v5_0.5) giải trên ToolEnv và lưu trajectory.
3. Ở từng bước của trajectory 4B, gửi lịch sử do chính 4B tạo cho DeepSeek, hỏi bước đúng tiếp theo.
   - Bước của 4B khớp bước DeepSeek thì giữ nguyên.
   - Lệch thì lấy bước DeepSeek làm nhãn.
4. Từ điểm lệch, cho DeepSeek giải tiếp tới hết, 2 lần, giữ mẫu 2 lần cùng state hash (như `distill_solve.py`).
   Như vậy nhãn là một trajectory đúng xuất phát từ trạng thái lỗi của 4B.
5. Lọc và QC như mục 10, rồi đổi thành mẫu SFT.
   Chỉ tính loss trên các lượt assistant từ điểm lệch trở đi. Các bước sai trước đó của 4B làm ngữ cảnh, không học theo.
6. Lặp 1–2 vòng: train → 4B mới → thu lỗi mới.

Code (2026-11-06): `external/dagger.py`, cách chạy ở docstring.

- Bước 4B giải: dùng lại `distill_solve.py` với config của 4B (`configs/sft_qwen35_datetable.yaml`, `--budget 1e9`).
- `dagger.py run`: chạy lại từng mẫu qua vòng lặp agent với một LLM giả phát lại bước của 4B.
  - Bước chỉ đọc của 4B thì giữ, không hỏi thầy. Bước đọc lặp lại đúng cái đã đọc (4B kẹt, sắp dừng `repeat_read`) tính là lệch.
  - Bước có ghi, hỏi hoặc kết thúc thì hỏi thầy. Cùng tập call ghi/hỏi sau normaliser thì giữ, khác là điểm lệch.
  - Từ điểm lệch thầy giải tiếp tới hết. Prompt dựng theo config của 4B.
- `dagger.py build`: giữ mẫu khi 2 lần lệch cùng bước, cùng state hash và khác hash của 4B, thầy không bị từ chối call nào,
  dừng ở finish hoặc ask. Ra hàng hội thoại với `train_from` = điểm lệch; phần thầy tách 1 call mỗi lượt như `build_conversation`.
- `build_sft.py --extra` nhận thẳng hàng hội thoại dựng sẵn, nên loss chỉ tính từ điểm lệch, không cần sửa `train_lora.py`.

Tự kiểm không tốn API: thầy giả là gold call kế tiếp, 4B là trace soup_v4_v5_0.5 trên dev (chỉ chạy local, không gửi LLM).
Trên 84 mẫu soup sai hash và 40 mẫu đúng: cả 84 mẫu sai đều lệch và được giữ, 83/84 về đúng hash gold.
32/40 mẫu đúng không lệch, 8 mẫu lệch nhưng cùng hash bị lọc. 84 hàng tokenize đúng với chat template Qwen3.5, mask bắt đầu ở điểm lệch.

**Vòng 1 (2026-11-06)**: học trò soup_v4_v5_0.5, thầy DeepSeek có thinking.

- Đầu vào: `distill_gen.py --tag dag --extra 430` → 1498 yêu cầu (`req_dag.jsonl`), $1.57.
- 4B giải trên molab (`colab/dagger_learner.sh`), thầy 2 lần trên homeserver, $2.99.
- Ghép: không lệch 729, cùng hash với 4B 508, 2 lần khác nhau 97, lỗi 2, **giữ 162** (4B sai thật ở khoảng 17% đầu vào).
- Điểm lệch: sai tham số 69, sai tool ghi 25, ghi khi chưa đọc 23, tự làm thay vì hỏi 17, ghi thừa 14, hỏi thừa 9, dừng sớm 5.
- QC: 7 reviewer Sonnet (chunk 03, 04 chấm qua loa, chấm lại khớp), quét script bắt 4 mẫu pickup "nhà".
  Meta Opus trên 31 mẫu: giữ 5, bỏ 9, giải lại 17 (`--hints`) → giữ được 8, reviewer kiểm lại 8/8 đạt.
- **Ra 144 mẫu** (exec 120, ask 24): HF dataset `zalo101/lifemate-external`, `distill/dagger_qc.jsonl`;
  quyết định QC ở `distill/qc_dagger_decisions.json`.
- Hiệu suất thấp (khoảng 10% đầu vào ra mẫu); vòng sau nên sinh thêm biến thể từ các khung 4B đã sai.

**Vòng 2 (2026-11-06)**: cùng học trò và thầy, đầu vào dồn vào khung 4B đã sai.

- `distill_gen.py --tag dag2 --focus err_bases_dag.json --per 6 --uniform 880`: 183 khung 4B sai ở vòng 1 × 6 biến thể
  + 880 khung bốc đều → 1874 câu đạt ($2.12); lọc gần trùng (Jaccard 3-gram từ 0.5, so cả đợt full và vòng 1) còn 1290.
- Ghép: giữ 251 (19.5%). Biến thể khung sai cho 215/692 (31%), khung bốc đều chỉ 36/598 (6%): dồn vào khung sai hiệu quả gấp 5.
  Thầy $2.69.
- QC: 11 reviewer Sonnet (mọi mẫu ok có ghi chú riêng), 219 ok / 19 bad / 13 unsure; tôi bắt thêm 3 biến thể `train_0230`
  chấm ok nhầm (thầy tách chuyển khoản làm 2 lệnh, gold 1 lệnh từ tiết kiệm). Meta Opus có kèm gold của khung train gốc:
  giữ 2, bỏ 9, giải lại 24 → giữ 16, reviewer kiểm lại 9/16 đạt.
- **Thầy sai có hệ thống**: các khung `train_1326`, `train_1691` (thanh toán QR với merchant có trong history) — DeepSeek không trả
  hoặc hỏi lại merchant/số tiền, kể cả khi có chỉ dẫn. Đã bỏ mọi biến thể. 4B nhiều khả năng vẫn yếu ở nhóm này; muốn sửa phải có
  nguồn nhãn khác (không dùng Claude viết data).
- Quy ước địa điểm: `ride_hailing.book` dùng địa chỉ thật của hồ sơ; `maps.get_route` (đọc) dùng chữ "nhà" như gold.
- **Ra 227 mẫu**; cộng vòng 1: 371 mẫu.
- **Claude sửa (2026-11-06, người dùng bỏ quy tắc "Claude chỉ chấm")**: 15 mẫu thầy vẫn sai sau giải lại. Opus viết chuỗi call từ
  điểm lệch (bỏ 1), `dagger.py --script` chạy trên ToolEnv thật, ghép như thường: 12 qua, reviewer 10 đạt. Hàng có `fixed_by: claude`.
  2 mẫu hỏng vì normaliser xoá `location` của `calendar.*_event` (tỉ lệ train 3%, 13% < 0.2).
- **Tổng 381 mẫu** (exec 304, ask 77) ở HF `distill/dagger_all_qc.jsonl`.
- Phát hiện: dev có 3 mẫu gold `calendar.create_event` kèm `location` (2 seen, 1 unseen) mà harness không bao giờ làm đúng
  vì normaliser xoá tham số này. Nên cân nhắc giữ `location` (sửa `drop_optional_below` hoặc danh sách giữ), chấm lại.

**Mốc lỗi trước DAgger** (`analysis/hf_eval/primary.py`, mẫu lệch hash theo nguyên nhân chính):

| nhóm | v4 seen / unseen | v5 seen / unseen | soup_v4_v5_0.5 seen / unseen |
|---|---|---|---|
| tổng lệch hash | 45 / 43 | 47 / 40 | 41 / 41 |
| sai tham số | 8 / 29 | 11 / 21 | 9 / **21** |
| thiếu ghi | 9 / 3 | 11 / 7 | 7 / 5 |
| ghi thừa | 10 / 3 | 9 / 4 | 7 / 4 |
| không hỏi, tự làm | 10 / 4 | 4 / 1 | 7 / 2 |
| hỏi thừa | 4 / 0 | 7 / 5 | 6 / **6** |
| sai tool ghi | 3 / 4 | 2 / 2 | 3 / 3 |
| từ chối nhầm, ask khác | 1 / 0 | 3 / 0 | 2 / 0 |

- Sai tham số dev_unseen là nhóm lớn nhất: tên mục kèm số đo (`fuzzy,number`) 7 mẫu, lặp lại y nguyên qua v4, v5, soup;
  ngày giờ 5; ID 4. Đây là quy ước ZAIC; DAgger chỉ sửa được nếu thầy theo đúng quy ước này, cần kiểm trên bản thử.
- Hỏi thừa dev_unseen 0 → 6 từ khi thêm distill: khớp ask precision 46%.
- File chi tiết: `analysis/hf_eval/primary_<run>.json`.

**2. DPO/KTO**

- Lấy cặp từ chính lần chạy DAgger.
  - chosen = trajectory DeepSeek đã qua lọc, cùng hash 2 lần.
  - rejected = trajectory 4B sai hash, trên cùng đầu vào.
- Ưu tiên cặp chỉ khác nhau ở một quyết định: ghi thừa một call, tự làm thay vì hỏi, hỏi thay vì làm, thiếu một lần đọc.
- Train DPO trên adapter v5 (beta khoảng 0.1, lr thấp, 1 epoch). Trộn thêm SFT loss trên chosen để không trôi định dạng tool call.
- Theo dõi ask P/R và oos P/R: DPO dễ đẩy lệch tỉ lệ hỏi.

**5. Distill theo logit: làm được một phần, ưu tiên thấp** (thử API 2026-11-06)

- API nhận `logprobs=true` và `top_logprobs` (đã thử 5, 20, 50, 100 đều trả đủ), dù tài liệu không ghi `top_logprobs`.
- Chỉ lấy được phân bố trên **output do DeepSeek tự sinh**. Không có prompt logprobs, nên không chấm được trajectory của 4B:
  không làm được KD on-policy (GKD), chỉ làm off-policy trên chính dữ liệu distill.
- Tokenizer DeepSeek khác Qwen. Phải căn theo chuỗi ký tự (vd chỉ dùng các token trùng chuỗi ở hai vocab, phần lớn là token JSON/ASCII),
  hoặc dùng loss khác tokenizer (ULD).
- Lợi ích dự kiến nhỏ: tool call gần như tất định, đa số token có logprob ≈ 0, phân bố mềm gần bằng nhãn cứng.
  Thông tin thêm chỉ nằm ở vài điểm quyết định (làm hay hỏi, chọn tool, chọn ID).
- Dùng ngay được, rẻ: thêm `logprobs=true, top_logprobs=20` khi chạy `distill_solve.py`, lưu logprob ở các token quyết định.
  Dùng để lọc hoặc đánh trọng số mẫu (bỏ bước DeepSeek phân vân), và làm dữ liệu cho KD nếu sau này thử.
- Bản local Q2 không dùng làm thầy: prefill khoảng 30 tok/s (khoảng 8 phút một mẫu) và yếu hơn API.

**6. Thinking của thầy**

`reasoning_effort` mặc định của provider là `high`, còn `configs/deepseek.yaml` không đặt tham số này.
Vậy lần chấm DeepSeek API (0.783 / 0.786) và data distill v5 nhiều khả năng chạy có thinking; bản local thì tắt.
Đây có thể là nguyên nhân chính của khoảng chênh local và API, chưa xác nhận.

**Đã thử 2026-11-06** (40 mẫu `train_sft`: 14 exec ít call, 14 nhiều call, 8 ask, 4 oos; `distill_solve.py`, chấm theo gold):

| | mặc định (có thinking) | `extra_body: {reasoning_effort: none}` |
|---|---|---|
| state hash đúng | **39/40** | 34/40 |
| score | **0.853** | 0.719 |
| exec / ask / oos | 27/28, 8/8, 4/4 | 22/28, 8/8, 4/4 |
| token output mỗi request | 124 | 69 |
| chi phí 40 mẫu | $0.061 | $0.054 |
| latency trung vị / p90 | 8.7 s / 22.3 s | 8.2 s / 23.7 s |

- API mặc định đúng là có thinking (thử riêng: có `reasoning_tokens`). `reasoning_effort: none` tắt được; tắt qua chat template thì tắt nhưng trả lời sai.
- Tắt thinking mất 5 mẫu exec, đều chỉ bản có thinking làm đúng. Ask, oos không đổi.
- Chi phí chỉ tăng khoảng 12%, vì input chiếm phần lớn; latency gần như bằng nhau.
- **Chốt: giữ thinking cho thầy** (config mặc định `configs/deepseek.yaml`), cho DAgger và các đợt distill sau.

Hướng có thể thử: lưu `reasoning_content` để distill cả lập luận. Muốn vậy bản 4B phải chạy có thinking, độ trễ tăng; cần đo trước.

Ràng buộc giữ như mục 4:

- Chỉ dùng môi trường `train_sft`; dev_seen, dev_unseen, public_test không gửi cho DeepSeek.
- Claude chỉ chấm, không tạo data train.

Chấm mỗi bản mới theo cặp với soup_v4_v5_0.5 trên dev_seen và dev_unseen (text_oracle), phân loại lỗi theo `analysis/hf_eval/primary.py`.
