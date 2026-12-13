# DIRECTIONS: hướng đã thử, đang làm, còn mở (cập nhật 15/11/2026 chiều)

Mục đích: không ai làm trùng. **Muốn nhận hướng nào thì điền tên vào cột Owner và commit/báo nhóm trước khi bắt đầu.**
Mốc: ens5c4 = **67.23** public. Mọi số "val" dưới đây là trên bàn thử NOVAL (xem README mục 6). 1 điểm V-seen ≈ 2 mẫu.

Nguồn chi tiết (workspace của lead, không nằm trong repo này): `SUBMISSIONS.md`, `RESULTS_SUMMARY.md`, `experiments.md`,
`PROPOSALS.md` (vòng 1-7 + "Cập nhật 22:15"), `finetune/reports/EXTERNAL_REPOS_REVIEW.md`, `finetune/reports/FAILURE_ANALYSIS_R7.md`
(phân tích theo mẫu 70 mẫu mất điểm vòng 7), docs Datyth `docs/experiments.md`, `docs/error_analysis.md`.

## Luật bắt buộc

1. **Không train / tune trên mẫu public test, env public, history public, audio public.** Được dùng catalog (schema) public +
   code simulator `zaic_tools` để sinh data cho 11 app public-only (đã duyệt 09/11). Không đọc `public_test.jsonl` vào data.
2. **DeepSeek (LLM ngoài) chỉ nhận data TRAIN.** Không gửi 200 câu val, c4-holdout, dev split hay bất cứ gì của public.
3. **ID val không gửi ra ngoài** (kể cả danh sách id tập con), không đưa lên repo public.
4. **Không tối ưu trực tiếp trên public:** không chọn thành phần / trọng số / ngưỡng theo điểm public, không nộp "để xem public nói gì".
   Mỗi bản nộp phải qua cổng val ghi trước khi chạy. Không sửa script chấm.
5. **Ngân sách nộp:** BTC 5 lượt/ngày, team tự giới hạn; mọi lượt nộp phải được lead duyệt và ghi vào `SUBMISSIONS.md`.
   Docker mặc định ens5c4; chỉ đổi khi bản mới qua cổng val, public ≥ 67.73 và đạt thời gian.
6. Không commit token / `.env` / data BTC / cache ASR / file dự đoán. Không đưa data BTC lên HF public. Không xoá gì trên HF khi chưa hỏi chủ repo.
7. Không dùng output của Claude làm data train.

## A. ĐÃ LÀM, CÓ LỢI (đang nằm trong ens5c4)

| Hướng | Số | Ghi chú |
|---|---|---|
| Qwen3.5-4B thay Qwen3-4B, non-thinking | val 59.7 → 70.9; app lạ chênh 17.9 → 11.1 | Datyth |
| Viết thường transcript trước agent | +7.6 val, +8.0 public | Datyth |
| ASR Gipformer fine-tune (v2 → v3 → final: nhãn số theo cách đọc, augment, mọi audio TRAIN) | WER 17.05 → 7.74%; p1 + ASR final public 61.26 (+3.24) | |
| Prompt E1P (tên + mô tả app, gợi ý khi tìm rỗng), E1D (bảng 15 ngày có thứ) | E1D: model gốc val 40.0 → 45.1 | đa dạng prompt cho ensemble |
| Data recovery (92 quỹ đạo tìm sai → tìm đúng, ×2) + retry cap 2 + `--fuzzy-weight 0.3` | gộp trong p1 | Datyth |
| Bỏ phiếu từng bước nhiều adapter | 1 → 3 → 5 ghế: 60.62 → 63.07 → 64.70 | |
| Data c4 thế hệ 1 (993 mẫu, 11 app public-only, từ catalog) | 1 adapter V-new gold 77.4 → 91.3; public ens5 → ens5c4 **+2.53** | 3/5 ghế biết c4 |
| Distill / askread của team (2420 dòng) cho ghế dx | ens3 63.07 | |

## B. ĐÃ LÀM, KHÔNG LỢI (đừng làm lại nếu không có lý do mới)

| Hướng | Kết quả | Nguồn |
|---|---|---|
| 7 ghế (ens7 = ens5c4 + cx4 + d1) | val ASR +1.13 (G5 qua) nhưng **public 66.91 (−0.32)** | vòng 5 |
| Cả 5 ghế biết c4 (ens5c5) | V-new +0.62 < +1.5 (G1 trượt) | vòng 3 |
| Bỏ phiếu 2 tầng (tên tool rồi tham số) | V-seen −0.28, V-new 0 (G2 trượt); code còn ở `LIFEMATE_VOTE=2stage` | vòng 3 |
| ASR bỏ phiếu 3 seed (ghép theo từ) | WER 7.76 → 7.64 (−1.5% rel), hỏng tham số 13 → 13 (G4a trượt); lỗi ASR mang tính hệ thống | vòng 4 |
| Nhiễu ASR cross-fit (5 fold) cho data LLM | 1 member −3.11 (G6s); ensemble +0.80 nhưng ròng theo mẫu 0 (G6' trượt) | vòng 5-6 |
| Hotword ngữ cảnh 0.5 / 1.0 | +18 cụm tên đúng nhưng hỏng tham số giảm 0 (G7a); đầu cuối −0.33, ròng −4 (G7b' trượt) | vòng 6-7 |
| Hotword toàn cục với ASR v2 (1.5-2.0) | chèn sai, WER 11.09% | Datyth |
| ASR thêm TTS (v4, 1202 câu VieNeu) | end-to-end 68.64 < 71.87 | Datyth |
| ITN (số đọc → chữ số) | +0.6, trong nhiễu | Datyth |
| Đổi tên namespace app khi train (`--rename-apps`) | −1.1 trên app lạ | Datyth |
| `--ground-args` (ID không x-ref phải có căn cứ) | public 48.15 vs 48.18 (0) | Datyth |
| Luật hậu xử lý "số không căn cứ thì hỏi lại" | +0.2, nhiều giá trị đúng là kết quả tính | Datyth |
| Data app tổng hợp (synth, 27 app không trùng public) | public 56.69 vs 58.02 (−1.3); tỷ lệ hỏi 12% → 8% | Datyth |
| Hệ cũ của team (ASR splice `zac-ft` + LLM soup v4/v6, data distill riêng) | public 56.23 (10/11) < p1 tái lập 60.62; chuyển hẳn sang code Datyth | `E2E_SPLICE_SOUP_REPORT.md` |
| Thinking mode / suy luận đầy đủ (v7) | chậm ×5, −3.6 dev_unseen | team |
| Retrieval few-shot quỹ đạo | đội khác thấy giảm; tốn context | EXTERNAL_REPOS_REVIEW |

## C. ĐANG LÀM (lead + engineer hiện tại, đừng nhận)

| Hướng | Trạng thái | Cổng |
|---|---|---|
| Vòng 7: dòng ghi chú `Tính: <phép tính> = <giá trị>` trước call ghi (member `vn` bàn thử; `cn`, `cn2`, `cn3` bản cuối = cx/cx2/cx3 + ghi chú) | data: DeepSeek 493/519 mẫu TRAIN NOVAL được gắn (38.6% TRAIN có tham số ghi phải tính), QC 30 dòng 0 sai; harness max_tokens 640 cho các member này; đang train / đo | **G8'**: vn − vc V-seen chuẩn ≥ +1.5 (2 lần mỗi bên), tập con "phải tính" ròng ≥ 3, V-new ≥ −1.0, chặn hại trên ASR và khi lẫn ghế |
| c4 thế hệ 2 cho 11 app public-only (~1500-2000 mẫu): (a) dạng bài TRAIN (điều kiện, tính, ngày giờ, ghép app mới + quen); (b) quỹ đạo search-first ("không biết mã thì search, không thấy thì dừng/hỏi") cho stocks, flights, train_bus_tickets, grocery; (c) bản nhiễu làm hỏng tên thực thể miền mới, agent tra lại; (d) ~300 mẫu TRAIN chèn tự sửa lời ("à nhầm"), gold giữ nguyên | đang sinh đêm 14/11 (spec: PROPOSALS "Cập nhật 22:15"); thay 3 ghế c4 | ghế mới − vc: V-new2 ≥ +8, V-seen ≥ −1.0, hỏi lại lệch ≤ 3 pp |
| **ASR v5 bền nhiễu** (BTC có thể chèn nhiễu vào audio chấm): bàn thử val 762 audio ở sạch / 20 / 10 / 5 dB (nhiễu tách riêng khỏi nhiễu train); đo mốc ASR NOVAL s33, s11; thêm `--noise-dir` vào train_gipformer (xác suất 0.6, SNR 3-25 dB, 3 loại nhiễu, vang 0.2); train r33, r11 rồi bản final `gip_final_r` → `ens5c4r`. Nhánh phụ: khử nhiễu DeepFilterNet trước ASR (0 train) | lead chọn 14/11 22:30 (PROPOSALS "Cập nhật 22:30"); đo mốc trước, hệ hiện tại tụt < 2 điểm ở 10 dB thì dừng | **G9**: WER sạch tăng ≤ 0.2; WER nhiễu giảm ≥ 15% rel; T5 sạch ≥ −0.5; T5 ở 10 dB ≥ +2.0 và ròng ≥ +4 |
| **8A = D4 quy ước call**: lọc tham số tuỳ chọn không nói ra ngay trong harness, luật rút từ nhãn TRAIN NOVAL; đo bằng replay offline trên các lần chạy val có sẵn (không GPU) | **TRƯỢT 14/11**: replay 6 run T5, TB −0.25, 0 tốt lên / 6 xấu đi; nhãn TRAIN giữ `end`/`time` phần lớn ca (`finetune/reports/R8A_RESULT.md`) | TB tăng ≥ 1.0, xấu đi ≤ 1/3 tốt lên, không seed nào âm |
| **ASR ensemble khác công thức**: bỏ phiếu theo từ giữa ASR thường (s11, s33) và ASR train nhiễu (r11, r33) trên bàn thử nhiễu (0 GPU, `colab/asr_vote.py`) | sẽ đo khi có cache r11/r33 (~03:00-04:00 15/11) | WER và mẫu hỏng tham số tốt hơn model đơn tốt nhất ở cả sạch và 10 dB |
| Kế hoạch nộp 15/11 (3 lượt): 03-04h `ens5n` ("Tính:"); ~07-12h `ens5c4r` (nếu G9 qua) hoặc `ens5g2` (c4 thế hệ 2, nếu qua V-new2); 16-20h bản gộp các thành phần đã qua cổng = ứng viên Docker. 20:00 15/11 khoá thành phần; 16/11 chỉ Docker | PROPOSALS "Cập nhật 22:45" | không nộp biến thể để dò |
| Đóng Docker ens5c4 + đo thời gian trên GPU thật | chưa có máy Linux + Docker + GPU (homeserver cần cài Docker) | max < 25 s / mẫu |

Ghi chú KPI (lead, 14/11 22:45): cộng mọi hướng trên ở mức lạc quan ~+5 → dự báo 68-71 public; P(≥70) ~20-25%, P(≥80) < 1% bằng cách hợp lệ. Trần nếu ASR hoàn hảo ~75-79.

## D. CÒN MỞ (chưa ai nhận; điền Owner để nhận)

Ước lượng điểm mất (val, FAILURE_ANALYSIS_R7): agent trên transcript chuẩn ~16, ASR thêm ~8 (public 10-12), app mới ~8 (ước).

| # | Hướng | Nhắm lỗi | Kỳ vọng public | Chi phí | Owner |
|---|---|---|---|---|---|
| D1 | **Bộ giải ngày / giờ / số tất định trong code** (tool nội bộ hoặc bước tiền xử lý: "thứ ba tuần sau", "trước 30 phút", cộng giờ, đổi số đọc); model chỉ gọi / chép kết quả | điều kiện + tính + ngày giờ tương đối (4.5 điểm val; 39% TRAIN có tham số phải tính) | +0.3 đến +1.0 | 1-2 ngày code + train lại 1 member; bổ sung / thay cho C (Tính:) | |
| D2 | **Data tự sửa lời** (self-correction: "à nhầm", "à không") trên TRAIN, gold giữ nguyên | 3-4 mẫu luôn sai (1.5 điểm val) | +0.2 đến +0.5 | thấp nếu gộp vào c4 thế hệ 2 (d); kiểm với C trước | |
| D3 | **ASR splice** Gipformer gốc + PhoWhisper-medium **tự fine-tune NOVAL** làm donor (vùng lệch lấy từ donor nếu không phải âm tiết Việt; repo `ext_repos/pipeline/src/asr_splice.py`) | tên riêng nước ngoài / từ mượn tiếng Anh (29 mẫu ASR thực thể, 8.1 điểm val) | +0.5 đến +1.5 nếu khác kiểu lỗi | cao: fine-tune PhoWhisper (~0.76B, tổng ~5.7B < 6B), latency ASR; model `zalo101/*-zac-ft` có thể đã thấy audio val → phải tự train | |
| D4 | **Quy ước call** (phần harness = 8A ở mục C, đã có người; phần sửa DATA theo thống kê nhãn TRAIN vẫn mở): bỏ tham số tuỳ chọn không nói ra (`end` của create_event, `time` bịa, `date` thừa), call đọc đúng như gold | 12 mẫu, 4.3 điểm val (hash đúng mà vẫn mất F1) | +0.3 đến +0.8 | thấp-vừa: lọc / sửa data; tránh luật hậu xử lý cứng (đã âm) | |
| D10 | **ASR: nhãn / target sạch hơn cho fine-tune Gipformer** (tên riêng, từ mượn tiếng Anh, mã có chữ + số như "RV183", thương hiệu app mới) + augment TTS đa dạng tên | ASR thực thể (29 mẫu, 8.1 điểm val) | +0.5 đến +2 (1 điểm WER ≈ 1 điểm val) | vừa: 1 giờ train ASR / bản; TTS từng âm (v4) nên phải đa dạng tên | |
| ✗ | **Train ASR / LLM trên audio, mẫu hoặc history của public test** (pseudo-label, sửa tay) | | | **CẤM** theo thể lệ BTC (`ref/ZAIC_2026/lifemate/README.md` dòng 74) và luật team 09/11; không sang private | — |
| D5 | **Rejection-sampling self-training (RFT)**: chạy ensemble trên TRAIN với transcript ASR NOVAL, giữ quỹ đạo điểm tối đa làm SFT | lỗi do nhiễu ASR | 0 đến +0.8 | ~4 giờ suy luận + train lại; rủi ro nhân bản mẫu dễ | |
| D6 | **Search-first trên app quen** (không đoán id; tra contacts / list trước khi ghi) | sai tool / đoán id (5 mẫu, 2.3 điểm val) | +0.2 đến +0.5 | thấp nếu dùng cùng pipeline c4 thế hệ 2 (b) | |
| D7 | **2 giả thuyết ASR trong prompt** (N-best / transcript thứ hai cho LLM tự chọn) | ASR thực thể / số | +0.5 đến +1.0 (trần đo 1.9) | cao: cần ASR thứ 2 + train lại mọi member | |
| D8 | **Chốt an toàn thời gian**: quá 18 s thì các lượt còn lại chỉ hỏi LEAD | bảo hiểm 30 s trên A30 | 0 (bảo hiểm) | ~10 dòng trong `ensemble.py` / `agent.py` + assert đồng hồ giả | |
| D9 | Thêm 200 câu val vào ASR của bàn thử / 3 epoch LLM (đo bằng LAO trước) | chung | 0 đến +0.5 | 1 lần train | |

Khi nhận một hướng: ghi giả thuyết, cổng (ngưỡng, số lần chạy) vào PR / ghi chú trước khi chạy, đo trên member NOVAL, báo
kết quả theo mẫu (`colab/g6_persample.py`), cập nhật bảng này.

## E. KẾT QUẢ 15/11 (cập nhật cuối goal)
| Hướng | Kết quả |
|---|---|
| Ghi chú `Tính:` (ens5n = cn + cn2 + cn3 + e1 + dx) | G8' trượt ý chính (V-seen +1.88 < 2.42) nhưng **public 67.65** (+0.42) |
| ASR final train nhiễu (`NOISE=1 SEED=42 asrfinal`, ens5nr = ens5n + gip_final_r42) | G9 trượt ý chính (T5 10 dB +0.54), sạch +0.66; **public 68.40** (tốt nhất) |
| c4 thế hệ 2 (c5: 1399 mẫu app mới + 347 tự sửa lời) | v5 V-new2 +5.90 (cần +8) → trượt; V-seen +1.0. Data trên HF `extra/c5*`, `extra/vnew2_*` — còn mở để teammate thử ngưỡng/công thức khác |
| ASR vote 3 model | WER −0.3, hỏng tham số 0 → không đáng |
| 8A lọc tham số tuỳ chọn | trượt (−0.25) |
Bản tốt nhất hiện tại để tái lập: **ens5nr** (LEAD cn, ENS `cn2:E1P cn3:E1D e1:E1 dx:E1P`, ASR `gip_final_r42`, max_tokens 640).

## F. ĐANG LÀM 15/11 chiều - 16/11 (lead + engineer, đừng nhận)
Bối cảnh: trên V-seen, chữ chuẩn ~84 mà qua ASR ~75, tức **ASR mất ~9-10 điểm**. Lead ước ASR hoàn hảo thì public ~75-79.
| ID | Hướng | Cổng ghi trước | Kỳ vọng public | Trạng thái |
|---|---|---|---|---|
| F1 | **ens5zr**: LEAD cz + cz2 + cz3 (= cx* + c5all) + e1 + dx, ASR r42 train lại | kiểm tra kỹ thuật | ~69-70 | **public 70.03** (+1.63 so với ens5nr), bản tốt nhất; c5 có lợi trên public dù trượt G10 |
| F2 | **A. LoRA sửa transcript trên Qwen**: đầu vào transcript ASR + cụm tên trong ngữ cảnh + tên app, đầu ra audio_text; data 4274 cặp cross-fit TRAIN; sửa > 20% số từ thì giữ bản gốc | A0 CPU: ≥ 25% lỗi hỏng tham số gỡ được; A1: mẫu hỏng tham số giảm ≥ 3/seed, WER −8% rel; A2: T5 2 seed TB ≥ +1.0, ròng ≥ +4 | 0 đến +1.2 | **A0 TRƯỢT**: 192 lỗi hỏng tham số lượt cuối, gỡ được 11.5% (ngữ cảnh 17, top-50 cặp 5); top cặp nhầm là từ đệm/phương ngữ; không train. `finetune/colab/asr_a0.py` (repo làm việc) |
| F3 | **B. Gipformer data kỹ**: gom kiểu viết từ mượn trong audio_text, lặp ×3 câu có từ mượn / tên nước ngoài / dãy số, công thức nhiễu r42 | B1: hỏng tham số giảm ≥ 2, WER sạch ≤ +0.1, WER từ mượn và tên −15% rel; B2: T5 TB ≥ +1.0, ròng ≥ +3 | 0 đến +1.0 | **data sẵn, tín hiệu yếu**: nhãn đã sạch, chỉ gom tivi/ti vi, gara/garage (9 câu); câu có từ mượn WER 10.8% vs 6.6%; từ mượn + tên ngoại chỉ ~30/192 lỗi hỏng tham số; câu số WER 4.7% nên không cần lặp. Chưa train; nếu làm thì chỉ lặp câu từ mượn |
| F4 | Lọc nhiễu **GTCRN** của sherpa-onnx (48K tham số, CPU) trước Gipformer | đo trên bàn thử nhiễu 20/10/5 dB, không hại sạch; lead duyệt | chưa ước | **TRƯỢT, bỏ**: ASR NOVAL r33 beam 4, WER không lọc / có lọc: sạch 9.7/11.2, 20 dB 12.2/15.2, 10 dB 15.3/22.0, 5 dB 20.2/30.4; lọc có điều kiện cũng không lợi |

Lượt nộp sau ens5zr: chỉ nộp thành phần đã qua cổng, nền là bản điểm cao nhất; mốc cắt 02:00 16/11.

Đã loại, đừng làm: đưa N-best cho agent (phải train lại mọi ghế, trần thấp); ghép PhoWhisper-medium (0.77B, phải tự fine-tune, không kịp);
PhoWhisper-large (1.55B; đếm Qwen cả checkpoint 4.66B thì vượt 6B kể cả 0 adapter; đếm phần chữ 4.21B thì chừa ~7 adapter nhưng chưa hỏi BTC; WER ft 01/11 9.2 vs Gipformer ~7.7); mỗi ghế đọc ASR seed khác (= bỏ phiếu, vòng 4 cho 0); TTS sinh lỗi ASR (v4 âm).

Tra cứu web 15/11: không có lời giải công khai LifeMate, không có data / model sửa lỗi ASR tiếng Việt sẵn. Cơ sở cho F2: HyPoradise
(arXiv 2309.15701), DARAG (arXiv 2410.13198, đưa thực thể vào đầu vào). Corpus ngoài phần lớn NC (VIVOS, viVoice, PhoAudiobook); FOSD cho thương mại.

Bản tốt nhất hiện tại để tái lập: **ens5zr 70.03** (LEAD cz, ENS `cz2:E1P cz3:E1D e1:E1 dx:E1P`, ASR `asr-gipformer-r42`, max_tokens 640).
Còn mở: ghép c5 với ghi chú `Tính:` (cn + c5, tức train lại 3 ghế từ data_full_cn* + c5all), kỳ vọng +0.3 đến +0.5.
