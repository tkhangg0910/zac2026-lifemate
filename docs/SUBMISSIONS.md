# SUBMISSIONS: các lần nộp public test

Portal: https://challenge.zalo.ai/portal/lifemate, tab Public Submissions. BTC cho 5 lượt/ngày; goal hiện tại giới hạn 3 lượt mới tính từ 13/11.
File nộp lưu ở `E:\Course\Project\ZAIC\submissions\<tên>\submission.jsonl` và HF `zalov2/lifemate-p1-repro/submissions/<tên>/`.

## Lịch sử trước goal này (không tính vào 3 lượt)
| Ngày | Tên | Hệ thống | Public |
|---|---|---|---|
| 10/11 | (team) | bản cũ | 56.23 |
| 12/11 02:48 | p1full_asrfinal | tái lập p1 Datyth: Qwen3.5-4B LoRA, prompt E1P, full TRAIN + val, ASR Gipformer fine-tune | 60.62 |
| 12/11 16:23 | ens3_p1e1dx | bỏ phiếu từng bước p1 + e1 (E1) + dx (E1P + 2420 dòng distill/askread) | 63.07 |
| 12/11 22:31 | ens5 | ens3 + d1 (E1D + recovery, seed 777) + dx2 (data dx, seed 4242) | **64.70** (tốt nhất) |

## Goal 13/11 (tối đa 3 lượt)
- Người dùng 14/11 (qua ngày mới): cấp THÊM 3 lượt → tổng ngân sách goal = 6 lượt; đã dùng 1, còn 5.
- Ghi chú người dùng 14/11: bản Docker do người dùng tự nộp ngày mai (backup), KHÔNG tính vào 3 lượt public của goal. Lượt 3 không cần giữ cho Docker; dùng được cho thử nghiệm.
| Vòng | Tên | Hệ thống | Val | Public | Lượt |
|---|---|---|---|---|---|
| 8 | **ens5nr** (15/11, giờ portal 15/11 05:47) | ens5n nguyên 5 adapter + ASR final train nhiễu gip_final_r42 (p 0.6, SNR 3-25, vang 0.2); lead duyệt theo chính sách nới; kiểm tra: 634 dòng, 0 lỗi schema, rỗng 35, hỏi lại 14.0%, 99 mẫu khác hash ens5n, TB 3.69 s, max 8.59 s | G9 trượt ý chính (T5 10 dB +0.54), sạch +0.66 | **68.40** (+0.75, tốt nhất) | 15/11: 2/3 |
| 7 | **ens5n** (15/11, giờ portal 15/11 03:09) | bỏ phiếu từng bước LEAD cn + cn2 + cn3 (= cx/cx2/cx3 + 493 ghi chú "Tính:" DeepSeek, max_tokens 640) + e1 + dx; nộp theo lệnh người dùng, **G8' trượt ý chính** (V-seen +1.88 < 2.42); kiểm tra: 634 dòng, 0 lỗi schema, rỗng 38, hỏi lại 14.8%, 90 mẫu khác hash ens5c4, TB 3.68 s, max 12.69 s | V-seen chuẩn vn−vc +1.88; ASR −0.48; T5n−T5 −0.09 | **67.65** (+0.42, tốt nhất) | 15/11: 1/3 |
| 5 | ens7 (15/11, giờ portal 14/11 13:22) | LEAD cx + cx2 + cx3 + cx4(E1) + e1 + dx + d1(E1D); G5 qua; một mình TB 4.14 s, max 10.07 s; 104 mẫu khác ens5c4 | V-seen ASR T7−T5 +1.13 | 66.91 (−0.32) | 2/6 |
| 2 | ens5c4 (14/11, giờ portal 13/11 15:24) | bỏ phiếu từng bước LEAD cx (p1+c4all E1P) + cx2 (dx+c4all) + cx3 (d1 E1D+c4all) + e1 + dx | V-new 98.58 (KHÔNG sạch: holdout nằm trong c4all); bằng chứng sạch là vb/vc vòng 1 | **67.23** (+2.53) | 1/3 |
- Người dùng 14/11 22:35 (chat): "cái nào đang làm thì cứ xong rồi nộp" → ens5n (vòng 7, ghi chú "Tính:") được nộp khi cn/cn2/cn3 xong và qua kiểm tra kỹ thuật, kể cả khi G8' không qua (ghi rõ trạng thái cổng cạnh điểm). Đây là quyết định của người dùng, không phải duyệt của lead.
- Người dùng 14/11 ~22:40 (chat): qua ngày mới (15/11) có **3 lượt nộp**; **KPI mới là 80** điểm public.
- Người dùng 15/11 chiều (chat): cấp thêm 2 lượt nộp; lượt 1 = ens5zr (LEAD cz + cz2 + cz3 + e1 + dx, ASR gip_final_r42 train lại), lượt 2 người dùng tự quyết. 04:15-04:20 giờ molab: acc2 asrfinal r42 rồi cz3, acc3 cz (resume ckpt_cz), acc1 cz2.
| 9 | **ens5zr** (15/11, giờ portal 15/11 22:39) | LEAD cz + cz2 + cz3 (= cx/cx2/cx3 + c5all, KHÔNG ghi chú Tính:) + e1 + dx, ASR gip_final_r42 train lại, max_tokens 640; lượt thêm người dùng cấp; kiểm tra: 634 dòng, 0 trùng, rỗng 39, hỏi lại 15.0%, 129 mẫu khác hash ens5nr, TB 3.55 s, max 9.34 s | G10 trượt (V-new2 +5.9) nhưng người dùng chọn nộp | **70.03** (+1.63, tốt nhất) | lượt thêm 1/2 |
| 10 | **ens5zx4** (16/11 02:00) | ens5zr thay ghế e1 bằng cx4 (E1); 634 dòng, rỗng 38, hỏi lại 15.3%, 47 mẫu khác hash ens5zr, TB 3.57 s, max 9.8 s | lượt dò H1 | **69.55** (−0.48) | 16/11 1/5 |
| 11 | **ens5zd3** (16/11 06:03) | ens5zr + LIFEMATE_EMPTY_RETRY=1 (Đ3); 634 dòng, rỗng 39, hỏi lại 15.6%, 20 mẫu khác hash, TB 3.63 s, max 9.9 s | lượt dò Đ3 | **69.68** (−0.35) | 16/11 2/5 |
| 12 | **ens5wz** (16/11 06:47) | LEAD cw (cn+c5all) + cz2 + cw3 (cn3+c5all) + e1 + dx, ASR r42; 634 dòng, rỗng 37, hỏi lại 13.6%, 81 mẫu khác hash ens5zr, TB 3.79 s, max 10.0 s | H2 dò | **68.87** (−1.16) | 16/11 3/5 |
| 13 | **ens5zr_rep** (16/11 08:11) | chạy lại đúng cấu hình ens5zr (= cấu hình trong Docker 1); 15 hash / 32 tool_calls khác file 70.03 do vLLM không tất định; TB 3.53 s, max 8.6 s | kiểm độ lặp lại | **70.15** (+0.12, tốt nhất) | 16/11 4/5 |
| 14 | **ens5z5** (16/11 15:24) | ens5zr thay dx bằng cz5 (cx2 + c5all_e1p, seed 1234); 634 dòng, rỗng 39, hỏi lại 17.0% (zr 17.2%), 104 mẫu khác tool_calls ens5zr, TB 3.52 s, max 8.5 s | lượt 5, cấu hình Docker 2 | **69.91** (−0.24 so với 70.15) | 16/11 5/5 |

## Docker
| Bản | File | MD5 | Link Drive (anyone with link) | Trạng thái |
|---|---|---|---|---|
| ens5zr 70.03 | zac2026_WinOrWin.tar.gz, 17,393,339,587 byte, image zac2026_lifemate_winorwin:v1 (51.9 GB) | ef230d9a8d374c9c9ed7150333bd5286 | https://drive.google.com/open?id=1cINPJTjXl39rn7wTIRX9TFLqrKapz4Jt | sẵn sàng nộp form Test Solution; md5 Drive khớp file gốc |
| ens5z5 69.91 (Docker 2) | ZAC2026_WinOrWin_v2/zac2026_WinOrWin.tar.gz, 17,393,184,995 byte, image e373f9881e34 (nhánh best_baseline ens5z5 @77aa9bc) | 447e66610cf88885f5c8749c61d61fb0 | https://drive.google.com/open?id=1_I2cXXCWWs_9ifAr7ts-AK2H7Is7jw6_ | ĐÃ XOÁ khỏi Drive 16/11 ~17:00 theo yêu cầu người dùng (vào thùng rác Drive); file gốc còn ở homeserver ~/zac/v2 |

Ghi chú 16/11 08:15: Docker 1 (ens5zr) đúng cấu hình đã cho 70.03 và 70.15 khi chạy lại; nhiễu chạy lại ~±0.15. Không có bản mới nào vượt nên không đóng Docker 2.
Ghi chú 16/11 15:25: người dùng yêu cầu đóng Docker 2 = ens5z5 song song (bất kể điểm lượt 5); build trên homeserver ~/zac/docker2.sh, upload gdrive:ZAC2026_WinOrWin_v2. ens5z5 public 69.91 < 70.15, khuyến nghị nộp Docker 1.
Ghi chú 16/11 ~16:50: theo yêu cầu người dùng, đã NỘP Docker 1 (ens5zr) qua form Solution Submission: link dạng https://drive.google.com/file/d/1cINPJTjXl39rn7wTIRX9TFLqrKapz4Jt/view (portal không nhận dạng open?id=), md5 ef230d9a8d374c9c9ed7150333bd5286; portal báo "Solution uploaded successfully!", còn 1/2 lượt Docker. Không nộp Docker 2 sau đó (lượt cuối mới được tính).

## Vòng private (20/11/2026)
| # | Bản | Ghi chú | Private |
|---|---|---|---|
| P1 | **priv_ens5zr** (20/11 12:55) | đúng cấu hình Docker 1 (ens5zr: ASR r42, LEAD cz + cz2 E1P + cz3 E1D + e1 E1 + dx E1P), chạy trên molab acc1 (RTX PRO 6000) bằng `SPLIT=private_test ... p1_repro.sh predict` (tải zip thẳng từ BTC); 625 dòng, 0 trùng, zaic_tools validate 0 lỗi schema, rỗng 13, hỏi lại 18.2%, TB 4.48 s, max 11.1 s; file submissions/priv_ens5zr/submission.jsonl | **59.22** (còn 1/2 lượt private; lời giải đóng băng nên chỉ nộp 1 lần theo người dùng) |
