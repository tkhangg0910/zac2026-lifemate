# Kinh nghiệm thi challenge / competition

Rút ra từ Zalo AI Challenge 2026, track LifeMate, tháng 12/2026. So sánh bài của mình với poster của hai đội TrustedAI và OldSchool. Hai đội này đạt 82.76 và 77.75 public. Mình đạt 70.15 public và 59.22 private.
Các bài học được viết cho mọi cuộc thi. Phần "Ví dụ" là chuyện thật ở LifeMate, dùng để minh chứng.

## Checklist nhanh khi bắt đầu một cuộc thi

- [ ] Đo trần: chạy hệ thống với đầu vào hoàn hảo rồi so với đầu vào thật. Ghi lại điểm mất ở từng khâu.
- [ ] Dựng tập val. Kiểm điểm val có cùng chiều với leaderboard không.
- [ ] Giữ một tập "chưa thấy": domain, nguồn hoặc loại mẫu không có trong train.
- [ ] Đo nhiễu: chạy lại cùng một cấu hình 2 lần, ghi mức chênh.
- [ ] Lập bảng thí nghiệm: mỗi dòng đổi một thứ, ghi điểm val và điểm public.
- [ ] Lên kế hoạch dùng lượt nộp: mỗi lượt kiểm một giả thuyết lớn.
- [ ] Liệt kê tài nguyên: GPU, thời gian, API. Chọn hướng đi vừa sức.
- [ ] Đặt mốc chốt lời giải và đóng gói sớm, ít nhất 1 ngày trước hạn.

## A. Đo trước khi làm

### 1. Đo trần và đo khoảng hụt trước tiên
Chạy hệ thống với đầu vào "hoàn hảo", ví dụ nhãn gốc hoặc text đúng. So với kết quả khi chạy trên đầu vào thật. Khoảng chênh cho biết điểm đang mất ở khâu nào. Dồn sức vào khâu mất nhiều nhất.
- Ví dụ: OldSchool đo được agent chạy trên text ASR thấp hơn khoảng 10 điểm so với chạy trên text gốc. TrustedAI đo được nếu chọn đúng bản tốt hơn giữa 2 ASR thì WER giảm từ 5.27% còn 3.86%. Cả hai đội đều dồn lực vào ASR. Mình không đo khoảng hụt này nên đầu tư sai chỗ.

### 2. Tập val phải bám leaderboard, và phải biết mức nhiễu
- Kiểm xem val và leaderboard có tăng giảm cùng chiều không. Val không bám thì sửa val trước khi tin vào nó.
- Chạy lại cùng một cấu hình để đo nhiễu. Chênh lệch nhỏ hơn mức nhiễu thì coi như không có khác biệt.
- Ví dụ: OldSchool thấy tập val chung phân phối với train cho điểm lạc quan, còn tập "app chưa thấy" bám public hơn. Mình có cổng val báo trượt nhưng nộp lại tăng điểm, và chỉ biết nhiễu khoảng ±0.15 vào ngày cuối.

## B. Cách làm

### 3. Ưu tiên thay đổi cấu trúc hơn tinh chỉnh
Mỗi bước của hai đội top cộng từ 2 đến 14 điểm, và mỗi bước là một ý tưởng khác hẳn: thêm CoT, thêm bộ sửa đầu vào, thêm nguồn tín hiệu thứ hai, giới hạn độ dài suy nghĩ. Đổi seed, đổi trộn dữ liệu hay đổi một thành phần trong ensemble thường chỉ ra mức chênh ±0.5, gần với nhiễu.

### 4. Mỗi lần chỉ đổi một thứ, và ghi lại
- Một chuỗi thí nghiệm sạch cho biết cái gì thật sự có ích. Chuỗi đó cũng dùng thẳng làm báo cáo hoặc poster.
- Khi đọc biểu đồ thác nước, mỗi bước là mức tăng so với bước ngay trước. Đó không phải phần đóng góp độc lập. Không cộng dồn để gán công cho từng thành phần.

### 5. Lượt nộp dùng cho giả thuyết lớn
- Không dùng lượt nộp để dò những thay đổi nằm trong vùng nhiễu.
- Ví dụ: trong 5 lượt ngày cuối, 4 lượt cho kết quả chênh trong khoảng ±1 điểm và gần như không cho thêm thông tin.

## C. Dữ liệu và cách học

### 6. Chất lượng hơn số lượng, và kiểm bằng máy
- Dữ liệu tổng hợp chỉ có giá trị khi được kiểm tự động. Có thể chạy thử trên simulator, giải lại nhiều lần xem có ra cùng kết quả không, đối chiếu với đáp án, hoặc dùng một agent giải mù rồi so.
- Thêm dữ liệu không phải lúc nào cũng tốt hơn. Ví dụ: OldSchool tăng dữ liệu lên tập lớn nhất thì điểm giảm từ 75.27 xuống 73.8.
- Sinh dữ liệu theo từng batch nhỏ. Sau mỗi batch, đọc các mẫu trượt để sửa prompt và luật cho batch sau.

### 7. Dữ liệu chỉ có đáp án thì tạo thêm lời giải
- Dạy model các bước suy ra đáp án, không để nó học thuộc đáp án. Model tổng quát hoá tốt hơn khi gặp trường hợp lạ.
- Lời giải nên ngắn và theo một khuôn cố định, vì model nhỏ dễ rối khi gặp lời giải dài.
- Teacher không được thấy đáp án. Chỉ giữ lời giải nào tự dẫn tới đáp án đúng.
- Lấy đầu vào train giống đầu vào lúc thi, ví dụ có nhiễu thật. Nếu dùng output của một model khác làm đầu vào train thì lấy theo kiểu out-of-fold.

### 8. Đừng vứt thông tin quá sớm
- Giữ các phương án thay thế: n-best, nhiều nguồn, bản gốc trước khi sửa.
- Để khâu sau, nơi có nhiều ngữ cảnh hơn, đưa ra quyết định cuối.
- Ví dụ: TrustedAI đưa cả 2 bản ASR vào prompt. OldSchool đưa 8 bản n-best vào rewriter và giữ kèm bản gốc. Mình chỉ đưa 1 bản ASR.

### 9. Thử mẹo ở khâu chạy trước khi train lại
- Thử giới hạn độ dài suy nghĩ, so greedy với sampling, rút gọn prompt và mô tả tool. Các mẹo này rẻ và cho kết quả nhanh.
- Ví dụ: budget forcing của OldSchool cộng 2.5 điểm mà không phải train lại.

### 10. Kết hợp nhiều model theo cách rẻ
- Ensemble ở đầu ra tốn gấp nhiều lần tính toán và độ trễ.
- Gộp trọng số của nhiều adapter train từ cùng một model gốc thì chỉ tốn chi phí như chạy một model.
- Nên thử gộp trọng số trước khi chọn ensemble.

## D. Tổng quát hoá và tài nguyên

### 11. Điểm public không phải đích đến
- Luôn giữ một tập "chưa thấy" để đo khả năng tổng quát hoá.
- Tối ưu quá sát theo public dễ tụt điểm ở vòng private.
- Ví dụ: mình được 70.15 public nhưng chỉ 59.22 private. Mình không có điểm private của các đội khác để so.

### 12. Chọn hướng đi vừa sức với tài nguyên
- Đội có nhiều GPU mạnh làm được vòng sinh dữ liệu và train lặp nhiều lần.
- Với GPU miễn phí hay bị ngắt, nên ưu tiên ý tưởng rẻ nhưng tác động lớn.
- Tính cả thời gian dựng môi trường. Mỗi lần dựng lại máy có thể mất 1 đến 2 giờ.
- Đóng gói nộp bài, ví dụ build Docker, có thể mất vài giờ. Làm sớm.

### 13. Đo mức trần của teacher trước khi dùng nó
Chạy các teacher ứng viên trên tập val, cả với đầu vào sạch lẫn đầu vào có nhiễu. Teacher yếu sẽ đặt mức trần thấp cho chất lượng dữ liệu.

## Tóm gọn trong 3 câu
1. **Đo trước khi làm.** Biết điểm mất ở đâu, và biết val có đáng tin không.
2. **Đánh vào khâu mất nhiều điểm nhất bằng thay đổi lớn.** Đừng tinh chỉnh vụn trong vùng nhiễu.
3. **Kiểm dữ liệu bằng máy, và giữ lại thông tin không chắc chắn đến bước cuối.**
