# NCKH-UTH: MorphoMoLE-SAM

## Mục tiêu nghiên cứu (chốt ngày 08/12/2026)

Đề xuất một phương pháp phân đoạn **ổ gà** đạt **SOTA** (tốt hơn các phương pháp đã công bố) trên các bộ dữ liệu ổ gà.
Sau đó chạy trên các bộ còn lại (gồm cả vết nứt) để chứng minh phương pháp hiệu quả trên nhiều bộ.
Phương pháp khởi điểm là MorphoMoLE-SAM: SAM ViT-B + hỗn hợp chuyên gia LoRA, định tuyến theo hình thái. Phương pháp được phép thay đổi nếu phân tích kết quả cho thấy cần.

## Quy trình làm việc

Làm **lần lượt từng bộ dữ liệu**. Với mỗi bộ:
1. Tra cứu kết quả SOTA đã công bố trên bộ đó: phương pháp, chỉ số, phép chia.
2. Chạy nhiều phương pháp so sánh và phương pháp đề xuất, lấy kết quả sơ bộ (1 seed).
3. Phân tích kết quả: ảnh sai, mức dùng chuyên gia, so với SOTA. Cải tiến phương pháp nếu cần, lặp lại.
4. Chốt bằng 3 seed và khoảng tin cậy bootstrap theo nhóm.

Phương pháp được thiết kế và cải tiến chủ yếu trên **bộ 1 (Indonesia)**. Từ bộ 2 trở đi chỉ chạy lại phiên bản đã chốt.
Nếu một bộ sau lộ ra điểm yếu và phải sửa phương pháp, thì **chạy lại các bộ trước** bằng phiên bản mới.

Thứ tự 7 bộ (ổ gà trước, vết nứt sau):
1. Indonesia
2. Pothole-600
3. PothRGBD
4. CRACK500
5. DeepCrack
6. CFD
7. GAPs384

Đã loại CrackTree260/200 vì nhãn chỉ là đường tâm. Chi tiết dữ liệu xem `data/README.md`; lộ trình xem `plan.md`.

## Quy tắc trung thực (bắt buộc)

- Mọi lựa chọn (cải tiến, siêu tham số, ngưỡng, epoch) chỉ dựa trên **tập val**. Không chỉnh theo tập test. Tập test chỉ để báo cáo.
- Chỉ tuyên bố "tốt hơn" khi KTC 95% bootstrap theo nhóm của ΔIoU nằm hoàn toàn trên 0. So với SOTA đã công bố, phải dùng cùng phép chia và cùng chỉ số; nếu không cùng thì ghi rõ.
- Kết quả xấu cũng ghi lại trong nhật ký của `plan.md`, không giấu.

## Quy ước kỹ thuật

- **Không tự chạy `git commit` hay `git push`.** Viết sẵn lệnh git để người dùng tự sao chép và chạy.

- Code nằm trong `morphomole-sam/`. Chạy trên Kaggle bằng một notebook duy nhất, chỉ đổi `SESSION`. Lệnh của từng phiên nằm trong `morphomole-sam/kaggle_session.py`.
- Tên phiên `rXsY`: X là số thứ tự bộ dữ liệu (1–7), Y là bước trong bộ đó (xem `plan.md`).
- Kết quả tải về đặt tại `results/<SESSION>/`. Gộp bằng `python morphomole-sam/summarize.py results`.
- `data/`, `results/`, `*.tex`, `*.pdf`, `fonts/`, `figures/` không đẩy lên GitHub.
- Đề cương: `de-cuong-nckh-uth.tex` (XeLaTeX qua Tectonic). Không chèn LaTeX qua heredoc của Bash, vì `\\` bị hỏng; dùng công cụ Edit/Write.
- Văn bản tiếng Việt, xưng "tác giả" (đề tài một tác giả). Bản dự thi không được ghi tên tác giả hay tên trường.
