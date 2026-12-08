# Lộ trình thực nghiệm

**Mục tiêu:** đề xuất phương pháp phân đoạn ổ gà đạt SOTA trên các bộ dữ liệu ổ gà, rồi chứng minh hiệu quả trên cả 7 bộ (xem `CLAUDE.md`).

**Cách làm:** đi lần lượt từng bộ dữ liệu. Bộ 1 là nơi chạy nhiều phương pháp, phân tích và cải tiến phương pháp. Các bộ sau chạy lại phiên bản đã chốt.

**Tên phiên `rXsY`:** X = số thứ tự bộ dữ liệu, Y = bước trong bộ đó.

| X | Bộ | Loại | Ghi chú |
|---|---|---|---|
| 1 | Indonesia | Ổ gà | Bộ chính để phát triển phương pháp |
| 2 | Pothole-600 | Ổ gà | Có nhiều kết quả đã công bố, dễ so SOTA |
| 3 | PothRGBD | Ổ gà | Chỉ dùng ảnh RGB; tự chia tập |
| 4 | CRACK500 | Nứt | Có sẵn trên Kaggle |
| 5 | DeepCrack | Nứt | |
| 6 | CFD | Nứt | Nhỏ (118 ảnh) |
| 7 | GAPs384 | Nứt | Vết nứt rất nhỏ (0,4% ảnh); tự chia tập |

---

## 0. Cách chạy một phiên trên Kaggle

Dùng **một notebook duy nhất**. Lệnh của từng phiên nằm trong `morphomole-sam/kaggle_session.py`.

**Thiết lập một lần:**
- Cột phải: **Accelerator = GPU T4 x2**, **Internet = On**.
- **+ Add Input**: `vangiap/crack500-dataset` và dataset dữ liệu riêng của bạn (xem mục "Đưa dữ liệu lên Kaggle").

**Ô 0** (chỉ sửa dòng này):
```python
SESSION = "r1s2"   # xem các phiên: !python kaggle_session.py --list
```

**Ô 1:**
```python
%cd /kaggle/working
!rm -rf NCKH-UTH
!git clone https://github.com/hoanhh4977/NCKH-UTH.git
%cd NCKH-UTH/morphomole-sam
!git log --oneline -1
!nvidia-smi
```

**Ô 2:**
```python
!python kaggle_session.py {SESSION}
```

**Mỗi lần chạy:**
1. Sửa `SESSION`.
2. **Save Version → Save & Run All**.
3. Tải `<SESSION>/results/` trong Output về, đặt vào `NCKH-UTH/results/<SESSION>/`.
4. Báo Claude để phân tích, rồi ghi vào **Nhật ký** cuối file này.

Phiên chưa có code sẽ báo "chưa chạy được" và dừng ngay, không tốn giờ GPU.

**Đưa dữ liệu lên Kaggle:**
- Indonesia: code tự tải từ Mendeley, không cần upload.
- CRACK500: có sẵn trên Kaggle.
- 5 bộ còn lại: upload thư mục `data/<bộ>` thành **một Kaggle Dataset riêng tư** (Create → New Dataset), rồi Add Input vào notebook. Claude sẽ hướng dẫn khi tới bộ đó.

---

## Các phương pháp so sánh

| Nhóm | Phương pháp | Chạy trên |
|---|---|---|
| CNN | U-Net, DeepLabV3+ (ResNet-101) | Mọi bộ |
| Transformer | SegFormer-B2, SegFormer-B5 | Mọi bộ |
| Thời gian thực | YOLO11-seg (gộp các thể hiện thành một mask) | Mọi bộ |
| SAM + PEFT | SAM + LoRA đơn (cùng ngân sách tham số với phương pháp đề xuất) | Mọi bộ |
| Chuyên cho ổ gà | Phương pháp SOTA đã công bố của từng bộ ổ gà (tìm ở bước s0), nếu có mã nguồn | Bộ 1–3 |
| Chuyên cho nứt | DeepCrack, CT-CrackSeg, SCSegamba, CrackSAM-LoRA, TopoLoRA-SAM | Bộ 4–7 |
| **Đề xuất** | **MorphoMoLE-SAM** và các biến thể ablation | Mọi bộ |

Phương pháp có mã nguồn công khai thì chạy lại với cùng phép chia và cùng mã đánh giá. Phương pháp không có mã nguồn thì chỉ dẫn số đã công bố và ghi rõ là số trích dẫn.

---

## Bộ 1: Indonesia (phát triển phương pháp)

| Phiên | Nội dung | Ai làm trước | Trạng thái code |
|---|---|---|---|
| r1s0 | Tra cứu kết quả đã công bố trên bộ Indonesia: phương pháp, chỉ số, phép chia | Claude (không dùng GPU) | – |
| r1s1 | Baseline nhóm CNN, Transformer, YOLO: U-Net, DeepLabV3+, SegFormer-B2/B5, YOLO11-seg | Claude viết `baselines.py` | Chưa có |
| **r1s2** | Họ SAM: LoRA đơn, MoLE không giám sát định tuyến, MoLE bỏ Hessian/Gabor, MorphoMoLE-SAM | – | **Sẵn sàng** (đang chạy) |
| r1s3 | Baseline SOTA chuyên cho ổ gà tìm được ở r1s0, nếu có mã nguồn | Claude | Chưa có |
| r1s4 trở đi | **Vòng cải tiến**: mỗi phiên thử một hoặc vài thay đổi phương pháp, so trên tập val | Claude đề xuất sau khi phân tích | Theo từng vòng |
| r1sA | Ablation trên phiên bản đã chốt: thành phần, mức đóng băng, hạng LoRA, số chuyên gia | Claude | Một phần đã có |
| r1sF | Chốt: phương pháp đề xuất và các baseline mạnh nhất, mỗi cấu hình 3 seed | – | Theo phiên bản đã chốt |

**Phân tích sau r1s1–r1s3 (Claude làm):**
- Bảng IoU, F1 của mọi phương pháp, xếp hạng; khoảng cách tới SOTA đã công bố.
- Ảnh sai nhiều nhất của phương pháp đề xuất so với baseline tốt nhất: bóng, nước đọng, ổ gà nhỏ, biên mờ, góc chụp.
- Mức dùng chuyên gia theo loại patch. Kiểm tra ngưỡng w0: ở bộ nứt, w0 = 5 làm gần hết vết nứt thành "khối".
- Từ đó đề xuất các thay đổi cho vòng cải tiến, kèm lý do và cách kiểm chứng.

**Vòng cải tiến (r1s4, r1s5, ...):**
- Mỗi thay đổi đều so với phiên bản trước trên **tập val**.
- Giữ thay đổi nếu IoU val tăng rõ (KTC bootstrap trên tập val nằm trên 0), không thì bỏ.
- Không xem tập test trong suốt vòng cải tiến. Tập test chỉ được chấm một lần ở r1sF.
- Mỗi vòng ghi vào nhật ký: thay đổi gì, vì sao, kết quả val.

**Điều kiện sang bộ 2:** phương pháp đề xuất đã chốt, và ở r1sF tốt hơn mọi baseline đã chạy (KTC trên 0). Nếu chưa đạt sau nhiều vòng cải tiến thì cùng quyết định: tiếp tục cải tiến hay chấp nhận kết quả và ghi trung thực.

---

## Bộ 2: Pothole-600

| Phiên | Nội dung |
|---|---|
| r2s0 | Tra cứu SOTA đã công bố trên Pothole-600 (phép chia chính thức 240/180/180) |
| r2s1 | Baseline CNN, Transformer, YOLO |
| r2s2 | Họ SAM và phương pháp đề xuất (phiên bản đã chốt ở bộ 1) |
| r2s3 | Baseline SOTA chuyên cho ổ gà, nếu có mã nguồn |
| r2sF | 3 seed cho phương pháp đề xuất và các baseline mạnh nhất |

Việc của Claude trước r2s1: code đọc Pothole-600. Việc của bạn: upload `data/pothole600` lên Kaggle.
Nếu phương pháp đề xuất kém hẳn ở bộ này: phân tích, sửa, rồi chạy lại bộ 1 (xem `CLAUDE.md`).

## Bộ 3: PothRGBD

Giống bộ 2 (r3s0 → r3sF). Việc thêm trước r3s1:
- chuyển đa giác YOLO thành mask;
- tự chia train/val/test với seed cố định, gom các ảnh chụp sát giờ thành một nhóm để tránh rò rỉ;
- công bố danh sách chia.

## Bộ 4–7: vết nứt (chứng minh tính tổng quát)

| Bộ | Phiên | Lưu ý |
|---|---|---|
| 4. CRACK500 | r4s0 → r4sF | Phép chia chính thức. Bản Kaggle thiếu 5 ảnh test so với danh sách chính thức. Đã có kết quả chạy thử cũ ở `results/pilot_crack500/` (họ SAM, 1 seed, code cũ) |
| 5. DeepCrack | r5s0 → r5sF | 300 train / 237 test có sẵn; tách val từ train theo nhóm ảnh gốc (tên `11215-1..15`) |
| 6. CFD | r6s0 → r6sF | Không có phép chia chính thức; dùng phép chia phổ biến trong các bài trước (tìm ở r6s0) |
| 7. GAPs384 | r7s0 → r7sF | Tự chia; đọc điều khoản của bộ GAPs gốc trước khi công bố |

Mỗi bộ gồm: s0 tra cứu SOTA, s1 baseline chung, s2 họ SAM và phương pháp đề xuất, s3 baseline chuyên cho nứt, sF 3 seed.

---

## Sau khi xong 7 bộ

- Bảng tổng hợp: phương pháp đề xuất so với SOTA trên từng bộ.
- Nghiên cứu điển hình TP.HCM: chạy `predict.py` trên video tự quay, dùng mô hình ổ gà tốt nhất và mô hình nứt tốt nhất.
- Cập nhật đề cương và viết bài.

---

## Nhật ký

| Phiên | Trạng thái | Kết quả, phân tích, quyết định |
|---|---|---|
| pilot_crack500 | xong | (Trước khi đổi kế hoạch; trước đây tên là r1s1.) Họ SAM trên CRACK500, 1 seed, 15–18 epoch, ~48 phút/cấu hình, 3,8 GB. IoU test ~0,661 cả 4 cấu hình, chưa khác biệt. Phát hiện 2 lỗi: gộp nhóm ảnh theo ngày (đã sửa) và w0 = 5 làm gần hết vết nứt thành "khối" (chờ xử lý trong vòng cải tiến) |
| r1s2 | đang chạy | |
