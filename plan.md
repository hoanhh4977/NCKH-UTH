# Lộ trình chạy thực nghiệm trên Kaggle

Tên phiên: **rXsY** = vòng X, phiên Y. Mỗi phiên là **một notebook Kaggle chạy một lần** (Save & Run All), trên GPU T4 x2.
Các vòng đi theo đúng thứ tự trong đề cương: chạy thử → RQ1/RQ2 đủ 3 seed → RQ3 → so sánh baseline → ablation thêm → nghiên cứu điển hình.

Mốc cuối: nộp bài vòng loại 24–26/02/2027. Kế hoạch dưới đây dồn thực nghiệm vào trước 31/01/2027 để còn thời gian viết bài, làm poster và nghỉ Tết (06/02/2027).

Hạn mức GPU Kaggle khoảng **30 giờ/tuần**. Ước tính giờ của từng phiên dưới đây dựa trên giả định mỗi cấu hình chạy khoảng 1 giờ. **Sau vòng 1 phải sửa lại** theo thời gian đo được.

---

## 0. Cách chạy một phiên: một notebook dùng chung, chỉ đổi `SESSION`

Dùng **một notebook duy nhất** (ví dụ `NCKH-UTH`) cho mọi phiên. Lệnh của từng phiên nằm sẵn trong
`morphomole-sam/kaggle_session.py`, nên khi plan thay đổi chỉ cần sửa file đó và `git push`, không phải sửa notebook.

**Thiết lập một lần:** cột phải **Accelerator = GPU T4 x2**, **Internet = On**, **+ Add Input** → `vangiap/crack500-dataset`.
Bộ Indonesia không cần Input, code tự tải.

**Ô 0** (chỉ sửa dòng này mỗi lần chạy):
```python
# Các phiên: smoke, r1s1, r1s2, r2s1, r2s2, r3s1, r3s2, r3s3, r3s4  (xem đủ bằng: !python kaggle_session.py --list)
SESSION = "r1s2"
```

**Ô 1** (không đổi):
```python
%cd /kaggle/working
!rm -rf NCKH-UTH
!git clone https://github.com/hoanhh4977/NCKH-UTH.git
%cd NCKH-UTH/morphomole-sam
!git log --oneline -1
!nvidia-smi
```

**Ô 2** (không đổi):
```python
!python kaggle_session.py {SESSION}
```

Mỗi lần chạy:
1. Sửa `SESSION` ở ô 0. Muốn kiểm tra nhanh sau khi sửa code: đặt `SESSION = "smoke"` và chạy trong cửa sổ đang mở (vài phút).
2. **Save Version → Save & Run All (Commit)**. Không chạy phiên dài trong cửa sổ đang mở, vì tắt trình duyệt là mất phiên.
3. Chạy xong: tab **Output** → thư mục `<SESSION>/results/` → tải về, đặt vào `NCKH-UTH/results/<SESSION>/`.
   Trong thư mục phiên còn có `SESSION.txt` ghi commit code đã dùng.
4. Ghi vào **Nhật ký chạy** ở cuối file này.

Phiên chưa có code (r4, r5, r6) sẽ báo "chưa chạy được" và dừng ngay, không tốn giờ GPU.
Muốn chạy hai phiên song song thì mở thêm notebook thứ hai (Copy & Edit) với `SESSION` khác.
Lệnh viết tay ở các vòng bên dưới là chi tiết của từng phiên, để tham khảo; `kaggle_session.py` chạy đúng các lệnh đó.

Gộp kết quả của mọi phiên đã tải về (chạy trên máy, trong thư mục `morphomole-sam`):
```powershell
python summarize.py ..\results
```
Lệnh này tạo `results/results.md`: trung bình ± độ lệch chuẩn qua các seed, và ΔIoU kèm khoảng tin cậy 95% so với MorphoMoLE-SAM.

Ký hiệu `E_crack`, `E_indo` bên dưới là số epoch chốt sau vòng 1 (xem mục G1). Khi chốt, sửa `EPOCHS` ở đầu `kaggle_session.py`.

---

## Vòng 1. Chạy thử (mục III "Chạy thử và chốt quy mô")

Mục tiêu: đo chi phí thật và có số liệu sơ bộ cho Bảng `tab:pilot` trong đề cương. Gồm 4 cấu hình, 1 seed, số epoch tự chọn theo thời gian.

| Phiên | Bộ | Lệnh ô 3 | Ước tính |
|---|---|---|---|
| **r1s1** | CRACK500 | `!python run_pilot.py --dataset crack500 --src /kaggle/input --prep /tmp/prepared --total_min 150` | ~2,7 giờ |
| **r1s2** | Indonesia | `!python run_pilot.py --dataset indonesia --src /tmp/indonesia_raw --prep /tmp/prepared --total_min 150` | ~2,8 giờ |

Hai phiên chạy song song được.

### G1. Cổng quyết định sau vòng 1

- [ ] Cả 8 lần chạy đều `exit 0`. Lần nào lỗi thì gửi `log.txt` của lần đó cho Claude.
- [ ] Đọc `results.md` của mỗi phiên, ghi lại:
  - số epoch đã chạy của `morphomole`: đó là **E_crack** và **E_indo**;
  - số phút/epoch và bộ nhớ đỉnh.
- [ ] Điền Bảng `tab:pilot` trong đề cương (Claude làm khi có file kết quả).
- [ ] Xem ma trận "Mức dùng chuyên gia". Kỳ vọng: patch *mảnh* dùng E1 nhiều nhất, patch *khối* dùng E2 nhiều nhất.
- [ ] Quyết định quy mô: lấy phút/epoch × số lần chạy của các vòng sau, so với hạn mức 30 giờ/tuần. Nếu vượt, cắt theo thứ tự: bộ mở rộng → backbone ViT-L/SAM 2 → độ phân giải 1024 → bớt baseline.
- [ ] Nếu MorphoMoLE-SAM **không hơn** LoRA đơn: vẫn đi tiếp vòng 2, vì 1 seed chưa đủ để kết luận. Ghi nhận trung thực, không chỉnh tham số dựa trên tập test.

---

## Vòng 2. RQ1 và RQ2 đủ 3 seed

Seed 0 lấy lại từ vòng 1. Vòng này chạy thêm seed 1 và 2, **cố định số epoch** để các seed so sánh được với nhau.

| Phiên | Bộ | Lệnh ô 3 | Ước tính |
|---|---|---|---|
| **r2s1** | CRACK500 | `!python run_pilot.py --dataset crack500 --src /kaggle/input --prep /tmp/prepared --seeds 0,1,2 --total_min 600 --train_args="--min_epochs 16 --max_epochs 16"` | ~5,5 giờ |
| **r2s2** | Indonesia | `!python run_pilot.py --dataset indonesia --src /tmp/indonesia_raw --prep /tmp/prepared --seeds 0,1,2 --total_min 600 --train_args="--min_epochs E_indo --max_epochs E_indo"` | ~5,5 giờ |

Nhớ thay `E_indo` bằng số thật sau r1s2. **E_crack = 16** (r1s1 chạy 15–18 epoch; IoU val gần như không tăng sau epoch 8).

**CRACK500 chạy lại cả seed 0** (`--seeds 0,1,2`): r1s1 chạy bằng code cũ, gộp ảnh theo *ngày chụp* (chỉ 9 nhóm), vì tên tệp trên Kaggle có tiền tố `CRACK500_`. Lỗi đã sửa ở commit 25198b2. Phép chia train/val vì vậy có thể khác, nên mọi seed ở vòng 2 phải chạy cùng code mới. Kết quả r1s1 vẫn dùng được cho bảng chạy thử (IoU, chi phí), nhưng không dùng khoảng tin cậy của nó.

**Kết quả dùng cho:** trả lời RQ1 và RQ2 (Bảng `tab:rq`), với 3 seed và KTC 95% bootstrap theo nhóm.

---

## Vòng 3. RQ3: mức đóng băng và hạng LoRA

Chỉ chạy cấu hình `morphomole`, seed 0. Những biến thể có KTC chứa 0 so với cấu hình tốt nhất sẽ được chạy thêm seed 1, 2 ở phiên r3s5 và r3s6.

| Phiên | Bộ | Nội dung | Ước tính |
|---|---|---|---|
| **r3s1** | CRACK500 | Đóng băng N ∈ {0, 4, 8, 12}; thêm "đóng băng toàn bộ trọng số gốc, chỉ học LoRA" (kiểu CrackSAM) | ~3,5 giờ |
| **r3s2** | Indonesia | Như r3s1 | ~3,5 giờ |
| **r3s3** | CRACK500 | Hạng LoRA chung r ∈ {4, 16, 32, 64}, chuyên gia r/2; cấu hình full (N = 0, r = 64/32) | ~4 giờ |
| **r3s4** | Indonesia | Như r3s3 | ~4 giờ |
| r3s5, r3s6 | hai bộ | Thêm seed 1, 2 cho các biến thể cần kết luận | tùy |

Ô 3 của **r3s1** (với r3s2: đổi `crack500` thành `indonesia`, `/kaggle/input` thành `/tmp/indonesia_raw`, `E_crack` thành `E_indo`):
```python
E = "--min_epochs E_crack --max_epochs E_crack"
!python run_pilot.py --dataset crack500 --src /kaggle/input --prep /tmp/prepared --configs morphomole --n_freeze 0,4,8,12 --total_min 600 --train_args="{E}"
!python run_pilot.py --dataset crack500 --src /kaggle/input --prep /tmp/prepared --configs morphomole --n_freeze 0 --total_min 300 --train_args="{E} --base_lr_mult 0"
```

Ô 3 của **r3s3** (r3s4 đổi tương tự):
```python
E = "--min_epochs E_crack --max_epochs E_crack"
for r in [4, 16, 32, 64]:
    !python run_pilot.py --dataset crack500 --src /kaggle/input --prep /tmp/prepared --configs morphomole --total_min 300 --train_args="{E} --r_shared {r} --r_exp {r//2}"
!python run_pilot.py --dataset crack500 --src /kaggle/input --prep /tmp/prepared --configs morphomole --n_freeze 0 --total_min 300 --train_args="{E} --r_shared 64 --r_exp 32"
```

Lưu ý: N = 0 (tinh chỉnh cả 12 block) tốn bộ nhớ nhất. Nếu báo `CUDA out of memory`, thêm `--bs 2` vào `train_args` và ghi lại trong nhật ký.

---

## Vòng 4. So sánh với các phương pháp đã công bố (Bảng `tab:base`)

> **Chưa chạy được:** cần thêm `baselines.py`. Claude viết và kiểm thử trước khi bắt đầu vòng này. Mọi baseline sẽ dùng chung dữ liệu đã chuẩn bị, cách chọn ngưỡng và mã đánh giá với `train.py`.

Chạy 1 seed trước. Ba baseline mạnh nhất mỗi bộ được chạy đủ 3 seed ở r4s7 và r4s8.

| Phiên | Bộ | Phương pháp | Ước tính |
|---|---|---|---|
| **r4s1** | CRACK500 | U-Net, DeepLabV3+ (ResNet-101), SegFormer-B2, SegFormer-B5 | ~4 giờ |
| **r4s2** | CRACK500 | DeepCrack, CT-CrackSeg, SCSegamba, YOLO11-seg | ~4 giờ |
| **r4s3** | CRACK500 | CrackSAM-LoRA, TopoLoRA-SAM | ~2,5 giờ |
| **r4s4–r4s6** | Indonesia | Như r4s1–r4s3 | ~10 giờ |
| r4s7, r4s8 | hai bộ | Seed 1, 2 cho ba baseline mạnh nhất | ~8 giờ |

Rủi ro: SCSegamba cần biên dịch thư viện Mamba trên Kaggle. Nếu không cài được sau một phiên thử, ghi rõ lý do và chỉ dẫn số đã công bố, không chạy lại.

---

## Vòng 5. Ablation còn lại (mục "Ablation study")

> **Chưa chạy được:** cần bổ sung code cho số chuyên gia K khác 3, bỏ chuyên gia nhiễu, tắt clDice, và ảnh 1024. Claude làm trước vòng này.

| Phiên | Bộ | Nội dung | Ưu tiên |
|---|---|---|---|
| **r5s1** | CRACK500 | Bỏ chuyên gia nhiễu; K ∈ {1, 2, 4}; bỏ clDice | Cao |
| **r5s2** | Indonesia | Bỏ chuyên gia nhiễu; K ∈ {1, 2, 4} | Cao |
| **r5s3** | hai bộ | Độ phân giải 1024 (batch nhỏ hơn) | Trung bình |
| **r5s4** | hai bộ | Backbone ViT-L, SAM 2 Hiera | Thấp, cắt đầu tiên nếu thiếu giờ |

---

## Vòng 6. Nghiên cứu điển hình TP.HCM

Việc của bạn trước vòng này: quay video bằng điện thoại gắn trên xe máy, bật GPS, làm mờ mặt người và biển số. Sau đó tải video lên Kaggle dưới dạng **Dataset riêng tư**.

| Phiên | Nội dung | Ước tính |
|---|---|---|
| **r6s1** | Chạy `predict.py` với mô hình nứt tốt nhất và mô hình ổ gà trên video TP.HCM | ~0,5 giờ |

Chuẩn bị Input cho r6s1:
- dataset video của bạn;
- **Output của các notebook chứa `weights.pt` cần dùng**: + Add Input → Your Work → chọn notebook. Seed 0 nằm ở r1s1, r1s2; seed 1 và 2 nằm ở r2s1, r2s2.

Chọn seed theo **IoU trên tập val** (`val_IoU_at_threshold` trong `metrics.json`), không chọn theo tập test.

Ô 3 (ví dụ dùng seed 0; sửa đường dẫn cho đúng tên Input):
```python
!curl -sSL -o /tmp/sam_vit_b.pth https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
!python predict.py --ckpt /tmp/sam_vit_b.pth \
    --weights /kaggle/input/<r1s1>/results/crack500_morphomole_N6_s0/weights.pt \
              /kaggle/input/<r1s2>/results/indonesia_morphomole_N6_s0/weights.pt \
    --input /kaggle/input/<video-tphcm>/video1.mp4 --every 15 --out /kaggle/working/tphcm --gates
```

---

## Vòng 7 (tùy chọn). Bộ dữ liệu mở rộng

Chỉ làm khi vòng 1–5 đã xong và còn giờ GPU. Thứ tự: DeepCrack → CFD → GAPs384 → Pothole-600 → PothRGBD (CrackTree260 đã loại vì nhãn chỉ là đường tâm). Mỗi bộ phải được xác minh tệp, nhãn và phép chia trước (Bảng `tab:data`). Mỗi bộ cần code đọc dữ liệu riêng.

---

## Lịch dự kiến

| Tuần | Thời gian | Phiên | Giờ GPU ước tính | Việc trên máy |
|---|---|---|---|---|
| 1 | 07–13/12/2026 | r1s1, r1s2 | ~6 | Điền `tab:pilot`, qua cổng G1 |
| 2 | 14–20/12 | r2s1, r2s2 | ~9 | Claude viết `baselines.py` |
| 3 | 21–27/12 | r3s1 – r3s4 | ~15 | |
| 4 | 28/12 – 03/01/2027 | r4s1 – r4s3, r3s5–r3s6 nếu cần | ~15 | Quay video TP.HCM |
| 5 | 04–10/01 | r4s4 – r4s6 | ~10 | Claude viết code ablation vòng 5 |
| 6 | 11–17/01 | r4s7, r4s8, r5s1, r5s2 | ~20 | |
| 7 | 18–24/01 | r5s3, r6s1, (r5s4) | ~10 | Hình định tính, bản đồ chuyên gia |
| 8 | 25–31/01 | dự phòng chạy lại | – | Viết phần Kết quả |
| 9–11 | 01–23/02 | – | – | Viết bài, poster, nghỉ Tết; nộp 24–26/02 |

---

## Nhật ký chạy

| Phiên | Ngày chạy | Version Kaggle | Trạng thái | Ghi chú (epoch, phút/epoch, lỗi, quyết định) |
|---|---|---|---|---|
| r1s1 | 08/12/2026 | NCKH-UTH (bản đầu) | xong | 15–18 epoch, ~2,9 phút/epoch, ~48 phút/cấu hình, bộ nhớ 3,8 GB. IoU test 0,661 cả 4 cấu hình, chưa khác biệt. Bootstrap chỉ 9 nhóm (lỗi tiền tố, đã sửa) |
| r1s2 | | | chưa chạy | |
| r2s1 | | | chưa chạy | |
| r2s2 | | | chưa chạy | |
| r3s1 | | | chưa chạy | |
| r3s2 | | | chưa chạy | |
| r3s3 | | | chưa chạy | |
| r3s4 | | | chưa chạy | |
