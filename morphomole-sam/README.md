# MorphoMoLE-SAM

Phân đoạn vết nứt và ổ gà mặt đường bằng Segment Anything (SAM ViT-B) với hỗn hợp chuyên gia LoRA
định tuyến theo hình thái. Mã nguồn cho đề tài NCKH sinh viên.

## Cấu trúc
| Tệp | Nội dung |
|---|---|
| `morphomole/model.py` | SAM + LoRA đơn / MoLE, bộ định tuyến, đặc trưng Hessian–Gabor, các cấu hình |
| `morphomole/data.py` | Dò và chuẩn bị CRACK500, bộ video ổ gà Indonesia; nhãn định tuyến theo độ dày mask |
| `morphomole/losses.py` | BCE + Dice, clDice, loss định tuyến, loss cân bằng tải |
| `train.py` | Luồng A: huấn luyện một cấu hình, chọn ngưỡng trên val, đánh giá test, đo chi phí, lưu `weights.pt` |
| `predict.py` | Luồng B: suy luận trên ảnh / thư mục / video, chồng mask nứt và ổ gà, bản đồ chuyên gia |
| `run_pilot.py` | Chạy thử: chuẩn bị dữ liệu, chia các cấu hình cho các GPU, gộp kết quả |
| `summarize.py` | Bảng kết quả, bootstrap 95% theo nhóm (ảnh gốc / video), mức dùng chuyên gia |
| `tools/make_kernel.py` | Đóng gói mã thành kernel Kaggle |

## Cấu hình chạy thử (cùng ngân sách hạng LoRA = 20 trên qkv của 6 block cuối)
| Tên | Mô tả | Câu hỏi |
|---|---|---|
| `lora` | LoRA đơn r = 20 | RQ1 |
| `mole_noroute` | LoRA chung r = 8 + 3 chuyên gia r = 4, router có đặc trưng hình thái, không có L_route | RQ2 |
| `mole_nomorph` | Như trên, có L_route, router không dùng đặc trưng Hessian/Gabor | RQ2 |
| `morphomole` | Phương pháp đầy đủ | RQ1, RQ2 |

Thiết lập chung: SAM ViT-B, ảnh 512×512, đóng băng patch embedding + 6 block đầu, tinh chỉnh 6 block cuối với
learning rate gốc × 0,1, AdamW 3e-4, batch 4, fp16, flip/xoay 90°. Số epoch tự chọn theo ngân sách thời gian.
Ngưỡng nhị phân chọn trên val (0,05–0,95), giữ cố định khi chấm test. Chỉ số chính: IoU lớp hư hỏng trên test,
gộp trên toàn tập (ΣI/ΣU).

## Chạy
```bash
python tests/smoke_test.py                       # kiểm tra trên CPU với dữ liệu giả
python tools/make_kernel.py --dataset crack500   # cần ~/.kaggle/kaggle.json
kaggle kernels push -p kaggle/crack500

# Huấn luyện một cấu hình trên dữ liệu đã chuẩn bị (thư mục do morphomole.data.prepare ghi)
python train.py --data prepared/crack500 --kind crack --config morphomole \
    --ckpt sam_vit_b_01ec64.pth --out results/crack500/morphomole --time_budget_min 60

# Suy luận (ngưỡng t* lấy từ weights.pt); hai mô hình chồng lên cùng khung hình video
python predict.py --weights results/crack500/morphomole/weights.pt results/indonesia/morphomole/weights.pt \
    --ckpt sam_vit_b_01ec64.pth --input xe_may.mp4 --every 15 --out du_doan --gates
```
`weights.pt` chỉ chứa phần được huấn luyện (fp16, khoảng 95 MB), nên khi suy luận vẫn cần checkpoint SAM gốc.

## Dữ liệu
- CRACK500 (Yang và cs., 2019), bản Kaggle `vangiap/crack500-dataset`.
- Pothole video dataset (Ihsan, Amrizal, Harjoko, Data in Brief 53, 2024), Mendeley Data 10.17632/5bwfg4v4cd.3.
  Lấy khung 0, 8, …, 40 của mỗi video (6 khung/video), giữ phép chia 372/124/123 video.

Thư mục `morphomole/sam/` chứa mã SAM của Meta (Apache 2.0), xem `NOTICE.md`.
