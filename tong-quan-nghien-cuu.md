# Tổng quan nghiên cứu: dataset, baseline, metric, SAM/LoRA (tổng hợp 02/12/2026)

Tổng hợp từ 4 sub-agent khảo sát song song. Ký hiệu: [KC] đã kiểm chứng qua nguồn; [CKC] chưa kiểm chứng. Nhiều mục chỉ đọc abstract. **Cần đối chiếu bài gốc trước khi trích dẫn.**

## 1. Dataset

### Vết nứt có mask pixel
| Bộ | Năm | Quy mô | Chia tập | Ghi chú | Nguồn |
|---|---|---|---|---|---|
| CRACK500 | 2019 | 500 ảnh ~2000×1500 | 250/50/200 (patch: 1896/348/1124) | Top-down, Mỹ; giấy phép chưa rõ | https://github.com/fyangneil/pavement-crack-detection |
| DeepCrack | 2019 | 537 ảnh 544×384 | 300/237 | Chỉ phi thương mại | https://github.com/yhlleo/DeepCrack |
| CFD | 2016 | 118 ảnh 480×320 | không chuẩn | Chỉ phi thương mại | https://github.com/cuilimeng/CrackForest-dataset |
| GAPs384 | 2019 | 384 ảnh 640×540 | thường chỉ test | Đức | https://arxiv.org/pdf/1901.06340 |
| CrackTree260/LS315/CRKWH100/Stone331 | 2012–2019 | 206–331 ảnh | test chéo bộ | | CrackCue https://arxiv.org/abs/2507.16851 |
| CrackSeg9k | 2022 | 9.255 (công khai 8.751) | 90/5/5 | Tổng hợp | https://arxiv.org/abs/2208.13054 |
| Khanhha (~11k) | – | 9.603/1.695 | | Dùng bởi CrackSAM | https://arxiv.org/abs/2312.04233 |
| OmniCrack30k | 2024 | ~30k, >20 nguồn | [CKC] | Đã có "Segment Any Crack" dùng | CVPRW 2024 |
| Pavementscapes | 2022 | 4.000 ảnh 1024×2048, 6 lớp mask | | Camera gắn xe, TQ | https://arxiv.org/pdf/2208.00775 |

### Ổ gà có mask
| Bộ | Quy mô | Ghi chú | Nguồn |
|---|---|---|---|
| Pothole-600 | 600 bộ RGB+disparity [CKC số lượng] | Stereo gắn xe | https://sites.google.com/view/pothole-600/dataset |
| Pothole video Indonesia (Data in Brief 2024) | 619 video × 48 frame, 1080×1080; chia 372/124/123 video | Đông Nam Á, gần VN nhất | https://data.mendeley.com/datasets/5bwfg4v4cd |
| PothRGBD (2025) | 1.000 cặp RGB-D; 844/156 | Có độ sâu | https://arxiv.org/pdf/2505.04207 |
| SHREC 2022 Pothole Mix | 3.836 train / 504 test | Có đội HCMUS | https://arxiv.org/abs/2205.13326 |

### Box
| Bộ | Quy mô | Ghi chú | Nguồn |
|---|---|---|---|
| RDD2022 | 47.420 ảnh, 6 nước, không VN; D00/D10/D20/D40 | Benchmark lớn nhất | https://arxiv.org/abs/2209.08538 |
| RDD2020 | 26.336 ảnh | | https://data.mendeley.com/datasets/5ty2wb6gvg/2 |
| CNRDD | 4.319 ảnh, 8 lớp, 3 mức nặng nhẹ | Không thấy link tải | https://mdpi.com/2076-3417/12/15/7594 |
| Ổ gà có nước (Dib 2023) | 713 ảnh, 1.152 ổ gà, CC BY 4.0 | Phần lớn có nước, chỉ có box | https://data.mendeley.com/datasets/tp95cdvgm8 |

### Việt Nam
- **Đoàn Văn Đông, ĐH GTVT TP.HCM (ETASR 2023):** 1.044 ảnh, box 3 lớp ổ gà/nứt/vá, YOLOv8 mAP50 ≈ 0,56. Dữ liệu chưa công bố. https://doi.org/10.48084/etasr.5890
- UAV ổ gà HCMUT (YOLOv5), dữ liệu không công khai.
- **Khoảng trống:** không có bộ công khai VN; không có ổ gà góc nhìn xe máy có mask; ổ gà có nước chỉ có box; không có nhãn "nguy hiểm với xe máy".

## 2. Baseline và kết quả đã công bố

### CRACK500 / DeepCrack (bảng trong SCSegamba, CVPR 2025, chia 7:1:2, 512px) https://arxiv.org/abs/2503.01113
| Phương pháp | Params/FLOPs | CRACK500 ODS/mIoU | DeepCrack ODS/mIoU |
|---|---|---|---|
| CTCrackSeg | 22.9M/39.5G | 0.6941/0.7591 | 0.8819/0.8925 |
| DTrCNet | 63.5M/123G | 0.7012/0.7627 | 0.8473/0.8661 |
| Crackmer | 5.9M/14.9G | 0.6933/0.7591 | 0.8712/0.8844 |
| SimCrack | 29.6M/287G | 0.7127/0.7715 | 0.8570/0.8744 |
| CSMamba | 36.0M/146G | 0.6931/0.7592 | 0.8738/0.8863 |
| MambaIR | 10.3M/47.3G | 0.7043/0.7663 | 0.8796/0.8907 |
| **SCSegamba** | 2.8M/18.2G | **0.7244/0.7778** | **0.8938/0.9022** |

### CrackSeg9k chia lại (CrackMamba, 448px) https://arxiv.org/abs/2410.19894
U-Net 76.29/70.38 · DeepLabV3-R101 79.04/74.67 · SwinUNet 78.79/74.36 · TransUNet 79.87/75.96 · Swin-UMamba 80.15/77.16 · CrackMamba 81.75/79.32 (mIoU/F1 %).

### CrackSAM (Khanhha, IoU lớp nứt; Road420/Facade390/Concrete3k là zero-shot) https://arxiv.org/abs/2312.04233
| Mô hình | Test | Road420 | Facade390 | Concrete3k |
|---|---|---|---|---|
| CrackSAM_adapter (9.1M tunable) | 0.6495 | 0.6149 | 0.4718 | 0.6718 |
| CrackSAM_LoRA (q,v r=4; 4.4M) | 0.6416 | 0.6222 | 0.4544 | 0.6798 |
| SegFormer MiT-B5 | 0.6484 | 0.5817 | 0.4622 | 0.6533 |
| DeepLabV3+ R101 | 0.6402 | 0.3827 | 0.4399 | 0.5791 |

**Nhận xét:** SAM+PEFT gần như không hơn SegFormer trong cùng phân phối; lợi thế nằm ở **tổng quát hóa chéo bộ**.

### Ổ gà mask
Pothole-600: GAL-DeepLabv3+ mIoU 61.51% (RGB) [CKC]. https://arxiv.org/abs/2112.13082

### RDD2022 box (F1, IoU>0,5, đúng lớp)
CRDDC'2022 hạng 1: 0.770 (ensemble YOLOv5/v7 + Cascade R-CNN Swin). ORDDC'2024: YOLOv7+CA ensemble F1 0.7027. https://arxiv.org/abs/2211.11362

### Baseline đề xuất chạy lại
Phân đoạn: U-Net, DeepLabV3+, SegFormer (B2/B5), DeepCrack, CT-CrackSeg, SCSegamba, CrackSAM_LoRA, (Mask2Former/nnU-Net). Phát hiện: YOLO11s/YOLOv8s, RT-DETR-R18.

## 3. SAM + LoRA: đã có gì, còn trống gì

**Đã có (không còn mới):** CrackSAM (SAM + adapter/LoRA), Segment Any Crack (chỉ tinh chỉnh normalization, OmniCrack30k F1 61.22), SECrackSeg (SAM2 Hiera + S-Adapter + Edge-Aware Attention; mIoU CFD 0.854, Crack500 0.838, DeepCrack 0.835 — https://www.mdpi.com/1424-8220/25/9/2642), Crack-EdgeSAM (YOLO box → EdgeSAM + ConvLoRA), SAM3-LoRA cho hư hỏng kết cấu, TopoLoRA-SAM (clDice, cho mạch máu), adapter wavelet/tần số (SAMwave, FSAM), chưng cất sang mô hình nhẹ.

**Khoảng trống:**
1. LoRA có điều kiện theo miền (quốc gia, ướt/khô) với router — chưa thấy cho mặt đường.
2. Prompt tự sinh dạng skeleton/đường từ tần số cao cho vết nứt mảnh (gần nhất: HFP-SAM cho sinh vật biển).
3. SAM 2 memory cho video xe máy (người dùng đã chọn ảnh đơn).
4. LoRA + loss tô-pô cho vết nứt (mới ở mức trung bình).
5. Đầu ra phụ mức nghiêm trọng end-to-end trên SAM+LoRA (hiện chỉ có pipeline rời).
6. Nhánh ổ gà có nước/phản xạ, hard negative (vạch kẻ, bóng).
7. Chưng cất giữ được prompt.
8. Bộ dữ liệu VN góc nhìn xe máy + benchmark chuyển miền.

**Cập nhật sau phản biện:** khoảng trống 2 và 4 gần như đã bị lấp (VesSAM skeleton prompt https://arxiv.org/pdf/2511.00981v1.pdf; TopoLoRA-SAM; Dual-level Adapter CVPR 2026 cho cấu trúc cong mảnh). Khoảng trống 5 có pipeline rời (arXiv 2611.16061, 2611.19737). MoE-LoRA trên SAM có cho y tế/đa phương thức (2412.04220, SegMoTE 2602.19213), chưa cho mặt đường.

### Ba kiến trúc ứng viên (từ agent phản biện)
- **A. SkelPrompt-SAM:** dense prompt skeleton tự sinh cho nứt + LoRA + clDice. Tính mới thấp (gần VesSAM, TopoLoRA-SAM). Không xử lý ổ gà.
- **B. MorphoMoLE-SAM (khuyến nghị):** encoder SAM đóng băng; mỗi block 1 LoRA chung + 2–3 expert LoRA (mảnh/nứt, khối/ổ gà, nhiễu: bóng, vạch, nước); router theo token dùng thêm đặc trưng định hướng (Gabor/Hessian), có loss giám sát router bằng mask; 2 mask token, không cần prompt; huấn luyện với nhãn một phần từ nhiều bộ. ~2–4M tham số huấn luyện, vừa T4.
- **C. RiskSAM-Moto:** SAM+LoRA + pooling hình học + prior góc nhìn xe máy + đầu ordinal 3 mức nguy hiểm. Cần tự gán nhãn mức nguy hiểm.

### Ma trận thực nghiệm đề xuất
T1 nứt cùng phân phối (CRACK500 chia chính thức, DeepCrack) · T2 nứt chéo bộ (train CRACK500 → GAPs384, CFD, CrackTree260, đã loại trùng) · T3 ổ gà mask (Pothole-600, Indonesia chia theo video, PothRGBD) · T4 hợp nhất nứt + ổ gà · T5 phát hiện RDD2022 (phụ) · T6 tập test Việt Nam. 3 seed cho mô hình đề xuất và 2–3 baseline mạnh nhất.

### Lưu ý công bằng
Chốt ngưỡng trên val (ODS chọn ngưỡng trên test là lạc quan); có baseline chạy ở 1024 vì SAM dùng 1024; loại trùng ảnh giữa bộ gộp và bộ test; T4/P100 không có bf16.

## 4. Metric
- **Phân đoạn:** IoU lớp hư hỏng, F1 pixel (0 px và có dung sai, ghi rõ), ODS/OIS, mIoU, Dice, clDice; phụ: HD95, Boundary IoU. Lưu ý dung sai khác nhau giữa các bài (2/3/5 px).
- **Phát hiện:** mAP@0.5, mAP@0.5:0.95, F1 kiểu CRDDC (IoU>0,5 và đúng lớp).
- **Mức nghiêm trọng:** macro-F1, QWK, MAE.
- **Hiệu năng:** tham số tổng, tham số huấn luyện (%), GFLOPs, FPS/độ trễ, bộ nhớ.
- **Thống kê:** ≥3 seed, mean ± std, paired bootstrap hoặc Wilcoxon.
