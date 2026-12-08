"""Các phương pháp so sánh dạng phân đoạn điểm ảnh, dùng chung train.py với MorphoMoLE-SAM.

Mỗi mô hình nhận ảnh RGB trong [0, 1] kích thước (B, 3, H, W) và trả logit (B, 1, H, W) cùng kích thước,
nên dùng chung dữ liệu, loss, cách chọn ngưỡng, mã đánh giá và bootstrap với họ SAM.

Tham số được chia hai nhóm: encoder đã tiền huấn luyện (lr × base_lr_mult) và phần còn lại (lr).
Cần: segmentation-models-pytorch (U-Net, UNet++, DeepLabV3+), transformers (SegFormer, UPerNet).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

# cfg giữ cùng các khóa với CONFIGS của họ SAM để train.py / summarize.py xử lý thống nhất
_NOADAPT = dict(r_shared=0, n_exp=0, r_exp=0, use_morph=False, lam_route=0.0, lam_bal=0.0)
BASELINES = {
    "unet_r34":        dict(_NOADAPT, family="smp", arch="Unet", encoder="resnet34"),
    "unetpp_r34":      dict(_NOADAPT, family="smp", arch="UnetPlusPlus", encoder="resnet34"),
    "deeplabv3p_r101": dict(_NOADAPT, family="smp", arch="DeepLabV3Plus", encoder="resnet101"),
    "segformer_b2":    dict(_NOADAPT, family="segformer", hf="nvidia/mit-b2"),
    "segformer_b5":    dict(_NOADAPT, family="segformer", hf="nvidia/mit-b5"),
    "upernet_convnext_t": dict(_NOADAPT, family="upernet", hf="openmmlab/upernet-convnext-tiny"),
}
# Phân đoạn thể hiện YOLO (Ultralytics), huấn luyện bằng yolo_seg.py; các thể hiện được gộp thành một mask
YOLO = {
    "yolov8n_seg": "yolov8n-seg", "yolov8m_seg": "yolov8m-seg",
    "yolo11n_seg": "yolo11n-seg", "yolo11m_seg": "yolo11m-seg", "yolo11l_seg": "yolo11l-seg",
}
YOLO_CFG = {k: dict(_NOADAPT, family="yolo", weights=v) for k, v in YOLO.items()}
NAMES = {
    "unet_r34": "U-Net (ResNet-34)", "unetpp_r34": "UNet++ (ResNet-34)", "deeplabv3p_r101": "DeepLabV3+ (ResNet-101)",
    "segformer_b2": "SegFormer-B2", "segformer_b5": "SegFormer-B5", "upernet_convnext_t": "UPerNet (ConvNeXt-T)",
    "yolov8n_seg": "YOLOv8n-seg", "yolov8m_seg": "YOLOv8m-seg",
    "yolo11n_seg": "YOLO11n-seg", "yolo11m_seg": "YOLO11m-seg", "yolo11l_seg": "YOLO11l-seg",
}

IMNET_MEAN = (0.485, 0.456, 0.406)
IMNET_STD = (0.229, 0.224, 0.225)


class BaselineSeg(nn.Module):
    def __init__(self, name, pretrained=True):
        super().__init__()
        self.name, self.cfg = name, BASELINES[name]
        c = self.cfg
        if c["family"] == "smp":
            import segmentation_models_pytorch as smp
            self.net = getattr(smp, c["arch"])(c["encoder"], encoder_weights="imagenet" if pretrained else None,
                                               in_channels=3, classes=1)
            self.enc_prefix = "net.encoder."
        elif c["family"] == "segformer":
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
            if pretrained:
                self.net = SegformerForSemanticSegmentation.from_pretrained(c["hf"], num_labels=1,
                                                                            ignore_mismatched_sizes=True)
            else:
                self.net = SegformerForSemanticSegmentation(SegformerConfig.from_pretrained(c["hf"], num_labels=1))
            self.enc_prefix = "net.segformer."
        elif c["family"] == "upernet":
            from transformers import UperNetConfig, UperNetForSemanticSegmentation
            if pretrained:
                self.net = UperNetForSemanticSegmentation.from_pretrained(c["hf"], num_labels=1,
                                                                          ignore_mismatched_sizes=True)
            else:
                self.net = UperNetForSemanticSegmentation(UperNetConfig.from_pretrained(c["hf"], num_labels=1))
            self.enc_prefix = "net.backbone."
        else:
            raise ValueError(name)
        self.register_buffer("mean", torch.tensor(IMNET_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(IMNET_STD).view(1, 3, 1, 1), persistent=False)
        self.routed = []  # không có bộ định tuyến; giữ để evaluate() trong train.py dùng chung

    def forward(self, img01):
        x = (img01 - self.mean) / self.std
        if self.cfg["family"] == "smp":
            out = self.net(x)
        elif self.cfg["family"] == "upernet":
            out = self.net(pixel_values=x).logits  # UperNet đã nội suy về kích thước ảnh vào
        else:
            out = self.net(pixel_values=x).logits  # SegFormer: 1/4 độ phân giải
        if out.shape[-2:] != img01.shape[-2:]:
            out = F.interpolate(out, size=img01.shape[-2:], mode="bilinear", align_corners=False)
        return out

    def route_logits(self):
        return []

    def param_groups(self, lr, base_mult):
        enc, rest = [], []
        for n, p in self.named_parameters():
            if p.requires_grad:
                (enc if n.startswith(self.enc_prefix) else rest).append(p)
        groups = [{"params": rest, "lr": lr}]
        if enc:
            groups.append({"params": enc, "lr": lr * (base_mult if base_mult > 0 else 1.0)})
        return groups

    def count_params(self):
        tot = sum(p.numel() for p in self.parameters())
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": tot, "trainable": tr, "adapter_router": 0}
