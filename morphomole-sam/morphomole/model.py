"""SAM ViT-B + LoRA đơn / hỗn hợp chuyên gia LoRA định tuyến theo hình thái (MorphoMoLE-SAM)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sam.build_sam import build_sam_vit_b
from .sam.image_encoder import window_partition, window_unpartition

# --------------------------------------------------------------------------
# Cấu hình dùng trong chạy thử. Ngân sách hạng LoRA bằng nhau: 20 = 8 + 3 x 4.
# --------------------------------------------------------------------------
CONFIGS = {
    # RQ1: LoRA đơn cùng ngân sách tham số
    "lora":         dict(r_shared=20, n_exp=0, r_exp=0, use_morph=False, lam_route=0.0, lam_bal=0.0),
    # RQ2: hỗn hợp chuyên gia, không giám sát định tuyến
    "mole_noroute": dict(r_shared=8, n_exp=3, r_exp=4, use_morph=True, lam_route=0.0, lam_bal=0.01),
    # RQ2: giám sát định tuyến nhưng bỏ đặc trưng Hessian/Gabor
    "mole_nomorph": dict(r_shared=8, n_exp=3, r_exp=4, use_morph=False, lam_route=0.1, lam_bal=0.01),
    # Phương pháp đề xuất đầy đủ
    "morphomole":   dict(r_shared=8, n_exp=3, r_exp=4, use_morph=True, lam_route=0.1, lam_bal=0.01),
}


def _gauss_kernels(sigmas, n_orient, gabor_lambda, ksize):
    r = ksize // 2
    y, x = torch.meshgrid(torch.arange(-r, r + 1.0), torch.arange(-r, r + 1.0), indexing="ij")
    ks = []
    for s in sigmas:
        g = torch.exp(-(x ** 2 + y ** 2) / (2 * s * s)) / (2 * math.pi * s * s)
        gxx = (x ** 2 / s ** 4 - 1 / s ** 2) * g
        gyy = (y ** 2 / s ** 4 - 1 / s ** 2) * g
        gxy = (x * y / s ** 4) * g
        ks += [gxx, gyy, gxy]
    sg = gabor_lambda / 2.0
    for k in range(n_orient):
        th = math.pi * k / n_orient
        xr = x * math.cos(th) + y * math.sin(th)
        yr = -x * math.sin(th) + y * math.cos(th)
        gab = torch.exp(-(xr ** 2 + (0.5 * yr) ** 2) / (2 * sg * sg)) * torch.cos(2 * math.pi * xr / gabor_lambda)
        gab = gab - gab.mean()
        ks.append(gab / gab.abs().sum())
    return torch.stack(ks)[:, None]


class MorphFeatures(nn.Module):
    """Đặc trưng hình thái theo patch: trị riêng Hessian ở 3 thang đo và năng lượng Gabor 4 hướng.
    Không có tham số huấn luyện. Đầu ra (B, h, w, F), F = 2 x (2 x 3 + 4) = 20."""

    def __init__(self, patch=16, sigmas=(1.0, 2.0, 4.0), n_orient=4, gabor_lambda=8.0, ksize=25):
        super().__init__()
        self.patch, self.sigmas, self.n_orient = patch, sigmas, n_orient
        self.register_buffer("k", _gauss_kernels(sigmas, n_orient, gabor_lambda, ksize), persistent=False)
        self.dim = 2 * (2 * len(sigmas) + n_orient)

    @torch.no_grad()
    def forward(self, img01):
        with torch.autocast(device_type=img01.device.type, enabled=False):
            g = (0.299 * img01[:, 0] + 0.587 * img01[:, 1] + 0.114 * img01[:, 2])[:, None].float()
            r = F.conv2d(F.pad(g, [self.k.shape[-1] // 2] * 4, mode="reflect"), self.k)
            feats = []
            for i, s in enumerate(self.sigmas):
                dxx, dyy, dxy = r[:, 3 * i], r[:, 3 * i + 1], r[:, 3 * i + 2]
                tmp = torch.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2 + 1e-12)
                l1, l2 = (dxx + dyy + tmp) / 2, (dxx + dyy - tmp) / 2
                big = torch.where(l1.abs() > l2.abs(), l1, l2)
                small = torch.where(l1.abs() > l2.abs(), l2, l1)
                ridge = F.relu(big) * s * s          # vệt tối mảnh trên nền sáng (vết nứt)
                blob = small.abs() / (big.abs() + 1e-6)  # ~1 với vùng dạng khối, ~0 với dạng đường
                feats += [ridge * 10, blob]
            gab = r[:, 3 * len(self.sigmas):].abs() * 10
            fpx = torch.cat([torch.stack(feats, 1), gab], 1)
            p = self.patch
            out = torch.cat([F.avg_pool2d(fpx, p), F.max_pool2d(fpx, p)], 1)
        return out.permute(0, 2, 3, 1).contiguous()


class MoLELinear(nn.Module):
    """W x + B_s A_s x + sum_k g_k(x) B_k A_k x. Trọng số gốc W có thể đóng băng hoặc tinh chỉnh."""

    def __init__(self, base: nn.Linear, r_shared, n_exp, r_exp):
        super().__init__()
        self.base = base
        din, dout = base.in_features, base.out_features
        self.r_shared, self.n_exp = r_shared, n_exp
        if r_shared > 0:
            self.A = nn.Linear(din, r_shared, bias=False)
            self.B = nn.Linear(r_shared, dout, bias=False)
            nn.init.kaiming_uniform_(self.A.weight, a=math.sqrt(5))
            nn.init.zeros_(self.B.weight)
        if n_exp > 0:
            self.Ae = nn.Parameter(torch.empty(n_exp, din, r_exp))
            self.Be = nn.Parameter(torch.zeros(n_exp, r_exp, dout))
            nn.init.normal_(self.Ae, std=1.0 / math.sqrt(din))
        self.gates = None

    def forward(self, x):
        y = self.base(x)
        if self.r_shared > 0:
            y = y + self.B(self.A(x))
        if self.n_exp > 0:
            h = torch.einsum("...c,kcr->...kr", x, self.Ae) * self.gates.unsqueeze(-1).to(x.dtype)
            y = y + torch.einsum("...kr,kro->...o", h, self.Be)
        return y


class Router(nn.Module):
    def __init__(self, dim, fdim, n_exp, use_morph, tau=1.0):
        super().__init__()
        self.use_morph, self.tau = use_morph, tau
        self.ln = nn.LayerNorm(fdim, elementwise_affine=False) if use_morph else None
        self.lin = nn.Linear(dim + (fdim if use_morph else 0), n_exp)
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias)

    def forward(self, x, phi):
        if self.use_morph:
            x = torch.cat([x, self.ln(phi).to(x.dtype)], -1)
        return self.lin(x)


class RoutedBlock(nn.Module):
    """Bọc một Block của SAM: tính cổng định tuyến trên lưới token đầy đủ rồi chia cửa sổ cùng attention."""

    def __init__(self, blk, router):
        super().__init__()
        self.blk, self.router = blk, router
        self.phi, self.last_logits = None, None

    def forward(self, x):
        b = self.blk
        shortcut = x
        x = b.norm1(x)
        g = None
        if self.router is not None:
            logits = self.router(x, self.phi)
            self.last_logits = logits
            g = torch.softmax(logits.float() / self.router.tau, -1)
        if b.window_size > 0:
            H, W = x.shape[1], x.shape[2]
            x, pad_hw = window_partition(x, b.window_size)
            if g is not None:
                g, _ = window_partition(g, b.window_size)
        b.attn.qkv.gates = g
        x = b.attn(x)
        if b.window_size > 0:
            x = window_unpartition(x, b.window_size, pad_hw, (H, W))
        x = shortcut + x
        return x + b.mlp(b.norm2(x))


class SAMSeg(nn.Module):
    def __init__(self, cfg, ckpt=None, img_size=512, n_freeze=6, train_base=True, hr_head=True):
        super().__init__()
        sam = build_sam_vit_b(None)
        if ckpt:
            sam.load_state_dict(torch.load(ckpt, map_location="cpu"))
        enc = sam.image_encoder
        self.h = img_size // 16
        pe = enc.pos_embed.data.permute(0, 3, 1, 2)
        pe = F.interpolate(pe, size=(self.h, self.h), mode="bicubic", align_corners=False)
        enc.pos_embed = nn.Parameter(pe.permute(0, 2, 3, 1).contiguous())
        sam.prompt_encoder.image_embedding_size = (self.h, self.h)
        self.enc, self.pe, self.dec = enc, sam.prompt_encoder, sam.mask_decoder
        self.register_buffer("pix_mean", sam.pixel_mean.view(1, 3, 1, 1) / 255.0, persistent=False)
        self.register_buffer("pix_std", sam.pixel_std.view(1, 3, 1, 1) / 255.0, persistent=False)
        self.cfg, self.n_freeze = cfg, n_freeze

        for p in self.parameters():
            p.requires_grad_(False)
        self.morph = MorphFeatures() if cfg["n_exp"] > 0 else None
        fdim = self.morph.dim if self.morph is not None else 0
        self.routed = []
        for i in range(n_freeze, len(enc.blocks)):
            blk = enc.blocks[i]
            if train_base:
                for p in blk.parameters():
                    p.requires_grad_(True)
            blk.attn.qkv = MoLELinear(blk.attn.qkv, cfg["r_shared"], cfg["n_exp"], cfg["r_exp"])
            router = Router(blk.attn.qkv.base.in_features, fdim, cfg["n_exp"], cfg["use_morph"]) if cfg["n_exp"] > 0 else None
            rb = RoutedBlock(blk, router)
            enc.blocks[i] = rb
            self.routed.append(rb)
        if train_base:
            for p in enc.neck.parameters():
                p.requires_grad_(True)
        for p in self.dec.parameters():
            p.requires_grad_(True)
        self.hr = hr_head
        if hr_head:  # nhánh độ phân giải cao nhẹ, dùng chung cho mọi cấu hình
            self.hr_feat = nn.Sequential(nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(True),
                                         nn.Conv2d(16, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(True))
            self.hr_fuse = nn.Sequential(nn.Conv2d(17, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(True),
                                         nn.Conv2d(16, 1, 1))
            nn.init.zeros_(self.hr_fuse[-1].weight); nn.init.zeros_(self.hr_fuse[-1].bias)

    def param_groups(self, lr, base_mult):
        new, base = [], []
        for n, p in self.named_parameters():
            if not p.requires_grad:
                continue
            is_new = any(k in n for k in (".A.", ".B.", ".Ae", ".Be", "router", "hr_", "dec."))
            (new if is_new else base).append(p)
        groups = [{"params": new, "lr": lr}]
        if base:
            groups.append({"params": base, "lr": lr * base_mult})
        return groups

    def count_params(self):
        tot = sum(p.numel() for p in self.parameters())
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        adapter = sum(p.numel() for n, p in self.named_parameters()
                      if any(k in n for k in (".A.", ".B.", ".Ae", ".Be", "router")))
        return {"total": tot, "trainable": tr, "adapter_router": adapter}

    def decode(self, emb):
        B = emb.shape[0]
        d = self.dec
        tok = torch.cat([d.iou_token.weight, d.mask_tokens.weight], 0).unsqueeze(0).expand(B, -1, -1)
        dense = self.pe.no_mask_embed.weight.reshape(1, -1, 1, 1).expand(B, -1, self.h, self.h)
        src = emb + dense
        pos = self.pe.get_dense_pe().expand(B, -1, -1, -1)
        b, c, h, w = src.shape
        hs, src = d.transformer(src, pos, tok)
        mtok = hs[:, 1, :]  # mask token đầu tiên (chế độ một mask)
        up = d.output_upscaling(src.transpose(1, 2).reshape(b, c, h, w))
        hyper = d.output_hypernetworks_mlps[0](mtok)
        b, c, h, w = up.shape
        return (hyper.unsqueeze(1) @ up.view(b, c, h * w)).view(b, 1, h, w)

    def forward(self, img01):
        x = (img01 - self.pix_mean) / self.pix_std
        if self.morph is not None:
            phi = self.morph(img01)
            for rb in self.routed:
                rb.phi = phi
        enc = self.enc
        with torch.no_grad():
            t = enc.patch_embed(x) + enc.pos_embed
            for blk in enc.blocks[: self.n_freeze]:
                t = blk(t)
        for blk in enc.blocks[self.n_freeze:]:
            t = blk(t)
        emb = enc.neck(t.permute(0, 3, 1, 2))
        low = self.decode(emb)
        out = F.interpolate(low, size=img01.shape[-2:], mode="bilinear", align_corners=False)
        if self.hr:
            out = out + self.hr_fuse(torch.cat([self.hr_feat(x), out], 1))
        return out

    def route_logits(self):
        return [rb.last_logits for rb in self.routed if rb.last_logits is not None]
