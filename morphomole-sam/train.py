"""Huấn luyện + đánh giá một cấu hình trên một bộ dữ liệu.

python train.py --data prepared/crack500 --kind crack --config morphomole --ckpt sam_vit_b_01ec64.pth \
    --out results/crack500_morphomole --time_budget_min 40
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
import torch
from skimage.morphology import skeletonize
from torch.utils.data import DataLoader

from morphomole.data import NpyDataset
from morphomole.losses import balance_loss, cldice_loss, dice_loss, route_loss
from morphomole.baselines import BASELINES, BaselineSeg
from morphomole.model import CONFIGS, SAMSeg

THRESH = np.round(np.arange(0.05, 0.96, 0.05), 2)


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--kind", choices=["crack", "pothole"], required=True)
    a.add_argument("--config", choices=list(CONFIGS) + list(BASELINES), required=True)
    a.add_argument("--ckpt", default=None)
    a.add_argument("--out", required=True)
    a.add_argument("--img_size", type=int, default=512)
    a.add_argument("--n_freeze", type=int, default=6)
    a.add_argument("--base_lr_mult", type=float, default=0.1)
    a.add_argument("--lr", type=float, default=3e-4)
    a.add_argument("--bs", type=int, default=4)
    a.add_argument("--max_epochs", type=int, default=40)
    a.add_argument("--min_epochs", type=int, default=3)
    a.add_argument("--time_budget_min", type=float, default=40)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--r_shared", type=int, default=None, help="ghi đè hạng LoRA chung (quét hạng, RQ3)")
    a.add_argument("--r_exp", type=int, default=None, help="ghi đè hạng mỗi chuyên gia")
    a.add_argument("--save_weights", type=int, default=1, help="1 = lưu weights.pt (phần được huấn luyện + ngưỡng t*)")
    a.add_argument("--limit",type=int, default=0, help="chỉ dùng N mẫu mỗi tập (để chạy thử nhanh)")
    return a.parse_args()


def loader(ds, bs, shuffle, workers, limit=0):
    if limit:
        ds = torch.utils.data.Subset(ds, list(range(min(limit, len(ds)))))
    return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=workers, pin_memory=True,
                      drop_last=shuffle, persistent_workers=workers > 0)


@torch.no_grad()
def evaluate(model, dl, dev, want_gates=False, thr_for_extra=None, kind="crack"):
    """Trả về thống kê từng ảnh: I, U, |pred| theo mọi ngưỡng; |gt|; (tùy chọn) clDice, sử dụng chuyên gia."""
    model.eval()
    T = torch.tensor(THRESH, device=dev).view(1, -1, 1, 1)
    I, U, P, G, cl = [], [], [], [], []
    usage = np.zeros((3, 3)); usage_n = np.zeros(3)
    for im, m, z, _ in dl:
        im, m = im.to(dev, non_blocking=True), m.to(dev, non_blocking=True)
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            prob = torch.sigmoid(model(im).float())
        pred = prob > T  # (B, T, H, W)
        y = m > 0.5
        I.append((pred & y).sum((2, 3)).cpu()); U.append((pred | y).sum((2, 3)).cpu())
        P.append(pred.sum((2, 3)).cpu()); G.append(y.sum((1, 2, 3)).cpu())
        if want_gates and model.routed and model.routed[0].router is not None:
            g = torch.stack([torch.softmax(l.float(), -1) for l in model.route_logits()]).mean(0)  # B,h,w,K
            zz = z.to(dev)
            for c in range(3):
                sel = zz == c
                if sel.any():
                    usage[c] += g[sel].sum(0).cpu().numpy(); usage_n[c] += sel.sum().item()
        if thr_for_extra is not None and kind == "crack":
            pb = (prob[:, 0] > thr_for_extra).cpu().numpy(); yb = y[:, 0].cpu().numpy()
            for a, b in zip(pb, yb):
                sa, sb = skeletonize(a), skeletonize(b)
                tp = (sa & b).sum() / max(sa.sum(), 1) if sa.sum() else 0.0
                ts = (sb & a).sum() / max(sb.sum(), 1) if sb.sum() else 0.0
                cl.append(2 * tp * ts / (tp + ts) if tp + ts > 0 else (1.0 if not a.any() and not b.any() else 0.0))
    out = {k: torch.cat(v).numpy().astype(np.int64) for k, v in zip("IUPG", (I, U, P, G))}
    if want_gates:
        out["usage"] = (usage / np.maximum(usage_n[:, None], 1)).tolist()
        out["usage_tokens"] = usage_n.tolist()
    if cl:
        out["cldice"] = float(np.mean(cl))
    return out


def summarize_at(st, ti):
    I, U, P, G = st["I"][:, ti], st["U"][:, ti], st["P"][:, ti], st["G"]
    iou_ds = I.sum() / max(U.sum(), 1)
    prec = I.sum() / max(P.sum(), 1); rec = I.sum() / max(G.sum(), 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    nonempty = U > 0  # ảnh có GT rỗng và dự đoán rỗng bị loại khỏi trung bình theo ảnh
    miou_img = float((I[nonempty] / U[nonempty]).mean()) if nonempty.any() else float("nan")
    empty_gt = G == 0
    return {"IoU": float(iou_ds), "F1": float(f1), "precision": float(prec), "recall": float(rec),
            "mIoU_per_image": miou_img, "n_images": int(len(I)), "n_empty_gt": int(empty_gt.sum()),
            "n_empty_gt_false_pos": int((empty_gt & (P > 0)).sum())}


def main():
    args = get_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    is_base = args.config in BASELINES
    if is_base:  # phương pháp so sánh: không dùng checkpoint SAM, n_freeze, r_shared
        cfg = dict(BASELINES[args.config])
        model = BaselineSeg(args.config, pretrained=os.environ.get("MORPHO_NO_PRETRAIN") != "1").to(dev)  # smoke test: không tải trọng số
    else:
        cfg = dict(CONFIGS[args.config])
        if args.r_shared is not None:
            cfg["r_shared"] = args.r_shared
        if args.r_exp is not None and cfg["n_exp"] > 0:
            cfg["r_exp"] = args.r_exp
        model = SAMSeg(cfg, args.ckpt, args.img_size, args.n_freeze, train_base=args.base_lr_mult > 0).to(dev)
    params = model.count_params()
    print(args.config, params, flush=True)

    tr = NpyDataset(args.data, "train", aug=True)
    va = NpyDataset(args.data, "val"); te = NpyDataset(args.data, "test")
    dl_tr = loader(tr, args.bs, True, args.workers, args.limit)
    dl_va = loader(va, args.bs * 2, False, args.workers, args.limit)
    dl_te = loader(te, args.bs * 2, False, args.workers, args.limit)

    opt = torch.optim.AdamW(model.param_groups(args.lr, args.base_lr_mult), weight_decay=0.01)
    for g in opt.param_groups:
        g["base_lr"] = g["lr"]
    scaler = torch.amp.GradScaler(enabled=dev.type == "cuda")
    it_per_epoch = len(dl_tr)
    budget = args.time_budget_min * 60
    t0 = time.time()
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    n_epochs, total_it, warm = args.max_epochs, None, 0
    best, best_state, hist, step = -1, None, [], 0
    epoch_times = []
    for ep in range(10 ** 6):
        if total_it is not None and ep >= n_epochs:
            break
        model.train()
        te0 = time.time(); run = {"loss": 0, "seg": 0, "route": 0, "bal": 0}
        for im, m, z, _ in dl_tr:
            im, m, z = im.to(dev, non_blocking=True), m.to(dev, non_blocking=True), z.to(dev, non_blocking=True)
            if total_it is not None:
                lr_f = step / warm if step < warm else 0.5 * (1 + math.cos(math.pi * min(1.0, (step - warm) / max(1, total_it - warm))))
                for g in opt.param_groups:
                    g["lr"] = g["base_lr"] * lr_f
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
                logit = model(im)
            logit = logit.float()
            seg = torch.nn.functional.binary_cross_entropy_with_logits(logit, m) + dice_loss(logit, m)
            if args.kind == "crack":
                seg = seg + 0.5 * cldice_loss(logit, m)
            loss = seg
            lr_terms = model.route_logits()
            lro = route_loss(lr_terms, z) if (lr_terms and cfg["lam_route"] > 0) else torch.zeros((), device=dev)
            lba = balance_loss(lr_terms) if (lr_terms and cfg["lam_bal"] > 0) else torch.zeros((), device=dev)
            loss = loss + cfg["lam_route"] * lro + cfg["lam_bal"] * lba
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt); scaler.update()
            step += 1
            for k, v in (("loss", loss), ("seg", seg), ("route", lro), ("bal", lba)):
                run[k] += float(v)
            # Hiệu chỉnh số epoch theo ngân sách thời gian sau 30 bước đầu
            if total_it is None and step == min(30, it_per_epoch):
                sec_it = (time.time() - t0) / step
                est_epoch = sec_it * it_per_epoch * 1.15  # + thời gian kiểm định
                n_epochs = int(max(args.min_epochs, min(args.max_epochs, budget // est_epoch)))
                total_it = n_epochs * it_per_epoch
                warm = min(200, total_it // 20)
                print(f"~{sec_it:.3f}s/iter, ~{est_epoch/60:.1f} min/epoch -> {n_epochs} epochs", flush=True)
        epoch_times.append(time.time() - te0)
        st = evaluate(model, dl_va, dev)
        vi = summarize_at(st, list(THRESH).index(0.5))["IoU"]
        nb = max(1, len(dl_tr))
        hist.append({"epoch": ep + 1, "val_IoU@0.5": vi, **{k: v / nb for k, v in run.items()},
                     "epoch_sec": epoch_times[-1]})
        print(json.dumps(hist[-1]), flush=True)
        if vi > best:
            best = vi
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    train_sec = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 2 ** 30 if dev.type == "cuda" else 0.0

    model.load_state_dict(best_state)
    st_va = evaluate(model, dl_va, dev)
    ious = [summarize_at(st_va, i)["IoU"] for i in range(len(THRESH))]
    ti = int(np.argmax(ious)); thr = float(THRESH[ti])
    st_te = evaluate(model, dl_te, dev, want_gates=True, thr_for_extra=thr, kind=args.kind)
    test = summarize_at(st_te, ti)
    # ODS (ngưỡng tốt nhất trên chính tập test) chỉ để tham khảo với các bài trước
    test["IoU_oracle_threshold"] = float(max(summarize_at(st_te, i)["IoU"] for i in range(len(THRESH))))
    if "cldice" in st_te:
        test["clDice"] = st_te["cldice"]

    # Thời gian suy luận: batch 1, fp16
    model.eval(); x = torch.rand(1, 3, args.img_size, args.img_size, device=dev)
    with torch.no_grad(), torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        for _ in range(5):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
        t1 = time.time(); n = 30 if dev.type == "cuda" else 2
        for _ in range(n):
            model(x)
        if dev.type == "cuda":
            torch.cuda.synchronize()
    infer_ms = (time.time() - t1) / n * 1000

    res = {"config": args.config, "cfg": cfg, "data": os.path.basename(args.data.rstrip("/")), "kind": args.kind,
           "seed": args.seed, "img_size": args.img_size, "n_freeze": args.n_freeze, "base_lr_mult": args.base_lr_mult,
           "params": params, "epochs": len(hist), "train_min": train_sec / 60,
           "epoch_min_mean": float(np.mean(epoch_times)) / 60, "peak_mem_GB": peak_mem,
           "infer_ms_bs1_fp16": infer_ms, "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
           "best_val_IoU@0.5": best, "val_threshold": thr, "val_IoU_at_threshold": ious[ti],
           "test": test, "expert_usage_by_route_label": st_te.get("usage"),
           "route_label_token_counts": st_te.get("usage_tokens"), "history": hist}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    if args.save_weights:
        # Chỉ lưu phần được huấn luyện (fp16); phần đóng băng nạp lại từ checkpoint SAM gốc khi suy luận
        keep = {n for n, p in model.named_parameters() if p.requires_grad}
        keep |= {n for n, _ in model.named_buffers() if n.startswith("hr_") or is_base}  # baseline: giữ cả BN
        sd = {k: (v.half() if v.is_floating_point() else v) for k, v in best_state.items() if k in keep}
        torch.save({"state": sd, "config": args.config, "kind": args.kind, "img_size": args.img_size,
                    "n_freeze": args.n_freeze, "threshold": thr, "cfg": cfg, "baseline": is_base, "data": res["data"]},
                   os.path.join(args.out, "weights.pt"))
    np.savez_compressed(os.path.join(args.out, "test_per_image.npz"), I=st_te["I"][:, ti], U=st_te["U"][:, ti],
                        P=st_te["P"][:, ti], G=st_te["G"],
                        groups=np.array(te.meta["groups"][: len(st_te["G"])]))
    print("TEST", json.dumps(test), flush=True)


if __name__ == "__main__":
    main()
