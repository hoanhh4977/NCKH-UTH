"""Phương pháp so sánh YOLO-seg (Ultralytics) trên cùng dữ liệu đã chuẩn bị và cùng cách đánh giá với train.py.

- Huấn luyện: công thức chuẩn của Ultralytics (tăng cường mặc định, chọn best.pt theo fitness trên tập val).
- Suy luận: mỗi điểm ảnh lấy độ tin cậy lớn nhất trong các thể hiện phủ lên nó; ngưỡng độ tin cậy
  được chọn trên tập val theo IoU gộp (cùng lưới THRESH với train.py), rồi áp lên tập test.
- Ghi metrics.json và test_per_image.npz cùng định dạng với train.py, nên summarize.py gộp chung được.

python yolo_seg.py --data /tmp/prepared/indonesia --kind pothole --config yolo11m_seg --out res/yolo11m --max_epochs 20
Các tham số khác của run_pilot.py (--ckpt, --n_freeze, --time_budget_min, ...) được nhận và bỏ qua.
"""
import argparse
import csv
import json
import os
import shutil
import time

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize

from morphomole.baselines import YOLO_CFG

THRESH = np.round(np.arange(0.05, 0.96, 0.05), 2)  # giống train.py


def get_args():
    a = argparse.ArgumentParser()
    a.add_argument("--data", required=True)
    a.add_argument("--kind", choices=["crack", "pothole"], required=True)
    a.add_argument("--config", choices=list(YOLO_CFG), required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--img_size", type=int, default=512)
    a.add_argument("--max_epochs", type=int, default=20, help="số epoch (cố định)")
    a.add_argument("--bs", type=int, default=16)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--workers", type=int, default=2)
    a.add_argument("--n_freeze", type=int, default=6, help="bỏ qua; giữ để summarize.py xếp nhóm như baseline khác")
    a.add_argument("--limit", type=int, default=0)
    args, _ = a.parse_known_args()  # --ckpt, --min_epochs, --time_budget_min ... của run_pilot: bỏ qua
    return args


def load_split(d, split, limit=0):
    img = np.load(os.path.join(d, f"{split}_img.npy"), mmap_mode="r")
    mask = np.load(os.path.join(d, f"{split}_mask.npy"), mmap_mode="r")
    with open(os.path.join(d, f"{split}_meta.json")) as f:
        meta = json.load(f)
    n = min(limit, len(img)) if limit else len(img)
    return img[:n], mask[:n], meta["groups"][:n]


def mask_to_polygons(m, min_pixels=4):
    """Mask nhị phân -> danh sách đa giác (tọa độ chuẩn hóa [0, 1]) theo định dạng nhãn YOLO-seg.

    Lọc thành phần nhỏ theo số điểm ảnh (không theo diện tích đa giác, vì vết nứt rộng 1 px có diện tích đa giác ~0).
    """
    H, W = m.shape
    m = (m > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= min_pixels]).astype(np.uint8)
    cs, _ = cv2.findContours(keep, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cs:
        if len(c) < 3:
            continue
        p = c.reshape(-1, 2).astype(np.float64) / [W, H]
        polys.append(np.clip(p, 0, 1))
    return polys


def build_yolo_dataset(d, limit=0):
    """Ghi bộ dữ liệu dạng YOLO cạnh thư mục đã chuẩn bị (một lần; an toàn khi hai GPU cùng gọi)."""
    root = d.rstrip("/\\") + ("_yolo" if not limit else f"_yolo_lim{limit}")
    yaml = os.path.join(root, "data.yaml")
    if os.path.exists(yaml):
        return yaml
    tmp = f"{root}.tmp{os.getpid()}"
    for sp in ("train", "val", "test"):
        img, mask, _ = load_split(d, sp, limit)
        os.makedirs(os.path.join(tmp, "images", sp)); os.makedirs(os.path.join(tmp, "labels", sp))
        for i in range(len(img)):
            cv2.imwrite(os.path.join(tmp, "images", sp, f"{i:06d}.png"), np.ascontiguousarray(img[i][:, :, ::-1]))
            with open(os.path.join(tmp, "labels", sp, f"{i:06d}.txt"), "w") as f:
                for p in mask_to_polygons(np.asarray(mask[i])):
                    f.write("0 " + " ".join(f"{v:.6f}" for v in p.ravel()) + "\n")
    with open(os.path.join(tmp, "data.yaml"), "w") as f:
        f.write(f"path: {root}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: damage\n")
    try:
        os.rename(tmp, root)
    except OSError:  # tiến trình khác đã ghi xong trước
        shutil.rmtree(tmp, ignore_errors=True)
    return yaml


@torch.no_grad()
def score_maps(model, img, size, bs=16):
    """Bản đồ điểm (N, H, W): độ tin cậy lớn nhất của các thể hiện phủ lên mỗi điểm ảnh, 0 nếu không có."""
    out = np.zeros(img.shape[:3], np.float32)
    for s in range(0, len(img), bs):
        batch = [np.ascontiguousarray(x[:, :, ::-1]) for x in img[s:s + bs]]  # Ultralytics nhận BGR
        res = model.predict(batch, imgsz=size, conf=float(THRESH[0]), retina_masks=True, max_det=100,
                            verbose=False, half=torch.cuda.is_available())
        for j, r in enumerate(res):
            if r.masks is None or len(r.boxes) == 0:
                continue
            mk = r.masks.data.float().cpu().numpy() > 0.5  # (n, H, W)
            cf = r.boxes.conf.float().cpu().numpy()
            if mk.shape[1:] != out.shape[1:]:
                mk = np.stack([cv2.resize(x.astype(np.uint8), out.shape[1:][::-1], interpolation=cv2.INTER_NEAREST) > 0
                               for x in mk])
            out[s + j] = (mk * cf[:, None, None]).max(0)
    return out


def stats(score, mask):
    """I, U, P theo mọi ngưỡng (N, T) và G (N,), giống evaluate() của train.py."""
    y = np.asarray(mask) > 0
    I, U, P = [], [], []
    for t in THRESH:
        p = score >= t
        I.append((p & y).sum((1, 2))); U.append((p | y).sum((1, 2))); P.append(p.sum((1, 2)))
    return {"I": np.stack(I, 1).astype(np.int64), "U": np.stack(U, 1).astype(np.int64),
            "P": np.stack(P, 1).astype(np.int64), "G": y.sum((1, 2)).astype(np.int64)}


def cldice(score, mask, thr):
    vals = []
    for a, b in zip(score >= thr, np.asarray(mask) > 0):
        sa, sb = skeletonize(a), skeletonize(b)
        tp = (sa & b).sum() / max(sa.sum(), 1) if sa.sum() else 0.0
        ts = (sb & a).sum() / max(sb.sum(), 1) if sb.sum() else 0.0
        vals.append(2 * tp * ts / (tp + ts) if tp + ts > 0 else (1.0 if not a.any() and not b.any() else 0.0))
    return float(np.mean(vals))


def main():
    args = get_args()
    from ultralytics import YOLO
    from train import summarize_at  # cùng công thức IoU gộp, F1, mIoU theo ảnh

    os.makedirs(args.out, exist_ok=True)
    dev = "0" if torch.cuda.is_available() else "cpu"
    cfg = dict(YOLO_CFG[args.config])
    yaml = build_yolo_dataset(args.data, args.limit)
    # smoke test: khởi tạo ngẫu nhiên từ .yaml, không tải trọng số
    w = cfg["weights"] + (".yaml" if os.environ.get("MORPHO_NO_PRETRAIN") == "1" else ".pt")
    model = YOLO(w)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    # patience=0: tắt dừng sớm, chạy đủ số epoch cố định như các phương pháp khác
    model.train(data=yaml, epochs=args.max_epochs, imgsz=args.img_size, batch=args.bs, seed=args.seed,
                device=dev, workers=args.workers, project=os.path.abspath(args.out), name="ultra", exist_ok=True,
                patience=0, plots=False, verbose=False, amp=torch.cuda.is_available())
    train_sec = time.time() - t0
    peak_mem = torch.cuda.max_memory_allocated() / 2 ** 30 if torch.cuda.is_available() else 0.0
    run_dir = os.path.join(args.out, "ultra")
    best_pt = os.path.join(run_dir, "weights", "best.pt")
    model = YOLO(best_pt if os.path.exists(best_pt) else os.path.join(run_dir, "weights", "last.pt"))
    params = {"total": sum(p.numel() for p in model.model.parameters()),
              "trainable": sum(p.numel() for p in model.model.parameters()), "adapter_router": 0}

    hist = []
    if os.path.exists(os.path.join(run_dir, "results.csv")):
        with open(os.path.join(run_dir, "results.csv")) as f:
            hist = [{k.strip(): float(v) for k, v in r.items() if v.strip()} for r in csv.DictReader(f)]

    va_img, va_mask, _ = load_split(args.data, "val", args.limit)
    st_va = stats(score_maps(model, va_img, args.img_size), va_mask)
    ious = [summarize_at(st_va, i)["IoU"] for i in range(len(THRESH))]
    ti = int(np.argmax(ious)); thr = float(THRESH[ti])
    te_img, te_mask, te_groups = load_split(args.data, "test", args.limit)
    sc_te = score_maps(model, te_img, args.img_size)
    st_te = stats(sc_te, te_mask)
    test = summarize_at(st_te, ti)
    test["IoU_oracle_threshold"] = float(max(summarize_at(st_te, i)["IoU"] for i in range(len(THRESH))))
    if args.kind == "crack":
        test["clDice"] = cldice(sc_te, te_mask, thr)

    # Thời gian suy luận: batch 1, fp16, gồm cả hậu xử lý (NMS + dựng mask) của Ultralytics
    x = np.ascontiguousarray(np.asarray(te_img[0])[:, :, ::-1])
    kw = dict(imgsz=args.img_size, conf=thr, retina_masks=True, verbose=False, half=torch.cuda.is_available())
    for _ in range(5):
        model.predict(x, **kw)
    n = 30 if torch.cuda.is_available() else 2
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.time()
    for _ in range(n):
        model.predict(x, **kw)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    infer_ms = (time.time() - t1) / n * 1000

    ep = len(hist) or args.max_epochs
    res = {"config": args.config, "cfg": cfg, "data": os.path.basename(args.data.rstrip("/\\")), "kind": args.kind,
           "seed": args.seed, "img_size": args.img_size, "n_freeze": args.n_freeze, "base_lr_mult": 0.1,
           "variant_tag": f"{args.max_epochs} epoch", "params": params, "epochs": ep, "train_min": train_sec / 60,
           "epoch_min_mean": train_sec / 60 / max(ep, 1), "peak_mem_GB": peak_mem, "infer_ms_bs1_fp16": infer_ms,
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
           "best_val_IoU@0.5": ious[list(THRESH).index(0.5)], "val_threshold": thr, "val_IoU_at_threshold": ious[ti],
           "test": test, "expert_usage_by_route_label": None, "route_label_token_counts": None,
           "history": hist, "model_selection": "best.pt của Ultralytics (fitness mAP box+mask trên val)"}
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(res, f, indent=1)
    np.savez_compressed(os.path.join(args.out, "test_per_image.npz"), I=st_te["I"][:, ti], U=st_te["U"][:, ti],
                        P=st_te["P"][:, ti], G=st_te["G"], groups=np.array(te_groups))
    if os.path.exists(best_pt):  # giữ best.pt để suy luận sau; bỏ last.pt cho nhẹ
        shutil.copy(best_pt, os.path.join(args.out, "best.pt"))
    shutil.rmtree(os.path.join(run_dir, "weights"), ignore_errors=True)
    print("TEST", json.dumps(test), flush=True)


if __name__ == "__main__":
    main()
