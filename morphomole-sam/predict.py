"""Luồng B (suy luận): chạy mô hình đã huấn luyện trên ảnh, thư mục ảnh hoặc video.

Mỗi tệp weights.pt (do train.py ghi) chứa phần được huấn luyện và ngưỡng t* chọn trên tập val.
Có thể truyền nhiều tệp weights cùng lúc, ví dụ một mô hình nứt và một mô hình ổ gà cho nghiên cứu điển hình
ở TP.HCM; khi đó các mask được chồng lên cùng một khung hình với màu khác nhau.

Ví dụ:
  python predict.py --weights results/crack500/morphomole/weights.pt --ckpt sam_vit_b_01ec64.pth \
      --input anh_duong/ --out du_doan/
  python predict.py --weights nut.pt o_ga.pt --ckpt sam_vit_b_01ec64.pth --input xe_may.mp4 --every 15 \
      --out du_doan_video/ --gates
"""
import argparse
import json
import os

import cv2
import numpy as np
import torch

from morphomole.baselines import BaselineSeg
from morphomole.model import CONFIGS, SAMSeg

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
VID_EXT = (".mp4", ".avi", ".mov", ".mkv")
# Màu chồng mask (BGR) theo thứ tự tệp weights: đỏ, vàng, lục lam
COLORS = [(40, 40, 230), (0, 200, 255), (220, 200, 0)]
# Màu bản đồ chuyên gia (BGR): mảnh, khối, nền/nhiễu (cùng màu với hình trong đề cương)
EXPERT_COLORS = np.array([[60, 60, 220], [60, 170, 60], [150, 150, 150]], np.uint8)


def get_args():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--weights", nargs="+", required=True, help="một hoặc nhiều tệp weights.pt")
    a.add_argument("--ckpt", default=None,
                   help="checkpoint SAM ViT-B gốc (sam_vit_b_01ec64.pth); bắt buộc khi dùng thật, "
                        "bỏ trống chỉ để kiểm thử vì phần đóng băng sẽ là trọng số ngẫu nhiên")
    a.add_argument("--input", required=True, help="ảnh, thư mục ảnh hoặc video")
    a.add_argument("--out", required=True)
    a.add_argument("--every", type=int, default=10, help="với video: lấy 1 khung mỗi N khung")
    a.add_argument("--max_frames", type=int, default=0, help="với video: tối đa bao nhiêu khung (0 = hết)")
    a.add_argument("--threshold", type=float, nargs="*", default=None,
                   help="ghi đè ngưỡng t* (mặc định dùng ngưỡng lưu trong weights.pt)")
    a.add_argument("--gates", action="store_true", help="lưu bản đồ chuyên gia được chọn theo patch")
    a.add_argument("--save_prob", action="store_true", help="lưu bản đồ xác suất dạng ảnh xám")
    a.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return a.parse_args()


def load_model(path, ckpt, dev):
    w = torch.load(path, map_location="cpu")
    if w.get("baseline"):  # phương pháp so sánh: weights.pt chứa toàn bộ trọng số
        model = BaselineSeg(w["config"], pretrained=False)
    else:
        model = SAMSeg(w.get("cfg", CONFIGS[w["config"]]), ckpt, w["img_size"], w["n_freeze"])
    missing = set(w["state"]) - set(model.state_dict())
    if missing:
        raise RuntimeError(f"{path}: khóa không khớp với mô hình: {sorted(missing)[:5]}")
    model.load_state_dict({k: v.float() if v.is_floating_point() else v for k, v in w["state"].items()}, strict=False)
    return model.to(dev).eval(), w


def iter_frames(src, every, max_frames):
    """Sinh (tên, ảnh BGR gốc)."""
    if os.path.isdir(src):
        for f in sorted(os.listdir(src)):
            if f.lower().endswith(IMG_EXT):
                im = cv2.imread(os.path.join(src, f), cv2.IMREAD_COLOR)
                if im is not None:
                    yield os.path.splitext(f)[0], im
    elif src.lower().endswith(VID_EXT):
        cap = cv2.VideoCapture(src)
        i, n = 0, 0
        base = os.path.splitext(os.path.basename(src))[0]
        while True:
            ok, im = cap.read()
            if not ok:
                break
            if i % every == 0:
                yield f"{base}_f{i:06d}", im
                n += 1
                if max_frames and n >= max_frames:
                    break
            i += 1
        cap.release()
    else:
        im = cv2.imread(src, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(src)
        yield os.path.splitext(os.path.basename(src))[0], im


@torch.no_grad()
def run_one(model, bgr, size, dev):
    """Trả về bản đồ xác suất ở độ phân giải gốc và (nếu có) xác suất chuyên gia theo patch (h, w, K)."""
    H, W = bgr.shape[:2]
    rgb = cv2.resize(bgr[:, :, ::-1], (size, size), interpolation=cv2.INTER_AREA)  # giống bước chuẩn bị dữ liệu
    x = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().div(255.0)[None].to(dev)
    with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
        logit = model(x)
    prob = torch.sigmoid(logit.float())[0, 0].cpu().numpy()
    prob = cv2.resize(prob, (W, H), interpolation=cv2.INTER_LINEAR)
    gates = None
    lg = model.route_logits()
    if lg:
        gates = torch.stack([torch.softmax(l.float(), -1) for l in lg]).mean(0)[0].cpu().numpy()
    return prob, gates


def gate_image(gates, H, W):
    idx = gates.argmax(-1)
    img = EXPERT_COLORS[idx]
    return cv2.resize(img, (W, H), interpolation=cv2.INTER_NEAREST)


def main():
    args = get_args()
    dev = torch.device(args.device)
    os.makedirs(args.out, exist_ok=True)
    if not args.ckpt:
        print("CẢNH BÁO: không có --ckpt, phần encoder đóng băng là ngẫu nhiên; kết quả không có ý nghĩa.")
    models = []
    for i, p in enumerate(args.weights):
        m, meta = load_model(p, args.ckpt, dev)
        thr = meta["threshold"]
        if args.threshold:
            thr = args.threshold[min(i, len(args.threshold) - 1)]
        tag = f"{meta['kind']}_{meta['config']}" if len(args.weights) > 1 else meta["kind"]
        models.append((tag, m, meta["img_size"], thr))
        print(f"{p}: {meta['config']} / {meta['kind']} / bộ {meta['data']} / t* = {thr:.2f}", flush=True)

    log = []
    for name, bgr in iter_frames(args.input, args.every, args.max_frames):
        H, W = bgr.shape[:2]
        overlay = bgr.astype(np.float32)
        rec = {"name": name}
        for k, (tag, m, size, thr) in enumerate(models):
            prob, gates = run_one(m, bgr, size, dev)
            mask = prob > thr
            cv2.imwrite(os.path.join(args.out, f"{name}_{tag}_mask.png"), mask.astype(np.uint8) * 255)
            if args.save_prob:
                cv2.imwrite(os.path.join(args.out, f"{name}_{tag}_prob.png"), (prob * 255).astype(np.uint8))
            if args.gates and gates is not None:
                cv2.imwrite(os.path.join(args.out, f"{name}_{tag}_experts.png"),
                            cv2.addWeighted(bgr, 0.5, gate_image(gates, H, W), 0.5, 0))
                rec[f"{tag}_expert_share"] = gates.mean((0, 1)).round(3).tolist()
            col = np.array(COLORS[k % len(COLORS)], np.float32)
            overlay[mask] = 0.45 * overlay[mask] + 0.55 * col
            rec[f"{tag}_area_frac"] = float(mask.mean())
        cv2.imwrite(os.path.join(args.out, f"{name}_overlay.jpg"), overlay.astype(np.uint8))
        log.append(rec)
        print(json.dumps(rec, ensure_ascii=False), flush=True)
    with open(os.path.join(args.out, "predictions.json"), "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=1)
    print(f"Xong {len(log)} ảnh -> {args.out}")


if __name__ == "__main__":
    main()
