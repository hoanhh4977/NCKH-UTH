"""Tạo ảnh thật cho các hình minh họa trong đề cương (phong cách hình kiến trúc của các bài MAPR).

Lấy vài video từ bộ ổ gà Indonesia (Mendeley 5bwfg4v4cd v3, CC BY 4.0) bằng HTTP range, không tải cả 1 GB,
chọn khung có mask lớn nhất, rồi xuất:
  input.png        ảnh RGB 512x512
  gt.png           mask nhãn (trắng trên đen)
  overlay.png      ảnh chồng mask nhãn (đỏ bán trong suốt), dùng minh họa đầu ra
  hessian.png      bản đồ đáp ứng Hessian dạng đường (sigma=2)
  gabor.png        năng lượng Gabor (tổng 4 hướng)
  route.png        nhãn định tuyến theo patch 32x32 (3 màu)
  prob.png         bản đồ xác suất minh họa (mask nhãn làm mờ)

python tools/make_figure_assets.py <thư mục đầu ra>
"""
import io
import os
import sys
import urllib.request
import zipfile

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from morphomole.data import route_labels  # noqa: E402
from morphomole.model import MorphFeatures  # noqa: E402

S3 = "https://prod-dcd-datasets-public-files-eu-west-1.s3.eu-west-1.amazonaws.com/6d9fa588-340c-42aa-91d0-b8fb3226d15c"
UA = {"User-Agent": "Mozilla/5.0"}


class HttpRange(io.RawIOBase):
    def __init__(self, url):
        self.url, self.pos = url, 0
        r = urllib.request.urlopen(urllib.request.Request(url, method="HEAD", headers=UA))
        self.size = int(r.headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        req = urllib.request.Request(self.url, headers=dict(UA, Range=f"bytes={self.pos}-{end}"))
        data = urllib.request.urlopen(req).read()
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def frames(zf, name, tmp):
    with open(tmp, "wb") as f:
        f.write(zf.read(name))
    cap, out = cv2.VideoCapture(tmp), []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        out.append(fr)
    return out


def main(out_dir, n_videos=12):
    os.makedirs(out_dir, exist_ok=True)
    zf = zipfile.ZipFile(io.BufferedReader(HttpRange(S3), buffer_size=1 << 16))
    vids = sorted(n for n in zf.namelist() if n.startswith("pothole_video/train/rgb/") and n.endswith(".mp4"))
    best = None
    tmp = os.path.join(out_dir, "_tmp.mp4")
    for v in vids[:n_videos]:
        m = v.replace("/rgb/", "/mask/")
        mf = frames(zf, m, tmp)
        fracs = [((cv2.cvtColor(x, cv2.COLOR_BGR2GRAY) > 127).mean()) for x in mf]
        i = int(np.argmax(fracs))
        print(v, f"max mask {fracs[i]:.3f} at frame {i}")
        if best is None or fracs[i] > best[0]:
            best = (fracs[i], v, m, i)
    _, v, m, i = best
    rgb = frames(zf, v, tmp)[i]
    msk = frames(zf, m, tmp)[i]
    os.remove(tmp)
    S = 512
    im = cv2.resize(rgb, (S, S), interpolation=cv2.INTER_AREA)
    gt = (cv2.resize(cv2.cvtColor(msk, cv2.COLOR_BGR2GRAY), (S, S)) > 127).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "input.png"), im)
    cv2.imwrite(os.path.join(out_dir, "gt.png"), gt * 255)
    ov = im.copy(); red = np.zeros_like(im); red[..., 2] = 255
    ov[gt > 0] = (0.45 * im[gt > 0] + 0.55 * red[gt > 0]).astype(np.uint8)
    cnts, _ = cv2.findContours(gt, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(ov, cnts, -1, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(out_dir, "overlay.png"), ov)
    prob = cv2.GaussianBlur(gt.astype(np.float32), (0, 0), 6)
    cv2.imwrite(os.path.join(out_dir, "prob.png"),
                cv2.applyColorMap((prob / max(prob.max(), 1e-6) * 255).astype(np.uint8), cv2.COLORMAP_VIRIDIS))

    # Đặc trưng hình thái ở độ phân giải điểm ảnh (cùng bộ lọc với MorphFeatures)
    mf = MorphFeatures()
    x = torch.from_numpy(im[:, :, ::-1].copy()).permute(2, 0, 1).float()[None] / 255
    g = (0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2])[:, None]
    r = torch.nn.functional.conv2d(torch.nn.functional.pad(g, [12] * 4, mode="reflect"), mf.k)[0]
    dxx, dyy, dxy = r[3], r[4], r[5]  # sigma = 2
    tmp_ = torch.sqrt((dxx - dyy) ** 2 + 4 * dxy ** 2 + 1e-12)
    l1, l2 = (dxx + dyy + tmp_) / 2, (dxx + dyy - tmp_) / 2
    big = torch.where(l1.abs() > l2.abs(), l1, l2)
    ridge = torch.relu(big).numpy()
    gab = r[9:].abs().sum(0).numpy()

    def save_map(a, name, cmap=cv2.COLORMAP_INFERNO):
        a = np.clip(a / (np.percentile(a, 99.5) + 1e-9), 0, 1)
        cv2.imwrite(os.path.join(out_dir, name), cv2.applyColorMap((a * 255).astype(np.uint8), cmap))
    save_map(ridge, "hessian.png")
    save_map(gab, "gabor.png")

    z = route_labels(gt)
    pal = np.array([[60, 80, 220], [40, 160, 40], [200, 200, 200]], np.uint8)  # BGR: mảnh đỏ, khối lục, nền xám
    zc = cv2.resize(pal[z], (S, S), interpolation=cv2.INTER_NEAREST)
    zc = (0.55 * zc + 0.45 * im).astype(np.uint8)
    for k in range(0, S, 16):
        zc[k, :] = (zc[k, :] * 0.6).astype(np.uint8); zc[:, k] = (zc[:, k] * 0.6).astype(np.uint8)
    cv2.imwrite(os.path.join(out_dir, "route.png"), zc)
    with open(os.path.join(out_dir, "SOURCE.txt"), "w") as f:
        f.write(f"Pothole video dataset (Ihsan, Amrizal, Harjoko, Data in Brief 2024), CC BY 4.0. {v}, frame {i}, "
                f"mask fraction {best[0]:.3f}; route hist {np.bincount(z.ravel(), minlength=3).tolist()}\n")
    print("saved to", out_dir, "from", v, "frame", i)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "figures/assets")
