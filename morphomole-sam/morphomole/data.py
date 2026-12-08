"""Chuẩn bị dữ liệu và Dataset.

Mọi bộ dữ liệu được đưa về cùng một dạng trong thư mục `prepared/<tên bộ>/`:
    {split}_img.npy   uint8 (N, S, S, 3)
    {split}_mask.npy  uint8 (N, S, S)     giá trị {0, 1}
    {split}_route.npy uint8 (N, S/16, S/16) nhãn định tuyến theo patch
    {split}_meta.json danh sách tên mẫu và nhóm (ảnh gốc / video) để bootstrap
"""
import glob
import json
import os
import re
import subprocess
from multiprocessing import Pool

import cv2
import numpy as np
import torch
from skimage.morphology import skeletonize
from torch.utils.data import Dataset

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")
PATCH = 16

# Nhãn định tuyến: 0 = mảnh (thin), 1 = khối (blob), 2 = nền/nhiễu
ROUTE_NAMES = ["manh", "khoi", "nen_nhieu"]


def route_labels(mask, patch=PATCH, rho=0.02, w0=5.0):
    """Gán nhãn định tuyến cho từng patch từ mask nhị phân.

    w = |M| / |skel(M)| là độ dày trung bình (diện tích chia độ dài đường tâm).
    Patch có tỉ lệ diện tích hư hỏng < rho -> nền/nhiễu (2);
    ngược lại w < w0 -> mảnh (0), w >= w0 -> khối (1).
    """
    H, W = mask.shape
    gh, gw = H // patch, W // patch
    m = (mask > 0).astype(np.float32)
    sk = skeletonize(m > 0).astype(np.float32)
    area = m.reshape(gh, patch, gw, patch).sum((1, 3))
    skl = sk.reshape(gh, patch, gw, patch).sum((1, 3))
    z = np.full((gh, gw), 2, np.uint8)
    fg = area >= rho * patch * patch
    w = np.where(skl > 0, area / np.maximum(skl, 1), np.inf)
    z[fg & (w < w0)] = 0
    z[fg & (w >= w0)] = 1
    return z


# ----------------------------------------------------------------------------
# CRACK500 (bản trên Kaggle, cấu trúc thư mục có thể khác nhau nên dò tự động)
# ----------------------------------------------------------------------------
def _split_of(path):
    parts = [s.lower() for s in path.replace("\\", "/").split("/")]
    for s in reversed(parts[:-1]):
        if s in ("train", "training", "traindata", "train_data"):
            return "train"
        if s in ("val", "valid", "validation", "valdata", "val_data"):
            return "val"
        if s in ("test", "testing", "testdata", "test_data"):
            return "test"
    return None


def _is_mask_path(path):
    q = path.replace("\\", "/").lower()
    return any(k in q for k in ("/mask", "/masks", "/label", "/labels", "/gt", "groundtruth", "_mask."))


def _norm_stem(path):
    s = os.path.splitext(os.path.basename(path))[0]
    return re.sub(r"(_mask|_label|_gt)$", "", s, flags=re.I)


def crack500_group(stem):
    # Ảnh cắt từ cùng một ảnh gốc có tiền tố chung dạng "20160222_081011"
    # Bản Kaggle thêm tiền tố "CRACK500_" vào tên tệp; bỏ đi, nếu không mọi ảnh cùng ngày bị gộp chung một nhóm
    stem = re.sub(r"^crack500[_-]", "", stem, flags=re.I)
    p = stem.split("_")
    return "_".join(p[:2]) if len(p) >= 2 else stem


def find_crack500(root, min_pairs=100):
    files = [p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True)
             if p.lower().endswith(IMG_EXT)]
    buckets = {}
    for p in files:
        sp = _split_of(p)
        if sp is None:
            continue
        buckets.setdefault((sp, _norm_stem(p)), []).append(p)
    pairs = {"train": [], "val": [], "test": []}
    for (sp, stem), ps in buckets.items():
        if len(ps) < 2:
            continue
        masks = [p for p in ps if _is_mask_path(p)]
        imgs = [p for p in ps if not _is_mask_path(p)]
        if not masks:  # cùng thư mục: .jpg là ảnh, .png là mask
            masks = [p for p in ps if p.lower().endswith(".png")]
            imgs = [p for p in ps if not p.lower().endswith(".png")]
        if len(masks) >= 1 and len(imgs) >= 1:
            pairs[sp].append((imgs[0], masks[0], stem, crack500_group(stem)))
    for sp in pairs:
        pairs[sp].sort(key=lambda t: t[2])
    print("CRACK500 pairs:", {k: len(v) for k, v in pairs.items()}, flush=True)
    if pairs["train"]:
        print("  example:", pairs["train"][0][:2], flush=True)
    if len(pairs["train"]) < min_pairs or len(pairs["test"]) < min_pairs // 2:
        raise RuntimeError("Không dò được cấu trúc CRACK500 trong " + root)
    if len(pairs["val"]) == 0:  # không có val: tách 10% train theo nhóm ảnh gốc
        groups = sorted({t[3] for t in pairs["train"]})
        rng = np.random.RandomState(0)
        val_g = set(rng.choice(groups, max(1, len(groups) // 10), replace=False))
        pairs["val"] = [t for t in pairs["train"] if t[3] in val_g]
        pairs["train"] = [t for t in pairs["train"] if t[3] not in val_g]
    return pairs


def _load_pair(args):
    img_p, mask_p, name, group, size = args
    im = cv2.imread(img_p, cv2.IMREAD_COLOR)[:, :, ::-1]
    m = cv2.imread(mask_p, cv2.IMREAD_GRAYSCALE)
    im = cv2.resize(im, (size, size), interpolation=cv2.INTER_AREA)
    m = cv2.resize((m > 127).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    return [(np.ascontiguousarray(im), m, route_labels(m), name, group)]


# ----------------------------------------------------------------------------
# Bộ video ổ gà Indonesia (Ihsan và cs., Data in Brief 2024; Mendeley 5bwfg4v4cd v3)
# ----------------------------------------------------------------------------
INDO_URL = ("https://data.mendeley.com/public-files/datasets/5bwfg4v4cd/files/"
            "3ca42bc8-8852-47ae-adb6-c1df78e6277e/file_downloaded")


def _find_indonesia_root(base, max_depth=6):
    """Tìm thư mục chứa train/rgb, train/mask, test/rgb (cấu trúc của pothole_video.zip)."""
    if not os.path.isdir(base):
        return None
    base = os.path.abspath(base)
    for cur, dirs, _ in os.walk(base, followlinks=True):
        if cur[len(base):].count(os.sep) >= max_depth:
            dirs[:] = []
            continue
        if all(os.path.isdir(os.path.join(cur, *p)) for p in (("train", "rgb"), ("train", "mask"), ("test", "rgb"))):
            return cur
    return None


def _find_indonesia_zip(base, max_depth=6):
    """Kaggle có thể giữ nguyên tệp zip thay vì giải nén: tìm pothole_video*.zip."""
    if not os.path.isdir(base):
        return None
    base = os.path.abspath(base)
    for cur, dirs, files in os.walk(base, followlinks=True):
        if cur[len(base):].count(os.sep) >= max_depth:
            dirs[:] = []
        for f in files:
            if f.lower().endswith(".zip") and "pothole" in f.lower():
                return os.path.join(cur, f)
    return None


def describe_dir(base, depth=4, max_entries=12):
    """In cây thư mục rút gọn (để chẩn đoán khi không tìm thấy dữ liệu)."""
    lines = []
    if not os.path.isdir(base):
        return f"{base}: không tồn tại"
    base = os.path.abspath(base)
    for cur, dirs, files in os.walk(base, followlinks=True):
        lvl = cur[len(base):].count(os.sep)
        if lvl >= depth:
            dirs[:] = []
            continue
        dirs.sort()
        lines.append("  " * lvl + os.path.basename(cur) + f"/  ({len(dirs)} thư mục, {len(files)} tệp"
                     + (f", ví dụ {sorted(files)[:3]}" if files else "") + ")")
        if len(lines) > 60:
            lines.append("  ..."); break
        del dirs[max_entries:]
    return "\n".join(lines)


def download_indonesia(dst, search=("/kaggle/input",)):
    """Ưu tiên bản đã có: trong dst hoặc Kaggle Dataset đã Add Input (thư mục hoặc zip). Không có thì thử Mendeley."""
    for base in (dst,) + tuple(search):
        root = _find_indonesia_root(base)
        if root:
            print("Dùng dữ liệu Indonesia có sẵn:", root, flush=True)
            return root
    for base in search:
        z = _find_indonesia_zip(base)
        if z:
            print("Giải nén", z, "->", dst, flush=True)
            os.makedirs(dst, exist_ok=True)
            subprocess.check_call(["unzip", "-q", "-o", z, "-d", dst])
            root = _find_indonesia_root(dst)
            if root:
                return root
    os.makedirs(dst, exist_ok=True)
    z = os.path.join(dst, "pothole_video.zip")
    subprocess.call(["curl", "-sSL", "-o", z, INDO_URL])
    with open(z, "rb") as f:
        is_zip = f.read(4) == b"PK\x03\x04"
    if not is_zip:
        os.remove(z)
        raise RuntimeError(
            "Không tải được bộ Indonesia từ Mendeley (trang trả về HTML, thường do Cloudflare chặn tải tự động). "
            "Hãy upload thư mục data/indonesia/pothole_video thành Kaggle Dataset riêng tư rồi Add Input vào notebook; "
            "code sẽ tự tìm trong /kaggle/input.")
    subprocess.check_call(["unzip", "-q", "-o", z, "-d", dst])
    os.remove(z)
    return _find_indonesia_root(dst)


def _read_frames(path, idx):
    cap = cv2.VideoCapture(path)
    out, i = {}, 0
    want = set(idx)
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            out[i] = fr
        i += 1
    cap.release()
    return out, i


def _load_video(args):
    rgb_p, mask_p, vid, stride, size = args
    fr_idx = list(range(0, 48, stride))
    rgb, n1 = _read_frames(rgb_p, fr_idx)
    msk, n2 = _read_frames(mask_p, fr_idx)
    res = []
    for i in fr_idx:
        if i not in rgb or i not in msk:
            continue
        im = cv2.resize(rgb[i][:, :, ::-1], (size, size), interpolation=cv2.INTER_AREA)
        g = cv2.cvtColor(msk[i], cv2.COLOR_BGR2GRAY)
        m = cv2.resize((g > 127).astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
        res.append((np.ascontiguousarray(im), m, route_labels(m), f"{vid}_{i:02d}", vid))
    return res


def find_indonesia(root, stride=8):
    pairs = {}
    for sp in ("train", "val", "test"):
        vids = sorted(glob.glob(os.path.join(root, sp, "rgb", "*.mp4")))
        lst = []
        for v in vids:
            vid = os.path.splitext(os.path.basename(v))[0]
            m = os.path.join(root, sp, "mask", os.path.basename(v))
            if os.path.exists(m):
                lst.append((v, m, vid, stride))
        pairs[sp] = lst
    print("Indonesia videos:", {k: len(v) for k, v in pairs.items()}, flush=True)
    return pairs


def _write(out_dir, split, items):
    os.makedirs(out_dir, exist_ok=True)
    np.save(os.path.join(out_dir, f"{split}_img.npy"), np.stack([t[0] for t in items]))
    np.save(os.path.join(out_dir, f"{split}_mask.npy"), np.stack([t[1] for t in items]))
    np.save(os.path.join(out_dir, f"{split}_route.npy"), np.stack([t[2] for t in items]))
    z = np.stack([t[2] for t in items])
    meta = {"names": [t[3] for t in items], "groups": [t[4] for t in items],
            "route_hist": np.bincount(z.ravel(), minlength=3).tolist(),
            "empty_masks": int(sum(int(t[1].sum() == 0) for t in items))}
    with open(os.path.join(out_dir, f"{split}_meta.json"), "w") as f:
        json.dump(meta, f)
    return meta


def prepare(name, src, out_root, size=512, workers=4, min_pairs=100):
    out_dir = os.path.join(out_root, name)
    if os.path.exists(os.path.join(out_dir, "test_meta.json")):
        print("Đã có dữ liệu chuẩn bị:", out_dir, flush=True)
        return out_dir
    if name == "crack500":
        pairs = find_crack500(src, min_pairs)
        jobs = {sp: [(a, b, c, d, size) for a, b, c, d in v] for sp, v in pairs.items()}
        fn = _load_pair
    elif name == "indonesia":
        root = download_indonesia(src)
        pairs = find_indonesia(root)
        jobs = {sp: [(a, b, c, s, size) for a, b, c, s in v] for sp, v in pairs.items()}
        fn = _load_video
    else:
        raise ValueError(name)
    summary = {}
    with Pool(workers) as pool:
        for sp, js in jobs.items():
            items = [t for r in pool.map(fn, js, chunksize=4) for t in r]
            meta = _write(out_dir, sp, items)
            summary[sp] = {"samples": len(items), "groups": len(set(meta["groups"])),
                           "empty_masks": meta["empty_masks"], "route_hist": meta["route_hist"]}
            print(name, sp, summary[sp], flush=True)
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump({"name": name, "size": size, "splits": summary}, f, indent=1)
    return out_dir


class NpyDataset(Dataset):
    def __init__(self, d, split, aug=False):
        self.img = np.load(os.path.join(d, f"{split}_img.npy"), mmap_mode="r")
        self.mask = np.load(os.path.join(d, f"{split}_mask.npy"), mmap_mode="r")
        self.route = np.load(os.path.join(d, f"{split}_route.npy"), mmap_mode="r")
        with open(os.path.join(d, f"{split}_meta.json")) as f:
            self.meta = json.load(f)
        self.aug = aug

    def __len__(self):
        return len(self.img)

    def __getitem__(self, i):
        im = np.array(self.img[i]); m = np.array(self.mask[i]); z = np.array(self.route[i])
        if self.aug:
            if np.random.rand() < 0.5:
                im, m, z = im[:, ::-1], m[:, ::-1], z[:, ::-1]
            if np.random.rand() < 0.5:
                im, m, z = im[::-1], m[::-1], z[::-1]
            k = np.random.randint(4)
            im, m, z = np.rot90(im, k), np.rot90(m, k), np.rot90(z, k)
        im = torch.from_numpy(np.ascontiguousarray(im)).permute(2, 0, 1).float() / 255.0
        if self.aug:
            a = 1.0 + 0.2 * (np.random.rand() - 0.5) * 2
            b = 0.1 * (np.random.rand() - 0.5) * 2
            im = (im * a + b).clamp(0, 1)
        m = torch.from_numpy(np.ascontiguousarray(m)).float()[None]
        z = torch.from_numpy(np.ascontiguousarray(z)).long()
        return im, m, z, i
