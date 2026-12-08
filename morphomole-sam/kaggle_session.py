"""Chạy một phiên trong plan.md theo tên: python kaggle_session.py r2s1

Notebook Kaggle chỉ cần đổi biến SESSION. Kết quả của phiên nằm ở /kaggle/working/<SESSION>/results/,
tải về máy rồi đặt vào NCKH-UTH/results/<SESSION>/.

python kaggle_session.py --list     # xem các phiên và trạng thái
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Số epoch cố định, giống nhau cho mọi phương pháp trên cùng một bộ (so sánh công bằng). None = chưa chốt.
EPOCHS = {"crack500": 16, "indonesia": 20}
SRC = {"crack500": "/kaggle/input", "indonesia": "/tmp/indonesia_raw"}
PILOT = "morphomole,lora,mole_noroute,mole_nomorph"
# Bước s1 gồm 10 phương pháp, tách hai phiên (mỗi phiên Kaggle tối đa 12 giờ), mỗi phiên 5 mô hình.
# a: họ SAM + U-Net; b: các baseline CNN/Transformer còn lại. Xếp nặng trước để hai GPU xong gần cùng lúc.
S1A = "morphomole,lora,mole_noroute,mole_nomorph,unet_r34"
S1B = "segformer_b5,deeplabv3p_r101,upernet_convnext_t,segformer_b2,unetpp_r34"
# Bước s2: YOLO-seg (YOLOv8-seg là phương pháp tốt nhất đã công bố trên bộ Indonesia, BDCC 2026)
YOLOS = "yolo11l_seg,yolo11m_seg,yolov8m_seg,yolo11n_seg,yolov8n_seg"


def run(ds, *, configs=PILOT, seeds="0", n_freeze="6", extra="", fixed=True, total_min=600):
    """Một lệnh run_pilot.py. fixed=True: số epoch cố định theo EPOCHS."""
    def build(session):
        tr = extra
        if fixed:
            if EPOCHS[ds] is None:
                sys.exit(f"Chưa chốt số epoch cho {ds}. Chạy phiên họ SAM (s2) của bộ này trước để đo số epoch, rồi sửa EPOCHS trong kaggle_session.py.")
            tr = f"--min_epochs {EPOCHS[ds]} --max_epochs {EPOCHS[ds]} {extra}".strip()
        cmd = [sys.executable, os.path.join(HERE, "run_pilot.py"), "--dataset", ds, "--src", SRC[ds],
               "--prep", "/tmp/prepared", "--work", f"/kaggle/working/{session}", "--configs", configs,
               "--seeds", seeds, "--n_freeze", n_freeze, "--total_min", str(total_min)]
        return cmd + ([f"--train_args={tr}"] if tr else [])  # dạng "=" vì giá trị bắt đầu bằng "--"
    return build


def rank_sweep(ds):
    steps = [run(ds, configs="morphomole", extra=f"--r_shared {r} --r_exp {r // 2}", total_min=300) for r in (4, 16, 32, 64)]
    steps.append(run(ds, configs="morphomole", n_freeze="0", extra="--r_shared 64 --r_exp 32", total_min=300))
    return steps


def freeze_sweep(ds):
    return [run(ds, configs="morphomole", n_freeze="0,4,8,12"),
            run(ds, configs="morphomole", n_freeze="0", extra="--base_lr_mult 0", total_min=300)]


# Tên phiên rXsY: X = bộ dữ liệu (1 Indonesia, 2 Pothole-600, 3 PothRGBD, 4 CRACK500, 5 DeepCrack, 6 CFD, 7 GAPs384),
# Y = bước (s0 tra cứu, s1 nhiều phương pháp, s2 YOLO + SOTA chuyên biệt, s3.. cải tiến, sA ablation, sF 3 seed).
SESSIONS = {
    "smoke": ("Kiểm tra code trên dữ liệu giả (vài phút)", "smoke"),
    "r1s1a": ("Indonesia: họ SAM (LoRA, 2 biến thể MoLE, MorphoMoLE-SAM) + U-Net, 1 seed, 20 epoch",
              [run("indonesia", configs=S1A)]),
    "r1s1b": ("Indonesia: SegFormer-B5/B2, DeepLabV3+, UPerNet, UNet++, 1 seed, 20 epoch",
              [run("indonesia", configs=S1B)]),
    "r1s2a": ("Indonesia: YOLOv8-seg, YOLO11-seg (5 cỡ), 1 seed, 20 epoch như mọi phương pháp",
              [run("indonesia", configs=YOLOS)]),
    "r1s2b": ("Indonesia: YOLOv8-seg, YOLO11-seg (5 cỡ), 1 seed, 100 epoch (theo bài BDCC 2026)",
              [run("indonesia", configs=YOLOS, fixed=False, extra="--min_epochs 100 --max_epochs 100")]),
    "r4s1a": ("CRACK500: họ SAM + U-Net, 1 seed, 16 epoch", [run("crack500", configs=S1A)]),
    "r4s1b": ("CRACK500: SegFormer-B5/B2, DeepLabV3+, UPerNet, UNet++, 1 seed, 16 epoch", [run("crack500", configs=S1B)]),
    "r4s2a": ("CRACK500: YOLO-seg (5 cỡ), 1 seed, 16 epoch", [run("crack500", configs=YOLOS)]),
    # Ablation mức đóng băng / hạng LoRA (đã có code; chỉ chạy khi đã chốt phương pháp ở bộ 1)
    "r1sA_freeze": ("Indonesia: ablation mức đóng băng", freeze_sweep("indonesia")),
    "r1sA_rank": ("Indonesia: ablation hạng LoRA + cấu hình full", rank_sweep("indonesia")),
}
NOT_READY = {
    "r1s3": "Vòng cải tiến: Claude đề xuất sau khi phân tích r1s1, r1s2.",
    "r1sF": "Chốt 3 seed: sau khi phương pháp đã chốt.",
    **{f"r{x}s{y}": "Cần code đọc bộ dữ liệu này và upload dữ liệu lên Kaggle (Claude làm khi tới bộ này)."
       for x in (2, 3, 5, 6, 7) for y in ("1a", "1b", "2a", "2b")},
    "r4s2b": "Baseline chuyên cho nứt (DeepCrack, SCSegamba, ...): cần code (Claude làm khi tới bộ 4).",
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = sys.argv[1].strip()
    # không phân biệt hoa thường (r1sA = r1sa)
    s = {k.lower(): k for k in list(SESSIONS) + list(NOT_READY)}.get(s.lower(), s)
    if s == "--list":
        for k, (desc, _) in SESSIONS.items():
            print(f"{k:7s} sẵn sàng   {desc}")
        for k, why in NOT_READY.items():
            print(f"{k:7s} chưa       {why}")
        return
    if s in NOT_READY:
        sys.exit(f"Phiên {s} chưa chạy được: {NOT_READY[s]}")
    if s not in SESSIONS:
        sys.exit(f"Không có phiên '{s}'. Các phiên: {', '.join(SESSIONS)}")
    desc, steps = SESSIONS[s]
    print(f"=== {s}: {desc}", flush=True)
    if steps == "smoke":
        sys.exit(subprocess.call([sys.executable, os.path.join(HERE, "tests", "smoke_test.py")]))
    if not os.path.isdir("/kaggle/working"):
        sys.exit("Phiên huấn luyện chỉ chạy trên Kaggle (không thấy /kaggle/working). Trên máy chỉ dùng: smoke, --list.")
    if desc.startswith("Indonesia"):
        sys.path.insert(0, HERE)
        from morphomole.data import _find_indonesia_root, _find_indonesia_zip, describe_dir
        if not (_find_indonesia_root(SRC["indonesia"]) or _find_indonesia_root("/kaggle/input")
                or _find_indonesia_zip("/kaggle/input")):
            print("Nội dung /kaggle/input hiện có:\n" + describe_dir("/kaggle/input"), flush=True)
            sys.exit("Không thấy bộ Indonesia trong /kaggle/input (cần thư mục có train/rgb, train/mask, test/rgb, "
                     "hoặc tệp pothole_video*.zip). Mendeley chặn tải tự động, nên cần: + Add Input -> chọn "
                     "Kaggle Dataset riêng tư chứa pothole_video. Xem plan.md, mục 'Đưa dữ liệu lên Kaggle'.")
    if "CRACK500" in desc and not os.path.isdir("/kaggle/input"):
        print("CẢNH BÁO: không thấy /kaggle/input. Phiên CRACK500 cần Add Input bộ vangiap/crack500-dataset.")
    # kiểm tra số epoch trước khi tạo thư mục, để phiên thiếu cấu hình dừng ngay
    cmds = [build(s) for build in steps]
    if any(b in " ".join(" ".join(c) for c in cmds) for b in ("unet", "deeplab")):
        try:
            import segmentation_models_pytorch  # noqa: F401
        except ImportError:
            print("Cài segmentation-models-pytorch ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "segmentation-models-pytorch"])
    if "yolo" in " ".join(" ".join(c) for c in cmds):
        try:
            import ultralytics  # noqa: F401
        except ImportError:
            print("Cài ultralytics ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "ultralytics"])
    os.makedirs(f"/kaggle/working/{s}", exist_ok=True)
    with open(f"/kaggle/working/{s}/SESSION.txt", "w", encoding="utf-8") as f:
        commit = subprocess.run(["git", "-C", HERE, "log", "--oneline", "-1"], capture_output=True, text=True, encoding="utf-8", errors="replace").stdout
        f.write(f"{s}: {desc}\ncommit: {commit}")
    for i, cmd in enumerate(cmds, 1):
        print(f"--- bước {i}/{len(cmds)}: {' '.join(cmd[1:])}", flush=True)
        rc = subprocess.call(cmd)
        if rc:
            sys.exit(f"Bước {i} lỗi (exit {rc}).")
    print(f"=== Xong {s}. Kết quả: /kaggle/working/{s}/results/", flush=True)


if __name__ == "__main__":
    main()
