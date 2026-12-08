"""Chạy một phiên trong plan.md theo tên: python kaggle_session.py r2s1

Notebook Kaggle chỉ cần đổi biến SESSION. Kết quả của phiên nằm ở /kaggle/working/<SESSION>/results/,
tải về máy rồi đặt vào NCKH-UTH/results/<SESSION>/.

python kaggle_session.py --list     # xem các phiên và trạng thái
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

# Số epoch cố định cho mỗi bộ, chốt sau vòng 1 (xem plan.md, cổng G1). None = chưa chốt.
EPOCHS = {"crack500": 16, "indonesia": None}
SRC = {"crack500": "/kaggle/input", "indonesia": "/tmp/indonesia_raw"}
PILOT = "morphomole,lora,mole_noroute,mole_nomorph"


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
# Y = bước (s0 tra cứu, s1 baseline chung, s2 họ SAM + đề xuất, s3 baseline chuyên biệt, s4.. cải tiến, sA ablation, sF 3 seed).
SESSIONS = {
    "smoke": ("Kiểm tra code trên dữ liệu giả (vài phút)", "smoke"),
    "r1s2": ("Indonesia: họ SAM (LoRA đơn, 2 biến thể MoLE, MorphoMoLE-SAM), 1 seed",
             [run("indonesia", fixed=False, total_min=150)]),
    "r4s2": ("CRACK500: họ SAM (LoRA đơn, 2 biến thể MoLE, MorphoMoLE-SAM), 1 seed",
             [run("crack500", fixed=False, total_min=150)]),
    # Ablation mức đóng băng / hạng LoRA (đã có code; chỉ chạy khi đã chốt phương pháp ở bộ 1)
    "r1sA_freeze": ("Indonesia: ablation mức đóng băng", freeze_sweep("indonesia")),
    "r1sA_rank": ("Indonesia: ablation hạng LoRA + cấu hình full", rank_sweep("indonesia")),
}
NOT_READY = {
    "r1s1": "Baseline U-Net, DeepLabV3+, SegFormer, YOLO11-seg: cần baselines.py (Claude đang viết).",
    "r1s3": "Baseline SOTA chuyên cho ổ gà: cần tra cứu ở r1s0 trước.",
    "r1s4": "Vòng cải tiến: Claude đề xuất sau khi phân tích r1s1-r1s3.",
    "r1sF": "Chốt 3 seed: sau khi phương pháp đã chốt.",
    **{f"r{x}s{y}": "Cần code đọc bộ dữ liệu này và upload dữ liệu lên Kaggle (Claude làm khi tới bộ này)."
       for x in (2, 3, 5, 6, 7) for y in (1, 2, 3)},
    "r4s1": "Baseline CRACK500: cần baselines.py.",
    "r4s3": "Baseline chuyên cho nứt: cần code (Claude làm khi tới bộ 4).",
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = sys.argv[1].strip()
    # không phân biệt hoa thường (r1sA = r1sa)
    s = {k.lower(): k for k in list(SESSIONS) + list(NOT_READY)}.get(s.lower(), s)
    if s == "--list":
        for k, (desc, _) in SESSIONS.items():
            print(f"{k:6s} sẵn sàng   {desc}")
        for k, why in NOT_READY.items():
            print(f"{k:6s} chưa       {why}")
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
    if "CRACK500" in desc and not os.path.isdir("/kaggle/input"):
        print("CẢNH BÁO: không thấy /kaggle/input. Phiên CRACK500 cần Add Input bộ vangiap/crack500-dataset.")
    # kiểm tra số epoch trước khi tạo thư mục, để phiên thiếu cấu hình dừng ngay
    cmds = [build(s) for build in steps]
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
