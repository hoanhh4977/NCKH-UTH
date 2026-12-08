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
                sys.exit(f"Chưa chốt số epoch cho {ds}. Chạy vòng 1 của bộ này trước, rồi sửa EPOCHS trong kaggle_session.py.")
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


SESSIONS = {
    "smoke": ("Kiểm tra code trên dữ liệu giả (vài phút)", "smoke"),
    # Vòng 1: chạy thử, số epoch tự chọn theo thời gian
    "r1s1": ("Chạy thử CRACK500, 4 cấu hình, 1 seed", [run("crack500", fixed=False, total_min=150)]),
    "r1s2": ("Chạy thử Indonesia, 4 cấu hình, 1 seed", [run("indonesia", fixed=False, total_min=150)]),
    # Vòng 2: RQ1, RQ2 đủ 3 seed, số epoch cố định
    "r2s1": ("RQ1/RQ2 CRACK500, seed 0-2", [run("crack500", seeds="0,1,2")]),
    "r2s2": ("RQ1/RQ2 Indonesia, seed 0-2", [run("indonesia", seeds="0,1,2")]),
    # Vòng 3: RQ3
    "r3s1": ("Mức đóng băng, CRACK500", freeze_sweep("crack500")),
    "r3s2": ("Mức đóng băng, Indonesia", freeze_sweep("indonesia")),
    "r3s3": ("Hạng LoRA + cấu hình full, CRACK500", rank_sweep("crack500")),
    "r3s4": ("Hạng LoRA + cấu hình full, Indonesia", rank_sweep("indonesia")),
}
NOT_READY = {
    "r3s5": "Thêm seed cho biến thể RQ3: quyết định sau r3s1-r3s4.",
    "r3s6": "Thêm seed cho biến thể RQ3: quyết định sau r3s1-r3s4.",
    **{f"r4s{i}": "Baseline: cần baselines.py (Claude viết trước vòng 4)." for i in range(1, 9)},
    **{f"r5s{i}": "Ablation vòng 5: cần bổ sung code (Claude làm trước vòng 5)." for i in range(1, 5)},
    "r6s1": "Nghiên cứu điển hình: chạy predict.py, lệnh trong plan.md (cần video và weights.pt làm Input).",
}


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    s = sys.argv[1].strip().lower()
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
    if "CRACK500" in desc and not os.path.isdir("/kaggle/input"):
        print("CẢNH BÁO: không thấy /kaggle/input. Phiên CRACK500 cần Add Input bộ vangiap/crack500-dataset.")
    os.makedirs(f"/kaggle/working/{s}", exist_ok=True)
    with open(f"/kaggle/working/{s}/SESSION.txt", "w", encoding="utf-8") as f:
        commit = subprocess.run(["git", "-C", HERE, "log", "--oneline", "-1"], capture_output=True, text=True).stdout
        f.write(f"{s}: {desc}\ncommit: {commit}")
    for i, build in enumerate(steps, 1):
        cmd = build(s)
        print(f"--- bước {i}/{len(steps)}: {' '.join(cmd[1:])}", flush=True)
        rc = subprocess.call(cmd)
        if rc:
            sys.exit(f"Bước {i} lỗi (exit {rc}).")
    print(f"=== Xong {s}. Kết quả: /kaggle/working/{s}/results/", flush=True)


if __name__ == "__main__":
    main()
