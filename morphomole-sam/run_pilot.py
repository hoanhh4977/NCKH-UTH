"""Chạy thử: chuẩn bị dữ liệu, tải SAM, chia các lần chạy cho các GPU có sẵn, rồi gộp kết quả.

python run_pilot.py --dataset crack500 --src /kaggle/input/crack500-dataset --total_min 150
python run_pilot.py --dataset indonesia --src /kaggle/tmp/indo --total_min 150
"""
import argparse
import os
import subprocess
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from morphomole.data import prepare  # noqa: E402

SAM_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
KIND = {"crack500": "crack", "indonesia": "pothole"}


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", choices=list(KIND), required=True)
    a.add_argument("--src", required=True)
    a.add_argument("--work", default="/kaggle/working")
    a.add_argument("--prep", default="/kaggle/tmp/prepared")
    a.add_argument("--configs", default="morphomole,lora,mole_noroute,mole_nomorph")
    a.add_argument("--total_min", type=float, default=150, help="tổng thời gian dành cho huấn luyện")
    a.add_argument("--eval_overhead_min", type=float, default=6)
    args = a.parse_args()

    t0 = time.time()
    ckpt = os.path.join(args.prep, "..", "sam_vit_b_01ec64.pth")
    os.makedirs(args.prep, exist_ok=True)
    if not os.path.exists(ckpt):
        subprocess.check_call(["curl", "-sSL", "-o", ckpt, SAM_URL])
    data = prepare(args.dataset, args.src, args.prep, workers=os.cpu_count() or 2)
    prep_min = (time.time() - t0) / 60
    print(f"Chuẩn bị xong sau {prep_min:.1f} phút", flush=True)

    configs = args.configs.split(",")
    ngpu = max(1, torch.cuda.device_count())
    rounds = -(-len(configs) // ngpu)
    per_run = (args.total_min - prep_min) / rounds - args.eval_overhead_min
    print(f"{ngpu} GPU, {len(configs)} cấu hình, {rounds} lượt, ~{per_run:.0f} phút huấn luyện mỗi cấu hình", flush=True)
    res_root = os.path.join(args.work, "results")
    workers = max(1, (os.cpu_count() or 2) // ngpu)
    queue = list(configs); running = {}
    while queue or running:
        for gpu in range(ngpu):
            if gpu not in running and queue:
                c = queue.pop(0)
                out = os.path.join(res_root, f"{args.dataset}_{c}")
                os.makedirs(out, exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
                cmd = [sys.executable, os.path.join(HERE, "train.py"), "--data", data, "--kind", KIND[args.dataset],
                       "--config", c, "--ckpt", ckpt, "--out", out, "--time_budget_min", f"{per_run:.1f}",
                       "--workers", str(workers)]
                log = open(os.path.join(out, "log.txt"), "w")
                running[gpu] = (c, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT), log)
                print(f"[GPU{gpu}] bắt đầu {c}", flush=True)
        time.sleep(20)
        for gpu, (c, p, log) in list(running.items()):
            if p.poll() is not None:
                log.close()
                print(f"[GPU{gpu}] xong {c} (exit {p.returncode}) sau {(time.time()-t0)/60:.1f} phút", flush=True)
                if p.returncode != 0:
                    print(open(os.path.join(res_root, f"{args.dataset}_{c}", "log.txt")).read()[-3000:], flush=True)
                del running[gpu]
    subprocess.call([sys.executable, os.path.join(HERE, "summarize.py"), res_root])
    print(f"Tổng thời gian {(time.time()-t0)/60:.1f} phút", flush=True)


if __name__ == "__main__":
    main()
