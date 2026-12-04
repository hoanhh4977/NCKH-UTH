"""Đóng gói mã nguồn vào một kernel Kaggle (script tự giải nén code rồi chạy run_pilot.py).

python tools/make_kernel.py --dataset crack500 --total_min 130
kaggle kernels push -p kaggle/crack500
"""
import argparse
import base64
import io
import json
import os
import tarfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = {
    "crack500": dict(src="/kaggle/input", datasets=["vangiap/crack500-dataset"]),
    "indonesia": dict(src="/tmp/indonesia_raw", datasets=[]),
}

TEMPLATE = '''# Tự sinh bởi tools/make_kernel.py — không sửa tay.
import base64, io, os, subprocess, sys, tarfile
CODE = "/tmp/morphomole_code"
tarfile.open(fileobj=io.BytesIO(base64.b64decode(PAYLOAD))).extractall(CODE)
subprocess.run(["nvidia-smi"])
subprocess.run(["ls", "-R", "/kaggle/input"], stdout=open("/kaggle/working/input_tree.txt", "w"))
r = subprocess.run([sys.executable, os.path.join(CODE, "run_pilot.py"), "--dataset", "{dataset}",
                    "--src", "{src}", "--prep", "/tmp/prepared", "--work", "/kaggle/working",
                    "--total_min", "{total_min}"])
sys.exit(r.returncode)
'''


def bundle():
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for d, _, files in os.walk(ROOT):
            rel = os.path.relpath(d, ROOT)
            if rel.split(os.sep)[0] in (".git", "kaggle", "results", "tests") or "__pycache__" in rel:
                continue
            for f in files:
                if f.endswith(".py") or f == "LICENSE":
                    p = os.path.join(d, f)
                    tf.add(p, arcname=os.path.relpath(p, ROOT).replace(os.sep, "/"))
    return base64.b64encode(buf.getvalue()).decode()


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--dataset", choices=list(SOURCES), required=True)
    a.add_argument("--total_min", type=float, default=130)
    a.add_argument("--user", default=None)
    args = a.parse_args()
    user = args.user
    if user is None:
        with open(os.path.expanduser("~/.kaggle/kaggle.json")) as f:
            user = json.load(f)["username"]
    s = SOURCES[args.dataset]
    out = os.path.join(ROOT, "kaggle", args.dataset)
    os.makedirs(out, exist_ok=True)
    code = "PAYLOAD = " + repr(bundle()) + "\n" + TEMPLATE.format(dataset=args.dataset, src=s["src"],
                                                                  total_min=args.total_min)
    with open(os.path.join(out, "pilot.py"), "w", encoding="utf-8") as f:
        f.write(code)
    meta = {"id": f"{user}/morphomole-pilot-{args.dataset}", "title": f"morphomole-pilot-{args.dataset}",
            "code_file": "pilot.py", "language": "python", "kernel_type": "script", "is_private": True,
            "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
            "dataset_sources": s["datasets"], "competition_sources": [], "kernel_sources": []}
    with open(os.path.join(out, "kernel-metadata.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print("Đã tạo", out)


if __name__ == "__main__":
    main()
