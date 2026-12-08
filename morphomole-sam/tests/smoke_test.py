"""Kiểm tra nhanh trên CPU: dữ liệu giả, SAM khởi tạo ngẫu nhiên, mỗi cấu hình chạy 1 epoch nhỏ."""
import os, subprocess, sys, tempfile
import cv2, numpy as np
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from morphomole.data import prepare, route_labels

def fake_crack500(root, n=(12, 6, 6), size=(360, 640)):
    rng = np.random.RandomState(0)
    for sp, k in zip(("train", "val", "test"), n):
        os.makedirs(f"{root}/{sp}/images", exist_ok=True); os.makedirs(f"{root}/{sp}/masks", exist_ok=True)
        for i in range(k):
            im = (rng.rand(*size, 3) * 60 + 150).astype(np.uint8); m = np.zeros(size, np.uint8)
            x0 = rng.randint(50, 500); cv2.line(m, (x0, 0), (x0 + 80, 359), 255, 3)
            if i % 3 == 0: cv2.circle(m, (320, 180), 60, 255, -1)
            im[m > 0] = 40
            name = f"2016{i:04d}_0810{i}_1_{i}"
            cv2.imwrite(f"{root}/{sp}/images/{name}.jpg", im); cv2.imwrite(f"{root}/{sp}/masks/{name}.png", m)

if __name__ == "__main__":
    m = np.zeros((64, 64), np.uint8); m[10:12, :] = 1; m[30:60, 30:60] = 1
    print("route labels:\n", route_labels(m))
    tmp = tempfile.mkdtemp()
    fake_crack500(f"{tmp}/src")
    d = prepare("crack500", f"{tmp}/src", f"{tmp}/prep", size=128, workers=2, min_pairs=4)
    for c in ["morphomole", "lora", "mole_noroute", "mole_nomorph"]:
        r = subprocess.run([sys.executable, f"{HERE}/train.py", "--data", d, "--kind", "crack", "--config", c,
                            "--out", f"{tmp}/res/crack500_{c}", "--img_size", "128", "--max_epochs", "1",
                            "--min_epochs", "1", "--workers", "0", "--bs", "2"], capture_output=True, text=True)
        print(c, "exit", r.returncode); print(r.stdout[-800:], r.stderr[-3000:])
        if r.returncode: sys.exit(1)
    # Thêm seed thứ hai và một biến thể RQ3 (đóng băng 4 block, hạng 4/2) để thử phần gộp seed của summarize
    for tag, extra in (("s1", ["--seed", "1"]), ("N4r4", ["--n_freeze", "4", "--r_shared", "4", "--r_exp", "2"])):
        r = subprocess.run([sys.executable, f"{HERE}/train.py", "--data", d, "--kind", "crack", "--config", "morphomole",
                            "--out", f"{tmp}/res/crack500_morphomole_{tag}", "--img_size", "128", "--max_epochs", "1",
                            "--min_epochs", "1", "--workers", "0", "--bs", "2"] + extra, capture_output=True, text=True)
        print(tag, "exit", r.returncode)
        if r.returncode: print(r.stderr[-3000:]); sys.exit(1)
    # Phương pháp so sánh (khởi tạo ngẫu nhiên, không tải trọng số); bỏ qua họ nào thiếu thư viện
    import importlib.util
    bases = ["segformer_b2", "upernet_convnext_t"] if importlib.util.find_spec("transformers") else []
    if importlib.util.find_spec("segmentation_models_pytorch"):
        bases += ["unet_r34", "unetpp_r34", "deeplabv3p_r101"]
    env = dict(os.environ, MORPHO_NO_PRETRAIN="1")
    for c in bases:
        r = subprocess.run([sys.executable, f"{HERE}/train.py", "--data", d, "--kind", "crack", "--config", c,
                            "--out", f"{tmp}/res/crack500_{c}", "--img_size", "128", "--max_epochs", "1",
                            "--min_epochs", "1", "--workers", "0", "--bs", "2"], capture_output=True, text=True, env=env)
        print(c, "exit", r.returncode)
        if r.returncode: print(r.stdout[-1500:], r.stderr[-3000:]); sys.exit(1)
    if importlib.util.find_spec("ultralytics"):  # YOLO-seg qua yolo_seg.py (khởi tạo ngẫu nhiên từ .yaml)
        r = subprocess.run([sys.executable, f"{HERE}/yolo_seg.py", "--data", d, "--kind", "crack", "--config", "yolo11n_seg",
                            "--out", f"{tmp}/res/crack500_yolo11n_seg", "--img_size", "128", "--max_epochs", "1",
                            "--workers", "0", "--bs", "4"], capture_output=True, text=True, env=env)
        print("yolo11n_seg exit", r.returncode)
        if r.returncode: print(r.stdout[-1500:], r.stderr[-3000:]); sys.exit(1)
    subprocess.check_call([sys.executable, f"{HERE}/summarize.py", f"{tmp}/res"])
    # Luồng B: suy luận bằng weights.pt vừa lưu, chồng hai mô hình lên cùng ảnh
    subprocess.check_call([sys.executable, f"{HERE}/predict.py", "--weights",
                           f"{tmp}/res/crack500_morphomole/weights.pt", f"{tmp}/res/crack500_lora/weights.pt"] + ([f"{tmp}/res/crack500_{bases[0]}/weights.pt"] if bases else []) + [
                           "--input", f"{tmp}/src/test/images", "--out", f"{tmp}/pred", "--gates", "--device", "cpu"])
    outs = sorted(os.listdir(f"{tmp}/pred"))
    print("predict ->", len(outs), "tệp, ví dụ", outs[:4])
    assert any(o.endswith("_experts.png") for o in outs) and "predictions.json" in outs
