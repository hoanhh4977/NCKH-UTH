"""Gộp kết quả: bảng markdown + bootstrap theo nhóm (ảnh gốc với CRACK500, video với Indonesia)."""
import glob
import json
import os
import sys

import numpy as np

REF = "morphomole"
ORDER = ["lora", "mole_noroute", "mole_nomorph", "morphomole"]
NAMES = {"lora": "LoRA đơn (r=20)", "mole_noroute": "MoLE, không giám sát định tuyến",
         "mole_nomorph": "MoLE + L_route, bỏ Hessian/Gabor", "morphomole": "MorphoMoLE-SAM (đầy đủ)"}


def group_sums(d):
    g = d["groups"]; uniq, inv = np.unique(g, return_inverse=True)
    return uniq, np.bincount(inv, d["I"]), np.bincount(inv, d["U"])


def boot_diff(a, b, B=2000, seed=0):
    ua, Ia, Ua = group_sums(a); ub, Ib, Ub = group_sums(b)
    assert (ua == ub).all()
    rng = np.random.RandomState(seed); n = len(ua); diffs = []
    for _ in range(B):
        s = rng.randint(0, n, n)
        diffs.append(Ia[s].sum() / Ua[s].sum() - Ib[s].sum() / Ub[s].sum())
    d0 = Ia.sum() / Ua.sum() - Ib.sum() / Ub.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(d0), float(lo), float(hi), n


def main(root):
    runs = {}
    for f in glob.glob(os.path.join(root, "*", "metrics.json")):
        m = json.load(open(f)); m["_dir"] = os.path.dirname(f)
        runs.setdefault(m["data"], {})[m["config"]] = m
    lines, out = [], {}
    for ds, cf in sorted(runs.items()):
        lines += [f"## {ds}", "",
                  "| Cấu hình | IoU test | F1 | mIoU/ảnh | clDice | Ngưỡng (val) | Epoch | Phút/epoch | Bộ nhớ đỉnh (GB) | Tham số học (M) | Adapter+router (K) | Suy luận (ms) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in ORDER:
            if c not in cf:
                continue
            m = cf[c]; t = m["test"]
            lines.append("| {} | {:.4f} | {:.4f} | {:.4f} | {} | {:.2f} | {} | {:.2f} | {:.2f} | {:.2f} | {:.1f} | {:.1f} |".format(
                NAMES[c], t["IoU"], t["F1"], t["mIoU_per_image"],
                f"{t['clDice']:.4f}" if "clDice" in t else "–", m["val_threshold"], m["epochs"],
                m["epoch_min_mean"], m["peak_mem_GB"], m["params"]["trainable"] / 1e6,
                m["params"]["adapter_router"] / 1e3, m["infer_ms_bs1_fp16"]))
        lines.append("")
        if REF in cf:
            a = dict(np.load(os.path.join(cf[REF]["_dir"], "test_per_image.npz")))
            lines += [f"Hiệu số IoU (MorphoMoLE − cấu hình khác), bootstrap 95% theo nhóm:", "",
                      "| So với | ΔIoU | KTC 95% | Số nhóm | Kết luận |", "|---|---|---|---|---|"]
            for c in ORDER:
                if c == REF or c not in cf:
                    continue
                b = dict(np.load(os.path.join(cf[c]["_dir"], "test_per_image.npz")))
                d0, lo, hi, n = boot_diff(a, b)
                verdict = "cải thiện" if lo > 0 else ("kém hơn" if hi < 0 else "chưa khác biệt")
                lines.append(f"| {NAMES[c]} | {d0:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {n} | {verdict} |")
                out.setdefault(ds, {})[c] = {"dIoU": d0, "ci": [lo, hi], "groups": n}
            lines.append("")
            u = cf[REF].get("expert_usage_by_route_label")
            if u:
                lines += ["Mức dùng chuyên gia trung bình theo nhãn hình thái của patch (MorphoMoLE, tập test):", "",
                          "| Nhãn patch | E1 (mảnh) | E2 (khối) | E3 (nền/nhiễu) | Số token |", "|---|---|---|---|---|"]
                for name, row, n in zip(["mảnh", "khối", "nền/nhiễu"], u, cf[REF]["route_label_token_counts"]):
                    lines.append(f"| {name} | {row[0]:.3f} | {row[1]:.3f} | {row[2]:.3f} | {int(n)} |")
                lines.append("")
    open(os.path.join(root, "results.md"), "w", encoding="utf-8").write("\n".join(lines))
    json.dump(out, open(os.path.join(root, "bootstrap.json"), "w"), indent=1)
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
