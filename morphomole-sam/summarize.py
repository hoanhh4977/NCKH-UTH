"""Gộp kết quả: bảng markdown + bootstrap theo nhóm (ảnh gốc với CRACK500, video với Indonesia).

Có thể trỏ vào một thư mục results của một phiên, hoặc một thư mục chứa results của nhiều phiên
(tìm đệ quy mọi metrics.json). Các lần chạy cùng biến thể (cấu hình, số block đóng băng, hạng, ...)
nhưng khác seed được gộp: bảng báo trung bình ± độ lệch chuẩn, bootstrap cộng I và U của mọi seed.

python summarize.py ket_qua/            # ghi ket_qua/results.md và ket_qua/bootstrap.json
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from morphomole.baselines import NAMES as BASE_NAMES  # noqa: E402

ORDER = list(BASE_NAMES) + ["lora", "mole_noroute", "mole_nomorph", "morphomole"]
NAMES = {**BASE_NAMES,"lora": "LoRA đơn (r=20)", "mole_noroute": "MoLE, không giám sát định tuyến",
         "mole_nomorph": "MoLE + L_route, bỏ Hessian/Gabor", "morphomole": "MorphoMoLE-SAM (đầy đủ)"}
DEFAULT_R = {"lora": (20, 0), "mole_noroute": (8, 4), "mole_nomorph": (8, 4), "morphomole": (8, 4)}
REF = ("morphomole", 6, 0.1, 8, 4, 512, "")


def variant(m):
    c = m["cfg"]
    return (m["config"], m.get("n_freeze", 6), m.get("base_lr_mult", 0.1), c["r_shared"], c.get("r_exp", 0),
            m.get("img_size", 512), m.get("variant_tag", ""))


def vname(v):
    c, n, b, rs, re, im, tag = v
    extra = [tag] if tag else []
    if n != 6:
        extra.append(f"N={n}")
    if b == 0:
        extra.append("trọng số gốc đóng băng")
    if (rs, re) != DEFAULT_R.get(c, (rs, re)):
        extra.append(f"r={rs}" + (f"/{re}" if re else ""))
    if im != 512:
        extra.append(f"{im}px")
    return NAMES.get(c, c) + (f" [{', '.join(extra)}]" if extra else "")


def vkey(v):
    return (ORDER.index(v[0]) if v[0] in ORDER else 99, v[1], -v[2], v[3], v[5], v[6])


def load_npz(runs):
    parts = [dict(np.load(os.path.join(m["_dir"], "test_per_image.npz"))) for m in runs]
    return {k: np.concatenate([p[k] for p in parts]) for k in ("I", "U", "groups")}


def group_sums(d):
    uniq, inv = np.unique(d["groups"], return_inverse=True)
    return uniq, np.bincount(inv, d["I"]), np.bincount(inv, d["U"])


def boot_diff(a, b, B=2000, seed=0):
    ua, Ia, Ua = group_sums(a); ub, Ib, Ub = group_sums(b)
    assert (ua == ub).all(), "hai cấu hình không cùng tập test"
    rng = np.random.RandomState(seed); n = len(ua); diffs = []
    for _ in range(B):
        s = rng.randint(0, n, n)
        diffs.append(Ia[s].sum() / Ua[s].sum() - Ib[s].sum() / Ub[s].sum())
    d0 = Ia.sum() / Ua.sum() - Ib.sum() / Ub.sum()
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return float(d0), float(lo), float(hi), n


def ms(xs, f="{:.4f}"):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "–"
    return f.format(np.mean(xs)) + (" ± " + f.format(np.std(xs, ddof=1)) if len(xs) > 1 else "")


def main(root):
    runs = {}
    for f in glob.glob(os.path.join(root, "**", "metrics.json"), recursive=True):
        m = json.load(open(f, encoding="utf-8")); m["_dir"] = os.path.dirname(f)
        runs.setdefault(m["data"], {}).setdefault(variant(m), {})[m["seed"]] = m  # trùng seed: giữ bản sau
    lines, out = [], {}
    for ds, vs in sorted(runs.items()):
        lines += [f"## {ds}", "",
                  "| Biến thể | Seed | IoU test | F1 | mIoU/ảnh | clDice | Ngưỡng (val) | Epoch | Phút/epoch | Bộ nhớ đỉnh (GB) | Tham số học (M) | Adapter+router (K) | Suy luận (ms) |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for v in sorted(vs, key=vkey):
            rs = list(vs[v].values()); t = [m["test"] for m in rs]; m0 = rs[0]
            lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {:.2f} | {:.2f} | {:.2f} | {:.1f} | {:.1f} |".format(
                vname(v), ",".join(str(s) for s in sorted(vs[v])), ms([x["IoU"] for x in t]), ms([x["F1"] for x in t]),
                ms([x["mIoU_per_image"] for x in t]), ms([x.get("clDice") for x in t]),
                ms([m["val_threshold"] for m in rs], "{:.2f}"), ms([m["epochs"] for m in rs], "{:.0f}"),
                np.mean([m["epoch_min_mean"] for m in rs]), max(m["peak_mem_GB"] for m in rs),
                m0["params"]["trainable"] / 1e6, m0["params"]["adapter_router"] / 1e3,
                np.mean([m["infer_ms_bs1_fp16"] for m in rs])))
        lines.append("")
        if REF in vs:
            a = load_npz(list(vs[REF].values()))
            lines += ["Hiệu số IoU (MorphoMoLE-SAM mặc định − biến thể khác), bootstrap 95% theo nhóm, cộng mọi seed:", "",
                      "| So với | ΔIoU | KTC 95% | Số nhóm | Kết luận |", "|---|---|---|---|---|"]
            for v in sorted(vs, key=vkey):
                if v == REF:
                    continue
                # chỉ so trên các seed mà cả hai đều có, để cặp so sánh cân bằng
                common = sorted(set(vs[REF]) & set(vs[v]))
                if not common:
                    continue
                a = load_npz([vs[REF][s] for s in common]); b = load_npz([vs[v][s] for s in common])
                d0, lo, hi, n = boot_diff(a, b)
                verdict = "cải thiện" if lo > 0 else ("kém hơn" if hi < 0 else "chưa khác biệt")
                lines.append(f"| {vname(v)} | {d0:+.4f} | [{lo:+.4f}, {hi:+.4f}] | {n} | {verdict} |")
                out.setdefault(ds, {})[vname(v)] = {"dIoU": d0, "ci": [lo, hi], "groups": n, "seeds": common}
            lines.append("")
            r0 = vs[REF][min(vs[REF])]
            u = r0.get("expert_usage_by_route_label")
            if u:
                lines += [f"Mức dùng chuyên gia trung bình theo nhãn hình thái của patch (MorphoMoLE-SAM, seed {r0['seed']}, tập test):", "",
                          "| Nhãn patch | E1 (mảnh) | E2 (khối) | E3 (nền/nhiễu) | Số token |", "|---|---|---|---|---|"]
                for name, row, n in zip(["mảnh", "khối", "nền/nhiễu"], u, r0["route_label_token_counts"]):
                    lines.append(f"| {name} | {row[0]:.3f} | {row[1]:.3f} | {row[2]:.3f} | {int(n)} |")
                lines.append("")
    open(os.path.join(root, "results.md"), "w", encoding="utf-8").write("\n".join(lines))
    json.dump(out, open(os.path.join(root, "bootstrap.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
