import argparse
import csv
import json
import platform
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import torch
import torchvision

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import (
    CalibrationDataReader,
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image
from sklearn.metrics import f1_score
from torchvision import transforms

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EXPECTED_SPLIT = {"train": (1200, 11993084), "test": (1502, 33351444)}
EXPECTED_CALIB = {
    "n": 200,
    "sum": 1921470,
    "classes": {"buildings": 40, "forest": 35, "glacier": 36, "mountain": 33, "sea": 29, "street": 27},
}
BASE = Path(__file__).resolve().parent


def default_path(name):
    local = BASE / name
    return str(local if local.exists() else BASE.parent / "lab3" / name)


BATCH = 64
ROUNDS = 3
WARMUP = 20
MEASURES = 100


def num_name(name):
    return int(re.search(r"\d+", Path(name).stem).group())


def read_split(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def image_path(data_root, row):
    folder = "seg_train" if row["part"] == "train" else "seg_test"
    return Path(data_root) / folder / folder / row["label"] / row["file"]


def make_transform(size):
    return transforms.Compose(
        [transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )


def load_array(path, tf):
    return tf(Image.open(path).convert("RGB")).numpy().astype(np.float32)


def make_session(path):
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])


def batched_logits_ort(sess, x):
    out = []
    for i in range(0, len(x), BATCH):
        out.append(sess.run(None, {"input": x[i : i + BATCH]})[0])
    return np.concatenate(out)


def batched_logits_torch(model, x):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), BATCH):
            out.append(model(torch.from_numpy(x[i : i + BATCH])).numpy())
    return np.concatenate(out)


def quality(pred, y, ref):
    return {
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "accuracy": float((pred == y).mean()),
        "agreement": float((pred == ref).mean()),
    }


def paired(pred_q, pred_ref, y):
    ok_q = pred_q == y
    ok_r = pred_ref == y
    b = int((ok_q & ~ok_r).sum())
    c = int((~ok_q & ok_r).sum())
    n = len(y)
    thr = 2 * float(np.sqrt(b + c))
    if abs(b - c) <= thr:
        verdict = "не відрізняється від шуму"
    else:
        verdict = "INT8 краще" if b > c else "INT8 гірше"
    return {
        "b": b,
        "c": c,
        "delta_acc": (b - c) / n,
        "se_paired": float(np.sqrt(b + c) / n),
        "abs_b_minus_c": abs(b - c),
        "threshold_2sqrt_bc": thr,
        "verdict": verdict,
    }


class Reader(CalibrationDataReader):
    def __init__(self, paths, tf, name="input"):
        self.paths = paths
        self.tf = tf
        self.name = name
        self.i = 0

    def get_next(self):
        if self.i >= len(self.paths):
            return None
        x = load_array(self.paths[self.i], self.tf)[None]
        self.i += 1
        return {self.name: x}


def conv_ranges(onnx_path):
    m = onnx.load(str(onnx_path))
    inits = {i.name: numpy_helper.to_array(i) for i in m.graph.initializer}
    rows = []
    for node in m.graph.node:
        if node.op_type != "Conv":
            continue
        w = inits[node.input[1]]
        alpha = np.abs(w).reshape(w.shape[0], -1).max(axis=1)
        rows.append(
            {
                "node": node.name,
                "shape": list(w.shape),
                "alpha_max": float(alpha.max()),
                "alpha_median": float(np.median(alpha)),
                "alpha_min": float(alpha.min()),
                "r": float(alpha.max() / np.median(alpha)),
            }
        )
    return rows


def pct(a, q):
    return float(np.percentile(np.asarray(a), q))


def measure_latency(sessions, x):
    raw = {k: [] for k in sessions}
    feed = {"input": x}
    for _ in range(ROUNDS):
        for k, s in sessions.items():
            for _ in range(WARMUP):
                s.run(None, feed)
            t = []
            for _ in range(MEASURES):
                a = time.perf_counter()
                s.run(None, feed)
                b = time.perf_counter()
                t.append((b - a) * 1000.0)
            raw[k].append(t)
    res = {}
    for k, rounds in raw.items():
        allv = [v for r in rounds for v in r]
        res[k] = {
            "p50_ms": pct(allv, 50),
            "p95_ms": pct(allv, 95),
            "p50_by_round_ms": [pct(r, 50) for r in rounds],
            "raw_ms": rounds,
        }
    a = res["fp32"]["p50_by_round_ms"]
    b = res["int8"]["p50_by_round_ms"]
    res["rounds_do_not_overlap"] = bool(max(a) < min(b) or max(b) < min(a))
    res["speedup_p50"] = res["fp32"]["p50_ms"] / res["int8"]["p50_ms"]
    return res


def cpu_name():
    try:
        import winreg

        k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except Exception:
        pass
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except Exception:
        pass
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        return platform.processor()


def environment():
    return {
        "cpu": cpu_name(),
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": ort.__version__,
        "intra_op_num_threads": 1,
        "inter_op_num_threads": 1,
        "latency_batch_size": 1,
        "quality_batch_size": BATCH,
    }


def quantize(prep, out, paths, tf, per_channel):
    t = time.perf_counter()
    quantize_static(
        str(prep),
        str(out),
        Reader(paths, tf),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=per_channel,
        calibrate_method=CalibrationMethod.MinMax,
    )
    return time.perf_counter() - t


def fmt(v, d=4):
    return f"{v:.{d}f}"


def write_tables(R, path):
    L = []
    s = R["split_check"]
    L.append("Контроль поділу\n")
    L.append("| Частина | Кількість | Сума імен | Збіг з контролем |")
    L.append("|---|---|---|---|")
    for p in ("train", "test"):
        L.append(f"| {p} | {s[p]['n']} | {s[p]['sum']} | {'так' if s[p]['ok'] else 'ні'} |")
    c = R["calibration"]
    L.append(f"\nКалібрування: {c['n']} зображень, сума імен {c['sum']}, класи {c['classes']}, збіг: {'так' if c['ok'] else 'ні'}\n")
    e = R["export_check"]
    L.append("Експорт\n")
    L.append("| Показник | Значення |")
    L.append("|---|---|")
    L.append(f"| max abs різниця логітів | {e['max_abs_logit_diff']:.3e} |")
    L.append(f"| збіг класів | {fmt(e['class_agreement'])} |")
    L.append(f"| macro-F1 PyTorch | {fmt(e['macro_f1_torch'])} |")
    L.append(f"| macro-F1 ONNX FP32 | {fmt(e['macro_f1_onnx'])} |")
    L.append(f"| вузлів Conv | {e['conv_nodes']} |")
    L.append(f"| вузлів BatchNormalization | {e['bn_nodes']} |")
    L.append(f"\nЧас експорту: {fmt(R['time_s']['export'], 2)} с; quant_pre_process: {fmt(R['time_s']['pre_process'], 2)} с; quantize_static: {fmt(R['time_s']['quantize'], 2)} с\n")
    q = R["quality"]
    L.append("Якість (test, 1502)\n")
    L.append("| Варіант | macro-F1 | accuracy | Згода з FP32 | b | c | Δacc ± SE | перевірка |")
    L.append("|---|---|---|---|---|---|---|---|")
    L.append(f"| FP32 | {fmt(q['fp32']['macro_f1'])} | {fmt(q['fp32']['accuracy'])} | 1 | 0 | 0 | 0 | - |")
    for key, name in (("int8", "INT8 per-channel"), ("int8_per_tensor", "INT8 per-tensor")):
        v = q[key]
        p = v["paired"]
        rel = "≤" if p["abs_b_minus_c"] <= p["threshold_2sqrt_bc"] else ">"
        L.append(
            f"| {name} | {fmt(v['macro_f1'])} | {fmt(v['accuracy'])} | {fmt(v['agreement'])} | {p['b']} | {p['c']} | "
            f"{p['delta_acc']:+.4f} ± {p['se_paired']:.4f} | "
            f"abs(b−c) = {p['abs_b_minus_c']} {rel} 2√(b+c) = {p['threshold_2sqrt_bc']:.2f}: {p['verdict']} |"
        )
    ratio = q["se_single_fp32"] / q["int8"]["paired"]["se_paired"]
    L.append(
        f"\nSE однієї моделі (FP32): {fmt(q['se_single_fp32'])}; "
        f"парна SE (INT8 per-channel) менша в {fmt(ratio, 1)} раза\n"
    )
    L.append("Діапазони каналів\n")
    L.append("| Згортка | r |")
    L.append("|---|---|")
    for r in R["per_tensor_experiment"]["top3"]:
        L.append(f"| {r['node']} | {fmt(r['r'], 2)} |")
    L.append(
        f"\nМедіана r за {R['per_tensor_experiment']['n_convs']} згортками: {fmt(R['per_tensor_experiment']['median_r'], 2)}, "
        f"log2 r = {fmt(R['per_tensor_experiment']['median_log2_r'], 2)} біта\n"
    )
    t = R["latency"]
    sz = R["size_mb"]
    L.append("Затримка (B=1, 1 потік)\n")
    L.append("| Варіант | Файл, МБ | p50, мс | p95, мс | p50 за раундами, мс |")
    L.append("|---|---|---|---|---|")
    for k, name in (("fp32", "FP32"), ("int8", "INT8")):
        L.append(
            f"| {name} | {fmt(sz[k], 2)} | {fmt(t[k]['p50_ms'], 2)} | {fmt(t[k]['p95_ms'], 2)} | "
            f"{', '.join(fmt(v, 2) for v in t[k]['p50_by_round_ms'])} |"
        )
    L.append(
        f"\nПришвидшення p50: {fmt(t['speedup_p50'], 2)}; "
        f"зменшення розміру: {fmt(sz['fp32'] / sz['int8'], 2)}; "
        f"відношення p95: {fmt(t['fp32']['p95_ms'] / t['int8']['p95_ms'], 2)}; "
        f"відрізки p50 за раундами не перетинаються: {t['rounds_do_not_overlap']}\n"
    )
    env = R["environment"]
    L.append("Середовище\n")
    for k, v in env.items():
        L.append(f"- {k}: {v}")
    text = "\n".join(L) + "\n"
    Path(path).write_text(text, encoding="utf-8")
    return text


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=default_path("lab3_model.pt"))
    ap.add_argument("--split", default=default_path("split.csv"))
    ap.add_argument("--out", default=str(BASE / "lab4_results.json"))
    ap.add_argument("--work", default=str(BASE / "work"))
    a = ap.parse_args()

    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    fp32_path = work / "lab4_fp32.onnx"
    prep_path = work / "lab4_prep.onnx"
    int8_path = work / "lab4_int8.onnx"
    int8_pt_path = work / "lab4_int8_per_tensor.onnx"

    ckpt = torch.load(a.model, map_location="cpu", weights_only=True)
    if list(ckpt["classes"]) != CLASSES:
        raise SystemExit(f"Порядок класів не збігається: {ckpt['classes']}")
    size = int(ckpt["img_size"])
    model = torchvision.models.resnet18(weights=None)
    model.fc = torch.nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    tf = make_transform(size)

    rows = read_split(a.split)
    R = {}

    split_check = {}
    for part in ("train", "test"):
        names = [r["file"] for r in rows if r["part"] == part]
        s = sum(num_name(n) for n in names)
        n_exp, s_exp = EXPECTED_SPLIT[part]
        split_check[part] = {"n": len(names), "sum": s, "ok": len(names) == n_exp and s == s_exp}
    R["split_check"] = split_check
    if not all(v["ok"] for v in split_check.values()):
        print("УВАГА: поділ не збігається з контрольними числами", split_check)

    train_rows = sorted((r for r in rows if r["part"] == "train"), key=lambda r: r["file"])
    cidx = np.random.default_rng(0).permutation(1200)[:200]
    calib_rows = [train_rows[i] for i in cidx]
    calib_names = [r["file"] for r in calib_rows]
    calib_paths = [image_path(a.data, r) for r in calib_rows]
    cc = Counter(r["label"] for r in calib_rows)
    calib = {
        "n": len(calib_names),
        "sum": sum(num_name(n) for n in calib_names),
        "classes": {k: cc.get(k, 0) for k in CLASSES},
    }
    calib["ok"] = (
        calib["n"] == EXPECTED_CALIB["n"]
        and calib["sum"] == EXPECTED_CALIB["sum"]
        and calib["classes"] == EXPECTED_CALIB["classes"]
    )
    R["calibration"] = calib
    if not calib["ok"]:
        print("УВАГА: калібрувальна вибірка не збігається з контролем", calib)

    test_rows = [r for r in rows if r["part"] == "test"]
    test_paths = [image_path(a.data, r) for r in test_rows]
    y = np.array([CLASSES.index(r["label"]) for r in test_rows])
    x = np.stack([load_array(p, tf) for p in test_paths])

    t0 = time.perf_counter()
    torch.onnx.export(
        model,
        torch.zeros(1, 3, size, size),
        str(fp32_path),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )
    t_export = time.perf_counter() - t0

    z_torch = batched_logits_torch(model, x)
    s_fp32 = make_session(fp32_path)
    z_fp32 = batched_logits_ort(s_fp32, x)
    p_torch = z_torch.argmax(1)
    p_fp32 = z_fp32.argmax(1)
    ops = Counter(n.op_type for n in onnx.load(str(fp32_path)).graph.node)
    R["export_check"] = {
        "max_abs_logit_diff": float(np.abs(z_fp32 - z_torch).max()),
        "class_agreement": float((p_fp32 == p_torch).mean()),
        "macro_f1_torch": float(f1_score(y, p_torch, average="macro")),
        "macro_f1_onnx": float(f1_score(y, p_fp32, average="macro")),
        "conv_nodes": int(ops["Conv"]),
        "bn_nodes": int(ops["BatchNormalization"]),
    }

    t0 = time.perf_counter()
    quant_pre_process(str(fp32_path), str(prep_path), skip_symbolic_shape=True)
    t_pre = time.perf_counter() - t0
    t_q = quantize(prep_path, int8_path, calib_paths, tf, True)
    R["time_s"] = {"export": t_export, "pre_process": t_pre, "quantize": t_q}

    s_int8 = make_session(int8_path)
    p_int8 = batched_logits_ort(s_int8, x).argmax(1)

    ranges = conv_ranges(fp32_path)
    rs = np.array([r["r"] for r in ranges])
    top3 = sorted(ranges, key=lambda r: -r["r"])[:3]
    R["per_tensor_experiment"] = {
        "n_convs": len(ranges),
        "top3": top3,
        "median_r": float(np.median(rs)),
        "median_log2_r": float(np.log2(np.median(rs))),
        "all_convs": ranges,
    }
    t_qpt = quantize(prep_path, int8_pt_path, calib_paths, tf, False)
    R["time_s"]["quantize_per_tensor"] = t_qpt
    p_pt = batched_logits_ort(make_session(int8_pt_path), x).argmax(1)

    p_acc = float((p_fp32 == y).mean())
    R["quality"] = {
        "n": int(len(y)),
        "fp32": quality(p_fp32, y, p_fp32),
        "int8": {**quality(p_int8, y, p_fp32), "paired": paired(p_int8, p_fp32, y)},
        "int8_per_tensor": {**quality(p_pt, y, p_fp32), "paired": paired(p_pt, p_fp32, y)},
        "se_single_fp32": float(np.sqrt(p_acc * (1 - p_acc) / len(y))),
    }

    R["size_mb"] = {
        "fp32": fp32_path.stat().st_size / 1e6,
        "int8": int8_path.stat().st_size / 1e6,
        "int8_per_tensor": int8_pt_path.stat().st_size / 1e6,
    }

    x1 = np.ascontiguousarray(x[:1], dtype=np.float32)
    R["latency"] = measure_latency({"fp32": s_fp32, "int8": s_int8}, x1)
    R["environment"] = environment()

    Path(a.out).write_text(json.dumps(R, ensure_ascii=False, indent=2), encoding="utf-8")
    text = write_tables(R, Path(a.out).with_name("lab4_tables.md"))
    print(text)
    print("Готово:", a.out)


if __name__ == "__main__":
    main()