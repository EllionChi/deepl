import argparse
import math
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import confusion_matrix
from torchvision.models import resnet18

from common import (
    CLASSES,
    FIGURES_DIR,
    IMG_SIZE,
    MODEL_PATH,
    REGIME_ORDER,
    RESULTS_DIR,
    RUNS_DIR,
    SPLIT_PATH,
    ImageDataset,
    eval_transform,
    file_sha256,
    final_f1,
    image_path,
    labels_of,
    load_records,
    macro_f1,
    make_eval_loader,
    predict_logits,
    read_split,
    rows_for,
    run_name,
    select_run,
)

COLORS = {"scratch": "tab:red", "frozen": "tab:blue", "unfreeze": "tab:green"}
STYLES = {1: "-", 2: "--", 3: ":"}


def check_hashes(records):
    current = file_sha256(SPLIT_PATH)
    hashes = {r["split_sha256"] for r in records}
    if len(hashes) != 1 or current not in hashes:
        sys.exit("Хеш split.csv у журналах не збігається між запусками або з поточним split.csv")
    return current


def runs_table(records):
    lines = [
        "| # | Режим | Зерно | Втрата train, епоха 8 | macro-F1 validation, епоха 8 | Час навчання, с |",
        "|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(records, 1):
        last = r["epochs"][-1]
        lines.append(
            f"| {i} | {r['regime']} | {r['seed']} | {last['train_loss']:.4f} | {last['val_macro_f1']:.4f} | {r['train_time_s']:.1f} |"
        )
    return lines


def curves_figure(records, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharex=True)
    for r in records:
        epochs = [e["epoch"] for e in r["epochs"]]
        label = f"{r['regime']} seed {r['seed']}"
        kw = {"color": COLORS[r["regime"]], "linestyle": STYLES[r["seed"]], "label": label}
        axes[0].plot(epochs, [e["train_loss"] for e in r["epochs"]], **kw)
        axes[1].plot(epochs, [e["val_macro_f1"] for e in r["epochs"]], **kw)
    axes[0].set_title("Втрата на train")
    axes[1].set_title("macro-F1 на validation")
    for ax in axes:
        ax.set_xlabel("Епоха")
        ax.grid(alpha=0.3)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def effects(records):
    f = {g: [final_f1(r) for r in records if r["regime"] == g] for g in REGIME_ORDER}
    scratch = f["scratch"][0]
    mean_frozen = sum(f["frozen"]) / 3
    mean_unfreeze = sum(f["unfreeze"]) / 3
    r_frozen = max(f["frozen"]) - min(f["frozen"])
    r_unfreeze = max(f["unfreeze"]) - min(f["unfreeze"])
    r = max(r_frozen, r_unfreeze)
    d_pre = mean_frozen - scratch
    d_unf = mean_unfreeze - mean_frozen
    return {
        "scratch": scratch,
        "mean_frozen": mean_frozen,
        "mean_unfreeze": mean_unfreeze,
        "r_frozen": r_frozen,
        "r_unfreeze": r_unfreeze,
        "R": r,
        "d_pre": d_pre,
        "d_unf": d_unf,
        "total": d_pre + d_unf,
        "means": {"scratch": scratch, "frozen": mean_frozen, "unfreeze": mean_unfreeze},
    }


def verdict(delta, r):
    if abs(delta) <= r:
        return "|Δ| ≤ R: різниця не відрізняється від розкиду, результату немає"
    return "|Δ| > R: ефект вартий перевірки, але не доведений"


def effects_lines(e):
    return [
        "| Величина | Значення |",
        "|---|---|",
        f"| F_scratch,1 | {e['scratch']:.4f} |",
        f"| F̄_frozen | {e['mean_frozen']:.4f} |",
        f"| F̄_unfreeze | {e['mean_unfreeze']:.4f} |",
        f"| R_frozen | {e['r_frozen']:.4f} |",
        f"| R_unfreeze | {e['r_unfreeze']:.4f} |",
        f"| R | {e['R']:.4f} |",
        f"| Δ_pre | {e['d_pre']:+.4f} |",
        f"| Δ_unf | {e['d_unf']:+.4f} |",
        f"| Δ_pre + Δ_unf | {e['total']:+.4f} |",
        "",
        f"Δ_pre: {verdict(e['d_pre'], e['R'])}",
        f"Δ_unf: {verdict(e['d_unf'], e['R'])}",
    ]


def verify_selection(records, ckpt):
    chosen = select_run(records)
    if ckpt["regime"] != chosen["regime"] or ckpt["seed"] != chosen["seed"]:
        sys.exit(
            f"lab3_model.pt ({ckpt['regime']}, seed {ckpt['seed']}) не відповідає правилу вибору ({chosen['regime']}, seed {chosen['seed']})"
        )
    if list(ckpt["classes"]) != CLASSES or ckpt["img_size"] != IMG_SIZE:
        sys.exit("classes або img_size у lab3_model.pt не збігаються з очікуваними")
    weights = RUNS_DIR / run_name(chosen["regime"], chosen["seed"]) / "model.pt"
    weights_checked = False
    if weights.exists():
        saved = torch.load(weights, map_location="cpu", weights_only=True)
        same = saved.keys() == ckpt["state_dict"].keys() and all(
            torch.equal(saved[k], ckpt["state_dict"][k]) for k in saved
        )
        if not same:
            sys.exit("Ваги в lab3_model.pt відрізняються від ваг вибраного запуску")
        weights_checked = True
    return chosen, weights_checked


def softmax(logits):
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def confusion_lines(cm):
    lines = ["| істинний \\ передбачений | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * 6]
    for i, name in enumerate(CLASSES):
        lines.append(f"| {name} | " + " | ".join(str(int(v)) for v in cm[i]) + " |")
    return lines


def confusion_figure(cm, path):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(6))
    ax.set_yticks(range(6))
    ax.set_xticklabels(CLASSES, rotation=45, ha="right")
    ax.set_yticklabels(CLASSES)
    ax.set_xlabel("Передбачений клас")
    ax.set_ylabel("Справжній клас")
    for i in range(6):
        for j in range(6):
            ax.text(
                j,
                i,
                int(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def pick_errors(cm, test_rows, y_true, y_pred):
    pairs = [
        (i, j, int(cm[i, j]))
        for i in range(6)
        for j in range(6)
        if i != j and cm[i, j] > 0
    ]
    pairs.sort(key=lambda t: (-t[2], t[0], t[1]))
    files = {}
    for i, j, _ in pairs:
        idx = np.where((y_true == i) & (y_pred == j))[0]
        files[(i, j)] = sorted((test_rows[k]["file"], int(k)) for k in idx)
    entries = [(i, j, c, files[(i, j)][0]) for i, j, c in pairs[:5]]
    rank = 1
    longest = max((len(v) for v in files.values()), default=0)
    while len(entries) < 5 and rank < longest:
        for i, j, c in pairs:
            if len(entries) == 5:
                break
            if len(files[(i, j)]) > rank:
                entries.append((i, j, c, files[(i, j)][rank]))
        rank += 1
    return entries


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    records = load_records()
    split_hash = check_hashes(records)
    out = [f"split.csv sha256: {split_hash}", ""]

    out.append("## Сім запусків")
    out += runs_table(records)
    curves_figure(records, FIGURES_DIR / "curves.png")

    e = effects(records)
    out.append("")
    out.append("## Розклад ефектів")
    out += effects_lines(e)

    ckpt = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    chosen, weights_checked = verify_selection(records, ckpt)
    out.append("")
    out.append("## Вибір конфігурації")
    out.append(
        f"Середні F̄: " + ", ".join(f"{g} {v:.4f}" for g, v in e["means"].items())
    )
    out.append(
        f"Вибрано: {chosen['regime']}, seed {chosen['seed']}, macro-F1 validation {final_f1(chosen):.4f}"
    )
    out.append(
        "lab3_model.pt відповідає правилу вибору"
        + (", ваги збігаються з вагами запуску" if weights_checked else ", локальні ваги запуску відсутні, порівняння ваг пропущено")
    )
    if abs(e["d_unf"]) <= e["R"]:
        out.append("|Δ_unf| ≤ R: вибір між frozen і unfreeze визначив шум")

    rows = read_split()
    test_rows = rows_for(rows, "test")
    model = resnet18(weights=None)
    model.fc = nn.Linear(512, 6)
    model.load_state_dict(ckpt["state_dict"])
    model.to("cpu")
    loader = make_eval_loader(ImageDataset(test_rows, args.data, eval_transform()))
    logits = predict_logits(model, loader, torch.device("cpu"))
    y_true = labels_of(test_rows)
    y_pred = logits.argmax(axis=1)
    f1_test = macro_f1(y_true, logits)
    acc = float((y_pred == y_true).mean())
    n = len(y_true)
    se = math.sqrt(acc * (1 - acc) / n)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(6)))

    out.append("")
    out.append("## Тест")
    out.append(f"macro-F1 test: {f1_test:.4f}")
    out.append(f"macro-F1 validation вибраного запуску: {final_f1(chosen):.4f}")
    out.append(f"Різниця validation − test: {final_f1(chosen) - f1_test:+.4f}")
    out.append(f"accuracy test: {acc:.4f}, n = {n}, SE = sqrt(p(1-p)/n) = {se:.4f}")
    out.append("")
    out += confusion_lines(cm)
    confusion_figure(cm, FIGURES_DIR / "confusion.png")

    entries = pick_errors(cm, test_rows, y_true, y_pred)
    probs = softmax(logits)
    out.append("")
    out.append("## П'ять характерних помилок")
    out.append("| Файл | Справжній клас | Передбачений клас | Імовірність передбаченого класу | Кількість таких помилок у test |")
    out.append("|---|---|---|---|---|")
    fig, axes = plt.subplots(1, len(entries), figsize=(3.4 * len(entries), 4.2))
    axes = np.atleast_1d(axes)
    for ax, (i, j, c, (name, k)) in zip(axes, entries):
        p = float(probs[k, j])
        out.append(f"| {name} | {CLASSES[i]} | {CLASSES[j]} | {p:.4f} | {c} |")
        with Image.open(image_path(args.data, test_rows[k])) as im:
            ax.imshow(im.convert("RGB"))
        ax.set_title(f"{name}\n{CLASSES[i]} → {CLASSES[j]}\np = {p:.2f}", fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "errors.png", dpi=130)
    plt.close(fig)

    text = "\n".join(out)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "analysis.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
