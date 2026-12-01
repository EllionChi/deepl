import json
import math
from itertools import islice

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn

from common import (
    CHECKS_DIR,
    CLASSES,
    EVAL_MODULES,
    EXPECTED,
    FIGURES_DIR,
    MEAN,
    MODULES,
    PARTS,
    STD,
    ImageDataset,
    build_model,
    make_train_loader,
    rows_for,
    set_train_mode,
    split_table,
    train_transform,
)

EXPECTED_PARAMS = {
    "scratch": (11179590, 11179590, [(11179590, 3e-3)]),
    "frozen": (11179590, 3078, [(3078, 3e-3)]),
    "unfreeze": (11179590, 8396806, [(3078, 3e-3), (8393728, 3e-4)]),
}


def fmt(n):
    return f"{n:,}".replace(",", " ")


def check_split(rows):
    table = split_table(rows)
    lines = ["| Клас | train | validation | test |", "|---|---|---|---|"]
    ok = True
    for label in CLASSES + ["Разом"]:
        cells = []
        for part in PARTS:
            got = table[(label, part)]
            exp = EXPECTED[label][part]
            match = got == exp
            ok = ok and match
            cell = f"{got[0]} / {fmt(got[1])}"
            cell += " ✓" if match else f" ✗ (очікувано {exp[0]} / {fmt(exp[1])})"
            cells.append(cell)
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    sets = {p: {r["file"] for r in rows_for(rows, p)} for p in PARTS}
    disjoint = (
        not (sets["train"] & sets["validation"])
        and not (sets["train"] & sets["test"])
        and not (sets["validation"] & sets["test"])
        and sum(len(s) for s in sets.values()) == len(rows)
    )
    ok = ok and disjoint
    lines.append("")
    lines.append(f"Усі клітинки збігаються: {'так' if all('✗' not in l for l in lines) else 'ні'}")
    lines.append(f"Жоден файл не входить у дві частини: {'так' if disjoint else 'ні'}")
    return ok, lines


def save_batch_figure(rows, data_root, path):
    dataset = ImageDataset(rows_for(rows, "train"), data_root, train_transform())
    torch.manual_seed(1)
    x, y = next(iter(make_train_loader(dataset)))
    mean = torch.tensor(MEAN).view(1, 3, 1, 1)
    std = torch.tensor(STD).view(1, 3, 1, 1)
    images = (x[:16] * std + mean).clamp(0, 1)
    fig, axes = plt.subplots(4, 4, figsize=(10, 11))
    for ax, img, label in zip(axes.ravel(), images, y[:16]):
        ax.imshow(img.permute(1, 2, 0).numpy())
        ax.set_title(CLASSES[int(label)])
        ax.axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def initial_loss(regime, rows, data_root, device):
    model, _ = build_model(regime, 1, device)
    dataset = ImageDataset(rows_for(rows, "train"), data_root, train_transform())
    x, y = next(iter(make_train_loader(dataset)))
    set_train_mode(model, regime)
    with torch.no_grad():
        loss = nn.CrossEntropyLoss()(model(x.to(device)), y.to(device))
    return float(loss.item())


def param_check(regime, device):
    model, optimizer = build_model(regime, 1, device)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    groups = [
        (sum(p.numel() for p in g["params"]), g["lr"]) for g in optimizer.param_groups
    ]
    in_optimizer = {id(p) for g in optimizer.param_groups for p in g["params"]}
    leaked = any(
        (not p.requires_grad) and id(p) in in_optimizer for p in model.parameters()
    )
    exp = EXPECTED_PARAMS[regime]
    match = (total, trainable, groups) == exp and not leaked
    return {
        "regime": regime,
        "total": total,
        "trainable": trainable,
        "groups": groups,
        "leaked": leaked,
        "match": match,
    }


def state_changes(regime, rows, data_root, device, plain_train=False):
    model, optimizer = build_model(regime, 1, device)
    dataset = ImageDataset(rows_for(rows, "train"), data_root, train_transform())
    loader = make_train_loader(dataset)
    before = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if plain_train:
        model.train()
    else:
        set_train_mode(model, regime)
    criterion = nn.CrossEntropyLoss()
    for x, y in islice(loader, 5):
        optimizer.zero_grad()
        loss = criterion(model(x.to(device)), y.to(device))
        loss.backward()
        optimizer.step()
    after = model.state_dict()
    param_names = {n for n, _ in model.named_parameters()}
    frozen = set(EVAL_MODULES[regime])
    result = []
    for module in MODULES:
        keys = [k for k in before if k.split(".")[0] == module]
        pkeys = [k for k in keys if k in param_names]
        bkeys = [k for k in keys if k not in param_names]
        p_changed = any(not torch.equal(before[k], after[k]) for k in pkeys)
        b_changed = (
            any(not torch.equal(before[k], after[k]) for k in bkeys) if bkeys else None
        )
        exp_p = module not in frozen
        exp_b = None if not bkeys else module not in frozen
        result.append(
            {
                "module": module,
                "params": p_changed,
                "stats": b_changed,
                "match": p_changed == exp_p and b_changed == exp_b,
            }
        )
    bn_key = "layer1.0.bn1."
    delta = {
        name: float(
            (after[bn_key + name].float() - before[bn_key + name].float()).abs().max()
        )
        for name in ("running_mean", "running_var")
    }
    return result, delta


def yn(v):
    if v is None:
        return "немає BN"
    return "так" if v else "ні"


def state_lines(regime, result):
    lines = [
        "| Режим | Модуль | Параметри змінилися | Ковзні статистики BN змінилися | Збігається з очікуваним |",
        "|---|---|---|---|---|",
    ]
    for r in result:
        lines.append(
            f"| {regime} | {r['module']} | {yn(r['params'])} | {yn(r['stats'])} | {'так' if r['match'] else 'ні'} |"
        )
    return lines


def run_checks(rows, data_root, device):
    CHECKS_DIR.mkdir(exist_ok=True)
    out = []
    ok = True

    out.append("## 1. Поділ")
    split_ok, split_lines = check_split(rows)
    ok = ok and split_ok
    out += split_lines

    save_batch_figure(rows, data_root, FIGURES_DIR / "batch.png")
    out.append("")
    out.append("## 1. Початкова втрата (ln 6 = %.4f)" % math.log(6))
    out.append("| Режим | L0 | L0 − ln 6 |")
    out.append("|---|---|---|")
    losses = {}
    for regime in ("scratch", "frozen"):
        value = initial_loss(regime, rows, data_root, device)
        losses[regime] = value
        out.append(f"| {regime} | {value:.4f} | {value - math.log(6):+.4f} |")

    out.append("")
    out.append("## 2. Параметри")
    out.append("| Режим | Усього | requires_grad=True | Групи (параметрів, lr) | У оптимізаторі немає замороженого | Збігається |")
    out.append("|---|---|---|---|---|---|")
    param_data = []
    for regime in ("scratch", "frozen", "unfreeze"):
        r = param_check(regime, device)
        param_data.append(r)
        ok = ok and r["match"]
        groups = "; ".join(f"{fmt(n)}, {lr:g}" for n, lr in r["groups"])
        out.append(
            f"| {regime} | {fmt(r['total'])} | {fmt(r['trainable'])} | {groups} | {'так' if not r['leaked'] else 'ні'} | {'так' if r['match'] else 'ні'} |"
        )

    out.append("")
    out.append("## 2. Що змінюється під час навчання (set_train_mode)")
    state_data = {}
    for regime in ("frozen", "unfreeze"):
        result, delta = state_changes(regime, rows, data_root, device)
        state_data[regime] = {"modules": result, "layer1.0.bn1": delta}
        ok = ok and all(r["match"] for r in result)
        out += state_lines(regime, result)
        out.append("")

    out.append("## 2. Дослід із навмисною помилкою (frozen, model.train())")
    result, delta = state_changes("frozen", rows, data_root, device, plain_train=True)
    state_data["frozen_plain_train"] = {"modules": result, "layer1.0.bn1": delta}
    out += state_lines("frozen + model.train()", result)
    out.append("")
    out.append(
        f"Максимальна абсолютна зміна в layer1.0.bn1 після 5 кроків: running_mean {delta['running_mean']:.6f}, running_var {delta['running_var']:.6f}"
    )
    correct_delta = state_data["frozen"]["layer1.0.bn1"]
    out.append(
        f"Для порівняння, з set_train_mode: running_mean {correct_delta['running_mean']:.6f}, running_var {correct_delta['running_var']:.6f}"
    )
    out.append("")
    out.append(f"Усі обов'язкові перевірки збіглися: {'так' if ok else 'ні'}")

    text = "\n".join(out)
    (CHECKS_DIR / "checks.md").write_text(text, encoding="utf-8")
    (CHECKS_DIR / "checks.json").write_text(
        json.dumps(
            {"initial_loss": losses, "params": param_data, "state": state_data},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return ok, text
