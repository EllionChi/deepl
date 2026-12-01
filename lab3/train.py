import argparse
import json
import sys
import time

import numpy as np
import torch

from checks import run_checks
from common import (
    CLASSES,
    EPOCHS,
    EVAL_BATCH,
    EVAL_MODULES,
    GROUP_SPEC,
    IMG_SIZE,
    MEAN,
    MODEL_PATH,
    RUN_PLAN,
    RUNS_DIR,
    SPLIT_PATH,
    STD,
    TRAIN_BATCH,
    WEIGHT_DECAY,
    ImageDataset,
    build_model,
    build_split,
    device_name,
    eval_transform,
    file_sha256,
    git_info,
    labels_of,
    load_records,
    macro_f1,
    make_eval_loader,
    make_train_loader,
    pick_device,
    predict_logits,
    rows_for,
    run_name,
    select_run,
    train_epoch,
    train_transform,
    versions,
    write_split,
)


def settings(model, optimizer, regime, seed, train_size):
    steps = -(-train_size // TRAIN_BATCH)
    return {
        "seed": seed,
        "regime": regime,
        "classes": CLASSES,
        "img_size": IMG_SIZE,
        "mean": MEAN,
        "std": STD,
        "train_transform": [repr(t) for t in train_transform().transforms],
        "eval_transform": [repr(t) for t in eval_transform().transforms],
        "model": {
            "arch": "resnet18",
            "weights": "none" if regime == "scratch" else "IMAGENET1K_V1",
            "fc": "Linear(512, 6)",
            "bn_momentum": model.bn1.momentum,
            "bn_eps": model.bn1.eps,
            "trainable": "all" if regime == "scratch" else [g[0] for g in GROUP_SPEC[regime]],
            "eval_modules": EVAL_MODULES[regime],
            "dtype": "float32",
        },
        "optimizer": {
            "name": "AdamW",
            "weight_decay": WEIGHT_DECAY,
            "defaults": optimizer.defaults,
            "groups": [
                {
                    "n_params": sum(p.numel() for p in g["params"]),
                    "lr": g["lr"],
                    "weight_decay": g["weight_decay"],
                }
                for g in optimizer.param_groups
            ],
        },
        "loop": {
            "epochs": EPOCHS,
            "steps_per_epoch": steps,
            "total_steps": steps * EPOCHS,
            "train_batch_size": TRAIN_BATCH,
            "shuffle": True,
            "drop_last": False,
            "num_workers": 0,
            "eval_batch_size": EVAL_BATCH,
            "loss": "CrossEntropyLoss",
            "scheduler": None,
            "grad_clip": None,
            "mixed_precision": False,
        },
    }


def run_one(regime, seed, rows, data_root, device, split_hash):
    train_rows = rows_for(rows, "train")
    val_rows = rows_for(rows, "validation")
    model, optimizer = build_model(regime, seed, device)
    train_loader = make_train_loader(ImageDataset(train_rows, data_root, train_transform()))
    val_loader = make_eval_loader(ImageDataset(val_rows, data_root, eval_transform()))
    y_val = labels_of(val_rows)
    cfg = settings(model, optimizer, regime, seed, len(train_rows))
    history = []
    logits = None
    start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        loss = train_epoch(model, optimizer, train_loader, regime, device)
        logits = predict_logits(model, val_loader, device)
        f1 = macro_f1(y_val, logits)
        history.append({"epoch": epoch, "train_loss": loss, "val_macro_f1": f1})
        print(f"{regime} seed={seed} epoch={epoch} loss={loss:.4f} val_f1={f1:.4f}", flush=True)
    elapsed = time.perf_counter() - start
    commit, dirty = git_info()
    record = {
        "regime": regime,
        "seed": seed,
        "settings": cfg,
        "git_commit": commit,
        "git_dirty": dirty,
        "split_sha256": split_hash,
        "versions": versions(),
        "device": device_name(device),
        "epochs": history,
        "train_time_s": elapsed,
    }
    out_dir = RUNS_DIR / run_name(regime, seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "run.json").write_text(
        json.dumps(record, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    np.save(out_dir / "val_logits.npy", logits.astype(np.float32))
    torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, out_dir / "model.pt")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True)
    args = parser.parse_args()

    rows = build_split(args.data)
    write_split(rows)
    split_hash = file_sha256(SPLIT_PATH)
    device = pick_device()
    print(f"device: {device_name(device)}", flush=True)

    ok, report = run_checks(rows, args.data, device)
    print(report, flush=True)
    if not ok:
        sys.exit("Перевірки пунктів 1-2 не збіглися з очікуваним: основний експеримент не запущено")

    for regime, seed in RUN_PLAN:
        run_one(regime, seed, rows, args.data, device, split_hash)

    chosen = select_run(load_records())
    state = torch.load(
        RUNS_DIR / run_name(chosen["regime"], chosen["seed"]) / "model.pt",
        map_location="cpu",
        weights_only=True,
    )
    torch.save(
        {
            "state_dict": state,
            "regime": chosen["regime"],
            "seed": chosen["seed"],
            "classes": CLASSES,
            "img_size": IMG_SIZE,
        },
        MODEL_PATH,
    )
    print(f"selected: {chosen['regime']} seed={chosen['seed']}")


if __name__ == "__main__":
    main()
