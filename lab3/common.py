import csv
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision
from PIL import Image
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18

BASE = Path(__file__).resolve().parent
SPLIT_PATH = BASE / "split.csv"
RUNS_DIR = BASE / "runs"
MODEL_PATH = BASE / "lab3_model.pt"
FIGURES_DIR = BASE / "figures"
RESULTS_DIR = BASE / "results"
CHECKS_DIR = BASE / "checks"

CLASSES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
PARTS = ["train", "validation", "test"]
IMG_SIZE = 160
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
EPOCHS = 8
TRAIN_PER_CLASS = 200
TRAIN_BATCH = 32
EVAL_BATCH = 64
WEIGHT_DECAY = 1e-4

REGIME_ORDER = ["scratch", "frozen", "unfreeze"]
RUN_PLAN = [
    ("scratch", 1),
    ("frozen", 1),
    ("frozen", 2),
    ("frozen", 3),
    ("unfreeze", 1),
    ("unfreeze", 2),
    ("unfreeze", 3),
]
MODULES = ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4", "fc"]
EVAL_MODULES = {
    "scratch": [],
    "frozen": ["conv1", "bn1", "layer1", "layer2", "layer3", "layer4"],
    "unfreeze": ["conv1", "bn1", "layer1", "layer2", "layer3"],
}
GROUP_SPEC = {
    "scratch": [(None, 3e-3)],
    "frozen": [("fc", 3e-3)],
    "unfreeze": [("fc", 3e-3), ("layer4", 3e-4)],
}
TRAINABLE_MODULES = {
    "scratch": None,
    "frozen": {"fc"},
    "unfreeze": {"fc", "layer4"},
}

EXPECTED = {
    "buildings": {
        "train": (200, 1996761),
        "validation": (218, 4837323),
        "test": (219, 4837559),
    },
    "forest": {
        "train": (200, 2032625),
        "validation": (237, 5276962),
        "test": (237, 5291326),
    },
    "glacier": {
        "train": (200, 2183923),
        "validation": (276, 6135652),
        "test": (277, 6157250),
    },
    "mountain": {
        "train": (200, 1950345),
        "validation": (262, 5789535),
        "test": (263, 5849765),
    },
    "sea": {
        "train": (200, 1987613),
        "validation": (255, 5655068),
        "test": (255, 5668011),
    },
    "street": {
        "train": (200, 1841817),
        "validation": (250, 5541845),
        "test": (251, 5547533),
    },
    "Разом": {
        "train": (1200, 11993084),
        "validation": (1498, 33236385),
        "test": (1502, 33351444),
    },
}


def list_files(folder):
    return sorted(p.name for p in Path(folder).glob("*.jpg"))


def build_split(data_root):
    data_root = Path(data_root)
    train_rows = []
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = list_files(data_root / "seg_train" / "seg_train" / label)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        for i in idx[:TRAIN_PER_CLASS]:
            train_rows.append({"file": files[i], "label": label, "part": "train"})
    val_rows = []
    test_rows = []
    rng = np.random.default_rng(0)
    for label in CLASSES:
        files = list_files(data_root / "seg_test" / "seg_test" / label)
        idx = np.arange(len(files))
        rng.shuffle(idx)
        cut = len(files) // 2
        for i in idx[:cut]:
            val_rows.append({"file": files[i], "label": label, "part": "validation"})
        for i in idx[cut:]:
            test_rows.append({"file": files[i], "label": label, "part": "test"})
    return train_rows + val_rows + test_rows


def write_split(rows, path=SPLIT_PATH):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["file", "label", "part"], lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def read_split(path=SPLIT_PATH):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def rows_for(rows, part):
    return [r for r in rows if r["part"] == part]


def split_table(rows):
    table = {}
    for label in CLASSES:
        for part in PARTS:
            names = [r["file"] for r in rows if r["label"] == label and r["part"] == part]
            table[(label, part)] = (len(names), sum(int(Path(n).stem) for n in names))
    for part in PARTS:
        table[("Разом", part)] = (
            sum(table[(label, part)][0] for label in CLASSES),
            sum(table[(label, part)][1] for label in CLASSES),
        )
    return table


def image_path(data_root, row):
    folder = "seg_train" if row["part"] == "train" else "seg_test"
    return Path(data_root) / folder / folder / row["label"] / row["file"]


def train_transform():
    return transforms.Compose(
        [
            transforms.RandomResizedCrop(IMG_SIZE, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


def eval_transform():
    return transforms.Compose(
        [
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )


class ImageDataset(Dataset):
    def __init__(self, rows, data_root, transform):
        self.items = [
            (image_path(data_root, r), CLASSES.index(r["label"])) for r in rows
        ]
        self.transform = transform

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, label = self.items[i]
        with Image.open(path) as im:
            img = im.convert("RGB")
        return self.transform(img), label


def make_train_loader(dataset):
    return DataLoader(
        dataset,
        batch_size=TRAIN_BATCH,
        shuffle=True,
        drop_last=False,
        num_workers=0,
    )


def make_eval_loader(dataset):
    return DataLoader(dataset, batch_size=EVAL_BATCH, shuffle=False, num_workers=0)


def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(0)
    if device.type == "mps":
        return "Apple MPS"
    return platform.processor() or platform.machine()


def make_optimizer(model, regime):
    if regime == "scratch":
        groups = [{"params": list(model.parameters()), "lr": 3e-3}]
    else:
        groups = [
            {"params": list(getattr(model, name).parameters()), "lr": lr}
            for name, lr in GROUP_SPEC[regime]
        ]
    return torch.optim.AdamW(groups, weight_decay=WEIGHT_DECAY)


def build_model(regime, seed, device):
    torch.manual_seed(seed)
    np.random.seed(seed)
    weights = None if regime == "scratch" else ResNet18_Weights.IMAGENET1K_V1
    model = resnet18(weights=weights)
    model.fc = nn.Linear(512, 6)
    trainable = TRAINABLE_MODULES[regime]
    for name, p in model.named_parameters():
        p.requires_grad = trainable is None or name.split(".")[0] in trainable
    model.to(device)
    optimizer = make_optimizer(model, regime)
    return model, optimizer


def set_train_mode(model, regime):
    model.train()
    for name in EVAL_MODULES[regime]:
        getattr(model, name).eval()


def train_epoch(model, optimizer, loader, regime, device):
    set_train_mode(model, regime)
    criterion = nn.CrossEntropyLoss()
    total = 0.0
    count = 0
    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(y)
        count += len(y)
    return total / count


def predict_logits(model, loader, device):
    model.eval()
    out = []
    with torch.no_grad():
        for x, _ in loader:
            out.append(model(x.to(device)).float().cpu())
    return torch.cat(out).numpy()


def macro_f1(y_true, logits):
    return float(
        f1_score(y_true, logits.argmax(axis=1), average="macro", labels=list(range(6)))
    )


def labels_of(rows):
    return np.array([CLASSES.index(r["label"]) for r in rows])


def git_info():
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=BASE,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--", "*.py", "pyproject.toml"],
            cwd=BASE,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        return commit, bool(status)
    except Exception:
        return "unknown", None


def versions():
    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
    }


def run_name(regime, seed):
    return f"{regime}_seed{seed}"


def load_records():
    records = []
    for regime, seed in RUN_PLAN:
        path = RUNS_DIR / run_name(regime, seed) / "run.json"
        records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def final_f1(record):
    return record["epochs"][-1]["val_macro_f1"]


def select_run(records):
    means = {}
    for regime in REGIME_ORDER:
        values = [final_f1(r) for r in records if r["regime"] == regime]
        means[regime] = sum(values) / len(values)
    best = max(REGIME_ORDER, key=lambda g: means[g])
    candidates = [r for r in records if r["regime"] == best]
    return max(candidates, key=final_f1)
