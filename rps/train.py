"""Training loop, evaluation metrics and plots.

One *configuration* = one (architecture, augmentation, optimiser) triple.
``scripts/train_all.py`` runs several of them and concatenates the results
into ``results/comparison.md`` — that table is the core of the report's
"comparison experiment" section.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from .config import (CLASSES, FIG_DIR, IMG_SIZE, MODEL_DIR, RESULTS_DIR, SEED,
                     ensure_dirs)
from .data import (ListImageDataset, build_transforms, class_distribution,
                   load_split, make_loader)
from .models import build_model, count_parameters, save_checkpoint


@dataclass
class TrainConfig:
    """Everything that defines a reproducible experiment."""

    name: str
    arch: str = "smallcnn"
    epochs: int = 15
    lr: float = 1e-3
    batch_size: int = 64
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    augment: bool = False
    strong_aug: bool = False
    pretrained: bool = False
    dropout: float = 0.2
    patience: int = 5
    img_size: int = IMG_SIZE
    num_workers: int = 0
    seed: int = SEED
    note: str = ""
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------ utils ---
def set_seed(seed: int) -> None:
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    return (logits.argmax(1) == targets).float().mean().item()


def _run_epoch(model: nn.Module, loader: DataLoader, criterion, device,
               optimizer: Optional[torch.optim.Optimizer] = None
               ) -> tuple[float, float]:
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total = 0.0, 0, 0
    torch.set_grad_enabled(training)
    for images, targets in loader:
        images, targets = images.to(device), targets.to(device)
        logits = model(images)
        loss = criterion(logits, targets)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        total_loss += loss.item() * images.size(0)
        total_correct += (logits.argmax(1) == targets).sum().item()
        total += images.size(0)
    torch.set_grad_enabled(True)
    return total_loss / max(total, 1), total_correct / max(total, 1)


# ------------------------------------------------------------- evaluation ---
@torch.no_grad()
def collect_predictions(model: nn.Module, loader: DataLoader, device
                        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_logits, all_targets = [], []
    for images, targets in loader:
        logits = model(images.to(device))
        all_logits.append(logits.cpu())
        all_targets.append(targets)
    logits = torch.cat(all_logits)
    targets = torch.cat(all_targets).numpy()
    probs = torch.softmax(logits, dim=1).numpy()
    return targets, probs.argmax(1), probs


def compute_metrics(targets: np.ndarray, preds: np.ndarray,
                    classes: tuple[str, ...] = CLASSES) -> dict:
    """Accuracy, macro/weighted P-R-F1 and the confusion matrix."""
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)

    labels = list(range(len(classes)))
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, preds, labels=labels, average=None, zero_division=0)
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        targets, preds, labels=labels, average="macro", zero_division=0)
    weighted_f1 = precision_recall_fscore_support(
        targets, preds, labels=labels, average="weighted", zero_division=0)[2]
    cm = confusion_matrix(targets, preds, labels=labels)

    return {
        "accuracy": float(accuracy_score(targets, preds)),
        "macro_precision": float(macro_p),
        "macro_recall": float(macro_r),
        "macro_f1": float(macro_f1),
        "weighted_f1": float(weighted_f1),
        "per_class": {
            name: {
                "precision": float(precision[i]),
                "recall": float(recall[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            } for i, name in enumerate(classes)
        },
        "confusion_matrix": cm.tolist(),
        "classes": list(classes),
        "n_samples": int(len(targets)),
    }


@torch.no_grad()
def measure_latency(model: nn.Module, img_size: int, device,
                    runs: int = 60, warmup: int = 10) -> dict:
    """Single-image CPU latency, the number the realtime UI reports."""
    model.eval()
    x = torch.randn(1, 3, img_size, img_size, device=device)
    for _ in range(warmup):
        model(x)
    timings = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        timings.append((time.perf_counter() - start) * 1000)
    timings = np.asarray(timings)
    return {
        "mean_ms": float(timings.mean()),
        "p50_ms": float(np.percentile(timings, 50)),
        "p95_ms": float(np.percentile(timings, 95)),
        "fps": float(1000.0 / timings.mean()) if timings.mean() > 0 else 0.0,
        "runs": runs,
    }


# ------------------------------------------------------------------ plots ---
def plot_confusion(cm: list[list[int]], classes: tuple[str, ...], title: str,
                   path: Path) -> None:
    from .plotting import setup_matplotlib

    plt = setup_matplotlib()

    fig, ax = plt.subplots(figsize=(4.2, 3.6), dpi=150)
    data = np.asarray(cm)
    image = ax.imshow(data, cmap="Blues")
    ax.set_xticks(range(len(classes)), classes)
    ax.set_yticks(range(len(classes)), classes)
    ax.set_xlabel("预测标签")
    ax.set_ylabel("真实标签")
    ax.set_title(title)
    for i in range(data.shape[0]):
        for j in range(data.shape[1]):
            color = "white" if data[i, j] > data.max() * 0.6 else "black"
            ax.text(j, i, str(data[i, j]), ha="center", va="center",
                    color=color, fontsize=9)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def plot_curves(history: dict, title: str, path: Path) -> None:
    from .plotting import setup_matplotlib

    plt = setup_matplotlib()

    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(8.4, 3.2), dpi=150)
    axes[0].plot(epochs, history["train_loss"], label="train")
    axes[0].plot(epochs, history["val_loss"], label="val")
    axes[0].set_title("loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()
    axes[1].plot(epochs, history["train_acc"], label="train")
    axes[1].plot(epochs, history["val_acc"], label="val")
    axes[1].set_ylim(0, 1.02)
    axes[1].set_title("accuracy")
    axes[1].set_xlabel("epoch")
    axes[1].legend()
    fig.suptitle(title)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


# -------------------------------------------------------------------- run ---
def prepare_data(cfg: TrainConfig, split: Optional[dict] = None
                 ) -> tuple[DataLoader, DataLoader, DataLoader]:
    from .config import RAW_DIR

    split = split or load_split()
    train_tf, eval_tf = build_transforms(cfg.img_size, augment=cfg.augment,
                                         strong=cfg.strong_aug)
    train_ds = ListImageDataset(RAW_DIR, split["samples"]["train"], train_tf)
    val_ds = ListImageDataset(RAW_DIR, split["samples"]["val"], eval_tf)
    test_ds = ListImageDataset(RAW_DIR, split["samples"]["test"], eval_tf)
    return (
        make_loader(train_ds, cfg.batch_size, True, cfg.num_workers, cfg.seed),
        make_loader(val_ds, cfg.batch_size, False, cfg.num_workers, cfg.seed),
        make_loader(test_ds, cfg.batch_size, False, cfg.num_workers, cfg.seed),
    )


def train_config(cfg: TrainConfig, device: str | torch.device = "cpu",
                 split: Optional[dict] = None, verbose: bool = True,
                 save_best: bool = True) -> dict:
    """Train one configuration and return its full result record."""
    ensure_dirs()
    set_seed(cfg.seed)
    device = torch.device(device)
    split = split or load_split()

    t0 = time.perf_counter()
    train_loader, val_loader, test_loader = prepare_data(cfg, split)
    model = build_model(cfg.arch, num_classes=len(CLASSES),
                        pretrained=cfg.pretrained,
                        dropout=cfg.dropout).to(device)
    params = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.label_smoothing)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                                  weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, cfg.epochs))

    history = {"train_loss": [], "train_acc": [], "val_loss": [],
               "val_acc": [], "val_f1": [], "lr": []}
    best = {"val_f1": -1.0, "epoch": 0, "state": None}
    epochs_run = 0

    if verbose:
        print(f"\n=== {cfg.name} | arch={cfg.arch} params={params/1e6:.3f}M "
              f"augment={cfg.augment} lr={cfg.lr} epochs={cfg.epochs} ===")

    for epoch in range(1, cfg.epochs + 1):
        epoch_start = time.perf_counter()
        train_loss, train_acc = _run_epoch(model, train_loader, criterion,
                                           device, optimizer)
        val_loss, val_acc = _run_epoch(model, val_loader, criterion, device)
        val_targets, val_preds, _ = collect_predictions(model, val_loader, device)
        from sklearn.metrics import f1_score
        val_f1 = float(f1_score(val_targets, val_preds, average="macro"))
        scheduler.step()
        epochs_run = epoch

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)
        history["val_f1"].append(val_f1)
        history["lr"].append(float(optimizer.param_groups[0]["lr"]))

        if verbose:
            print(f"  epoch {epoch:2d}/{cfg.epochs}  train_loss={train_loss:.4f} "
                  f"train_acc={train_acc:.4f}  val_loss={val_loss:.4f} "
                  f"val_acc={val_acc:.4f} val_f1={val_f1:.4f}  "
                  f"({time.perf_counter() - epoch_start:.1f}s)")

        if val_f1 > best["val_f1"]:
            best = {"val_f1": val_f1, "epoch": epoch,
                    "state": {k: v.detach().cpu().clone()
                              for k, v in model.state_dict().items()},
                    "val_acc": val_acc}
        elif epoch - best["epoch"] >= cfg.patience:
            if verbose:
                print(f"  early stop at epoch {epoch} "
                      f"(no val_F1 improvement for {cfg.patience} epochs)")
            break

    train_seconds = time.perf_counter() - t0
    if best["state"] is not None:
        model.load_state_dict(best["state"])

    # ---- test evaluation -------------------------------------------------
    targets, preds, probs = collect_predictions(model, test_loader, device)
    metrics = compute_metrics(targets, preds)
    metrics["latency"] = measure_latency(model, cfg.img_size, device)
    metrics["params"] = params
    metrics["train_seconds"] = round(train_seconds, 1)
    metrics["epochs_run"] = epochs_run
    metrics["best_val_f1"] = best["val_f1"]
    metrics["best_epoch"] = best["epoch"]
    metrics["config"] = asdict(cfg)
    metrics["data"] = {
        "train": len(split["samples"]["train"]),
        "val": len(split["samples"]["val"]),
        "test": len(split["samples"]["test"]),
        "train_distribution": class_distribution(split["samples"]["train"]),
        "split_strategy": split.get("strategy"),
    }

    if verbose:
        print(f"  -> test acc={metrics['accuracy']:.4f} "
              f"macro_F1={metrics['macro_f1']:.4f} "
              f"latency={metrics['latency']['mean_ms']:.2f}ms "
              f"({metrics['latency']['fps']:.0f} FPS) in {train_seconds:.0f}s")

    # ---- artefacts -------------------------------------------------------
    metrics["history"] = history      # keep the curve data alongside the table
    results_path = RESULTS_DIR / f"metrics_{cfg.name}.json"
    results_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2),
                            encoding="utf-8")
    plot_confusion(metrics["confusion_matrix"], CLASSES,
                   f"{cfg.name} (test acc={metrics['accuracy']:.3f})",
                   FIG_DIR / f"confusion_{cfg.name}.png")
    plot_curves(history, cfg.name, FIG_DIR / f"curves_{cfg.name}.png")

    if save_best:
        save_checkpoint(MODEL_DIR / f"rps_{cfg.name}.pt", model, arch=cfg.arch,
                        classes=CLASSES, img_size=cfg.img_size,
                        metrics={k: metrics[k] for k in
                                 ("accuracy", "macro_f1", "latency", "params")},
                        extra={"config": asdict(cfg), "history": history})

    metrics["artifacts"] = {
        "metrics": str(results_path),
        "confusion": str(FIG_DIR / f"confusion_{cfg.name}.png"),
        "curves": str(FIG_DIR / f"curves_{cfg.name}.png"),
        "checkpoint": str(MODEL_DIR / f"rps_{cfg.name}.pt"),
    }
    return metrics


def copy_as_best(metrics: dict, source: Path, target: Path) -> None:
    """Promote one trained checkpoint to ``models/best_model.pt``."""
    import shutil

    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    sidecar = target.with_suffix(".json")
    sidecar.write_text(json.dumps(
        {k: v for k, v in metrics.items() if k != "history"},
        ensure_ascii=False, indent=2), encoding="utf-8")