"""Run the comparison experiments and build the result tables.

Four configurations isolate one factor at a time:

===========  =========================  ============  ===================
name         architecture               augmentation  what it measures
===========  =========================  ============  ===================
baseline     SmallCNN (5 conv)          no            lower bound
aug          SmallCNN (5 conv)          yes           value of augmentation
deep         DeepCNN (11 conv)          yes           value of depth
transfer     MobileNetV3-Small +        yes           value of ImageNet
             ImageNet weights                         pre-training
===========  =========================  ============  ===================

Every run uses the identical split (``data/splits/split_seed42.json``), the
same input resolution (96x96) and the same optimiser family (AdamW), so the
differences in the table are attributable to the factor being varied.

Usage::

    python scripts/train_all.py              # all four configs
    python scripts/train_all.py --only aug   # a single config
    python scripts/train_all.py --quick      # 3 epochs smoke test
    python scripts/train_all.py --final      # just refresh best_model.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import (CLASSES, FIG_DIR, MODEL_DIR, RESULTS_DIR,  # noqa: E402
                        RAW_DIR, ensure_dirs)
from rps.train import TrainConfig, copy_as_best, train_config  # noqa: E402

CONFIGS: list[TrainConfig] = [
    TrainConfig(
        name="baseline",
        arch="smallcnn",
        epochs=15,
        lr=1e-3,
        augment=False,
        note="SmallCNN, no augmentation — the lower bound",
    ),
    TrainConfig(
        name="aug",
        arch="smallcnn",
        epochs=20,
        lr=1e-3,
        augment=True,
        note="SmallCNN + geometric/colour augmentation",
    ),
    TrainConfig(
        name="deep",
        arch="deepcnn",
        epochs=20,
        lr=1e-3,
        augment=True,
        note="DeepCNN (11 conv) + augmentation — tests extra depth",
    ),
    TrainConfig(
        name="transfer",
        arch="mobilenet_v3_small",
        epochs=15,
        lr=3e-4,
        batch_size=32,
        augment=True,
        pretrained=True,
        note="MobileNetV3-Small fine-tuned from ImageNet weights",
    ),
]

TABLE_COLUMNS = [
    ("配置", lambda m: m["config"]["name"]),
    ("模型结构", lambda m: m["config"]["arch"]),
    ("数据增强", lambda m: "是" if m["config"]["augment"] else "否"),
    ("参数量(M)", lambda m: f"{m['params'] / 1e6:.2f}"),
    ("训练轮数", lambda m: f"{m['epochs_run']}"),
    ("训练耗时(s)", lambda m: f"{m['train_seconds']:.0f}"),
    ("验证集F1", lambda m: f"{m['best_val_f1']:.3f}"),
    ("测试准确率", lambda m: f"{m['accuracy']:.3f}"),
    ("宏精确率", lambda m: f"{m['macro_precision']:.3f}"),
    ("宏召回率", lambda m: f"{m['macro_recall']:.3f}"),
    ("宏F1", lambda m: f"{m['macro_f1']:.3f}"),
    ("单帧延迟(ms)", lambda m: f"{m['latency']['mean_ms']:.2f}"),
    ("帧率(FPS)", lambda m: f"{m['latency']['fps']:.0f}"),
]


def write_tables(metrics_list: list[dict]) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    header = "| " + " | ".join(name for name, _ in TABLE_COLUMNS) + " |"
    divider = "|" + "|".join([" --- "] * len(TABLE_COLUMNS)) + "|"
    rows = []
    for metrics in metrics_list:
        cells = [getter(metrics) for _, getter in TABLE_COLUMNS]
        rows.append("| " + " | ".join(cells) + " |")

    best = max(metrics_list, key=lambda m: m["macro_f1"])
    lines = [
        "# 对比实验结果",
        "",
        f"数据集：公开 RPS 数据集，测试集 {metrics_list[0]['data']['test']} 张"
        f"（{len(CLASSES)} 类，随机划分种子 42）。",
        "所有配置使用同一划分与同一输入尺寸 96×96；延迟为单张图片 CPU 推理的平均值。",
        "",
        header, divider, *rows,
        "",
        f"**最佳配置**：`{best['config']['name']}`，测试准确率 "
        f"{best['accuracy']:.3f}，宏 F1 {best['macro_f1']:.3f}。",
        "",
        "## 各配置说明",
        "",
    ]
    for metrics in metrics_list:
        lines.append(f"- `{metrics['config']['name']}`：{metrics['config']['note']}")
    lines += [
        "",
        "## 指标含义",
        "",
        "- **准确率**：预测正确样本占测试集比例；类别均衡时最直观。",
        "- **宏精确率/召回率/F1**：先按类别计算再取平均，任一类别的失败都不会被"
        "样本量掩盖。",
        "- **单帧延迟 / FPS**：单张 96×96 输入在 CPU 上的前向耗时，决定摄像头实时"
        "识别能否达到可用帧率（本项目界面目标 ≥ 10 FPS）。",
        "- **混淆矩阵**：见 `results/figures/confusion_*.png`，用于定位易混淆类别。",
        "",
    ]
    (RESULTS_DIR / "comparison.md").write_text("\n".join(lines), encoding="utf-8")

    import csv

    with open(RESULTS_DIR / "comparison.csv", "w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow([name for name, _ in TABLE_COLUMNS])
        for metrics in metrics_list:
            writer.writerow([getter(metrics) for _, getter in TABLE_COLUMNS])
    print(f"  wrote {RESULTS_DIR / 'comparison.md'} and comparison.csv")


def write_comparison_plot(metrics_list: list[dict]) -> None:
    import numpy as np

    from rps.plotting import setup_matplotlib

    plt = setup_matplotlib()

    names = [m["config"]["name"] for m in metrics_list]
    acc = [m["accuracy"] for m in metrics_list]
    f1 = [m["macro_f1"] for m in metrics_list]
    latency = [m["latency"]["mean_ms"] for m in metrics_list]

    x = np.arange(len(names))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.2), dpi=150)
    axes[0].bar(x - width / 2, acc, width, label="accuracy")
    axes[0].bar(x + width / 2, f1, width, label="macro F1")
    axes[0].set_xticks(x, names, rotation=15)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_title("test accuracy / macro F1")
    axes[0].legend()
    axes[1].bar(x, latency, 0.55, color="tab:orange")
    axes[1].set_xticks(x, names, rotation=15)
    axes[1].set_title("CPU latency per image (ms)")
    for i, value in enumerate(latency):
        axes[1].text(i, value, f"{value:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "comparison.png")
    plt.close(fig)


def load_existing() -> list[dict]:
    records = []
    for cfg in CONFIGS:
        path = RESULTS_DIR / f"metrics_{cfg.name}.json"
        if path.exists():
            records.append(json.loads(path.read_text(encoding="utf-8")))
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", action="append", default=None,
                        help="run only these config names (repeatable)")
    parser.add_argument("--quick", action="store_true",
                        help="3 epochs, for a fast end-to-end smoke test")
    parser.add_argument("--force", action="store_true",
                        help="re-train even if results/metrics_<name>.json exists")
    parser.add_argument("--final", action="store_true",
                        help="only rebuild models/best_model.pt from existing results")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ensure_dirs()
    if not (RAW_DIR / "train").exists():
        print("dataset missing: run `python scripts/download_data.py` first")
        return 2

    existing = load_existing()

    if args.final:
        if not existing:
            print("no metrics found; run the training first")
            return 2
        best = max(existing, key=lambda m: m["macro_f1"])
        copy_as_best(best, MODEL_DIR / f"rps_{best['config']['name']}.pt",
                     MODEL_DIR / "best_model.pt")
        print(f"promoted {best['config']['name']} -> models/best_model.pt")
        return 0

    selected = [c for c in CONFIGS if not args.only or c.name in args.only]
    if args.quick:
        for cfg in selected:
            cfg.epochs = 3
            cfg.patience = 3

    started = time.perf_counter()
    for cfg in selected:
        out = RESULTS_DIR / f"metrics_{cfg.name}.json"
        if out.exists() and not args.force:
            print(f"skip {cfg.name} (results exist; use --force to retrain)")
            continue
        metrics = train_config(cfg, device=args.device)
        existing = [m for m in existing if m["config"]["name"] != cfg.name]
        existing.append(metrics)

    if not existing:
        print("nothing trained")
        return 1

    existing.sort(key=lambda m: [c.name for c in CONFIGS].index(m["config"]["name"])
                  if m["config"]["name"] in [c.name for c in CONFIGS] else 99)
    write_tables(existing)
    write_comparison_plot(existing)

    best = max(existing, key=lambda m: m["macro_f1"])
    copy_as_best(best, MODEL_DIR / f"rps_{best['config']['name']}.pt",
                 MODEL_DIR / "best_model.pt")
    print(f"\nbest config: {best['config']['name']} "
          f"(acc={best['accuracy']:.3f}, macro F1={best['macro_f1']:.3f})")
    print(f"checkpoint : {MODEL_DIR / 'best_model.pt'}")
    print(f"total time : {time.perf_counter() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())