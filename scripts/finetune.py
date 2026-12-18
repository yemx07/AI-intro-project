"""Optional domain adaptation: fine-tune the trained model on your own camera.

``scripts/collect_webcam_data.py`` produces ``data/webcam/<label>/*.png``.  This
script fine-tunes ``models/best_model.pt`` on a mix of those pictures and the
public training set (kept at 50 % so the model does not forget the original
domain), then writes ``models/best_model_adapted.pt``.

The appendix in the README reports the before/after numbers on the held-out
webcam pictures, which is exactly the "domain shift" discussion the report
needs.

Usage::

    python scripts/finetune.py --data data/webcam --epochs 8
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import (CLASSES, DEFAULT_CHECKPOINT, IMG_SIZE, MODEL_DIR,  # noqa: E402
                        RAW_DIR, RESULTS_DIR, ensure_dirs)
from rps.data import (ListImageDataset, build_transforms, load_split,  # noqa: E402
                      make_loader)
from rps.models import load_checkpoint, save_checkpoint  # noqa: E402
from rps.train import _run_epoch, collect_predictions, compute_metrics  # noqa: E402


def scan_webcam(data_dir: Path) -> list[tuple[str, str]]:
    items = []
    for label in CLASSES:
        folder = data_dir / label
        if not folder.exists():
            continue
        for path in sorted(folder.glob("*.png")) + sorted(folder.glob("*.jpg")):
            items.append((path.as_posix(), label))
    return items


def split_items(items: list[tuple[str, str]], val_frac: float = 0.2,
                seed: int = 0) -> tuple[list[dict], list[dict]]:
    rng = random.Random(seed)
    by_label: dict[str, list[str]] = {}
    for path, label in items:
        by_label.setdefault(label, []).append(path)
    train, val = [], []
    for label, paths in by_label.items():
        rng.shuffle(paths)
        cut = max(1, int(round(len(paths) * (1 - val_frac))))
        train += [{"path": p, "label": label} for p in paths[:cut]]
        val += [{"path": p, "label": label} for p in paths[cut:]] or \
               [{"path": p, "label": label} for p in paths[:1]]
    return train, val


def evaluate(model, loader, device) -> dict:
    targets, preds, _ = collect_predictions(model, loader, device)
    return compute_metrics(targets, preds)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default=str(RAW_DIR.parent / "webcam"))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--mix", type=float, default=0.5,
                        help="fraction of public training images mixed in")
    parser.add_argument("--out", default=str(MODEL_DIR / "best_model_adapted.pt"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    ensure_dirs()
    device = torch.device(args.device)
    webcam_dir = Path(args.data)
    if not webcam_dir.is_absolute():
        webcam_dir = (ROOT / webcam_dir).resolve()
    items = scan_webcam(webcam_dir)
    if len(items) < 12:
        print(f"样本太少（{len(items)} 张）。先用 scripts/collect_webcam_data.py 采集。")
        return 2

    train_items, val_items = split_items(items, seed=0)
    print(f"摄像头样本 {len(items)} 张 → 训练 {len(train_items)} / 验证 {len(val_items)}")

    train_tf, eval_tf = build_transforms(IMG_SIZE, augment=True, strong=True)
    webcam_train = ListImageDataset(webcam_dir, train_items, train_tf)
    webcam_val = ListImageDataset(webcam_dir, val_items, eval_tf)

    mixed = webcam_train
    if args.mix > 0 and (RAW_DIR / "train").exists():
        public = load_split()["samples"]["train"]
        random.Random(0).shuffle(public)
        public = public[:max(1, int(len(public) * args.mix))]
        mixed = ConcatDataset([webcam_train,
                               ListImageDataset(RAW_DIR, public, train_tf)])
        print(f"混入公开训练集 {len(public)} 张，总计 {len(mixed)} 张")

    train_loader = make_loader(mixed, args.batch_size, True, 0, 42)
    val_loader = make_loader(webcam_val, args.batch_size, False, 0, 42)

    model, meta = load_checkpoint(Path(args.checkpoint), device)
    before = evaluate(model, val_loader, device)
    print(f"微调前 摄像头验证集准确率 {before['accuracy']:.3f}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = {"acc": before["accuracy"], "state": None}

    for epoch in range(1, args.epochs + 1):
        loss, acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        current = evaluate(model, val_loader, device)
        print(f"  epoch {epoch}/{args.epochs}  loss={loss:.4f}  "
              f"train_acc={acc:.3f}  webcam_val_acc={current['accuracy']:.3f}")
        if current["accuracy"] >= best["acc"]:
            best = {"acc": current["accuracy"],
                    "state": {k: v.detach().clone() for k, v in
                              model.state_dict().items()}}

    if best["state"] is not None:
        model.load_state_dict(best["state"])
    after = evaluate(model, val_loader, device)
    print(f"微调后 摄像头验证集准确率 {after['accuracy']:.3f} "
          f"（提升 {after['accuracy'] - before['accuracy']:+.3f}）")

    out = Path(args.out)
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    save_checkpoint(out, model, arch=meta.get("arch", "smallcnn"),
                    classes=CLASSES, img_size=IMG_SIZE,
                    metrics={"webcam_val_accuracy": after["accuracy"],
                             "webcam_val_accuracy_before": before["accuracy"]},
                    extra={"finetuned_on": str(webcam_dir),
                           "n_webcam": len(items)})
    report = {"before": before, "after": after, "n_webcam": len(items),
              "epochs": args.epochs, "lr": args.lr}
    (RESULTS_DIR / "finetune_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存 {out}")
    print("在 UI 侧边栏把「权重文件」改成该路径即可使用。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())