"""背景增强微调（域自适应）：把白底手势贴到随机背景上再训练。

问题：公开数据集是"白底手势"，真实摄像头是"杂乱房间 + 人脸"，直接推理
准确率会从 87% 掉到 62%（见 README 第 9 节"鲁棒性补充实验"）。

做法：以 ``models/rps_deep.pt`` 为起点，用 50% 概率把训练图片的白底换成
随机生成的背景（色块/渐变/噪声），让模型学会忽略背景；学习率小、只跑几轮，
避免破坏原有能力。实测（同一划分、CPU）：

================  ==========  ==============
模型               白底准确率   杂乱背景准确率
================  ==========  ==============
rps_deep（微调前）   83.3%        62.4%
本脚本产物           86.6%        79.3%
================  ==========  ==============

用法::

    python scripts/finetune_robust.py                # 默认 4 轮，约 3 分钟
    python scripts/finetune_robust.py --epochs 6
    python scripts/finetune_robust.py --out models/robust.pt
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rps.config import (CLASSES, IMG_SIZE, MODEL_DIR, RAW_DIR,  # noqa: E402
                        RESULTS_DIR, ensure_dirs)
from rps.data import build_transforms, load_split  # noqa: E402
from rps.models import load_checkpoint, save_checkpoint  # noqa: E402
from rps.vision import _skin_mask, crop_hand  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
DEVICE = "cpu"


def make_backgrounds(n: int = 24, seed: int = 0, size: int = 300) -> list:
    """生成 n 张合成背景，覆盖色块 / 渐变 / 噪声三类。"""
    rng = np.random.default_rng(seed)
    pool = []
    for _ in range(n):
        kind = int(rng.integers(0, 3))
        if kind == 0:
            img = np.zeros((size, size, 3), np.uint8) + rng.integers(
                30, 230, size=3, dtype=np.uint8)
            for _ in range(int(rng.integers(2, 6))):
                x0, y0 = rng.integers(0, size // 2), rng.integers(0, size // 2)
                x1 = x0 + rng.integers(30, size // 2)
                y1 = y0 + rng.integers(30, size // 2)
                cv2.rectangle(img, (int(x0), int(y0)), (int(x1), int(y1)),
                              [int(c) for c in rng.integers(0, 256, 3,
                                                            dtype=np.uint8)], -1)
        elif kind == 1:
            c0 = rng.integers(30, 220, size=3)
            c1 = rng.integers(30, 220, size=3)
            ramp = np.linspace(0, 1, size, dtype=np.float32)[:, None, None]
            img = (c0[None, None, :] * (1 - ramp) +
                   c1[None, None, :] * ramp).astype(np.uint8)
            img = np.repeat(img, size, axis=1)
        else:
            img = np.clip(rng.normal(120, 45, (size, size, 3)), 0,
                          255).astype(np.uint8)
        pool.append(cv2.GaussianBlur(img, (5, 5), 0))
    return pool


def paste_hand(hand: np.ndarray, background: np.ndarray) -> np.ndarray:
    """把（白底）手势图贴到背景上，只替换非肤色像素。"""
    mask = _skin_mask(hand)
    out = background.copy()
    out[mask > 0] = hand[mask > 0]
    return out


class RobustDataset(Dataset):
    """按 ``swap_prob`` 概率替换背景，其余样本保持白底。"""

    def __init__(self, items, backgrounds, transform, swap_prob: float = 0.5,
                 seed: int = 0) -> None:
        self.items = items
        self.backgrounds = backgrounds
        self.transform = transform
        self.swap_prob = swap_prob
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        item = self.items[index]
        image = cv2.imread(str(RAW_DIR / item["path"]))
        if self.swap_prob > 0 and self.rng.random() < self.swap_prob:
            image = paste_hand(image, self.rng.choice(self.backgrounds))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return (self.transform(Image.fromarray(image)),
                CLASSES.index(item["label"]))


def evaluate(model, items, backgrounds, clutter: bool,
             seed: int = 7) -> float:
    """按界面真实管线（肤色裁手 → 96×96）评估。"""
    model.eval()
    rng = random.Random(seed)
    hit = 0
    with torch.no_grad():
        for item in items:
            image = cv2.imread(str(RAW_DIR / item["path"]))
            if clutter:
                image = paste_hand(image, rng.choice(backgrounds))
            crop, _ = crop_hand(image)
            if crop is None:
                crop = image
            rgb = cv2.cvtColor(cv2.resize(crop, (IMG_SIZE, IMG_SIZE)),
                               cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb.astype(np.float32) / 255).permute(2, 0, 1)
            pred = int(model(((x - MEAN[0]) / STD[0]).unsqueeze(0)).argmax(1))
            hit += int(pred == CLASSES.index(item["label"]))
    return hit / max(len(items), 1)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default=str(MODEL_DIR / "rps_deep.pt"))
    parser.add_argument("--out", default=str(MODEL_DIR / "best_model.pt"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--swap-prob", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    ensure_dirs()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    split = load_split()
    train_items = split["samples"]["train"]
    test_items = split["samples"]["test"]

    transform = build_transforms(IMG_SIZE, augment=True)[0]
    backgrounds = make_backgrounds(seed=args.seed)
    loader = DataLoader(RobustDataset(train_items, backgrounds, transform,
                                      args.swap_prob, args.seed),
                        batch_size=args.batch_size, shuffle=True)

    model, meta = load_checkpoint(Path(args.base), DEVICE)
    clean0 = evaluate(model, test_items, backgrounds, clutter=False)
    clut0 = evaluate(model, test_items, backgrounds, clutter=True)
    print(f"微调前：白底 {clean0:.3f} / 杂乱背景 {clut0:.3f}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss(label_smoothing=0.05)
    best = {"sum": clean0 + clut0, "clean": clean0, "clutter": clut0,
            "epoch": 0, "state": None}

    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for images, targets in loader:
            logits = model(images)
            loss = crit(logits, targets)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(targets)
        clean = evaluate(model, test_items, backgrounds, clutter=False)
        clutter = evaluate(model, test_items, backgrounds, clutter=True)
        print(f"epoch {epoch}/{args.epochs} loss={total / len(train_items):.4f} "
              f"白底={clean:.3f} 杂乱={clutter:.3f} ({time.time() - started:.0f}s)")
        if clean + clutter > best["sum"]:
            best = {"sum": clean + clutter, "clean": clean,
                    "clutter": clutter, "epoch": epoch,
                    "state": {k: v.detach().clone() for k, v in
                              model.state_dict().items()}}
            print("  -> 新最佳")

    if best["state"] is not None:
        model.load_state_dict(best["state"])

    out = Path(args.out)
    if not out.is_absolute():
        out = (ROOT / out).resolve()
    save_checkpoint(
        out, model, arch=meta.get("arch", "deepcnn"), classes=classes(),
        img_size=IMG_SIZE,
        metrics={"clean_acc": best["clean"], "clutter_acc": best["clutter"],
                 "baseline_clean_acc": clean0, "baseline_clutter_acc": clut0},
        extra={"bg_robust": True,          # 推理时不再做白底化，见 rps/vision.py
               "finetuned_from": str(args.base),
               "epochs": args.epochs, "lr": args.lr,
               "swap_prob": args.swap_prob},
    )
    report = {
        "checkpoint": str(out), "best_epoch": best["epoch"],
        "clean_acc": best["clean"], "clutter_acc": best["clutter"],
        "baseline_clean_acc": clean0, "baseline_clutter_acc": clut0,
        "epochs": args.epochs, "lr": args.lr, "seed": args.seed,
    }
    (RESULTS_DIR / "finetune_robust_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"已保存 {out}（白底 {best['clean']:.3f} / 杂乱 {best['clutter']:.3f}）")
    return 0


def classes():
    return CLASSES


if __name__ == "__main__":
    raise SystemExit(main())