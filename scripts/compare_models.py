# -*- coding: utf-8 -*-
"""
轻量模型对比实验：ResNet18 vs ResNet50
=======================================

目的
----
为课程设计补充"模型选择与对比"的实验依据（评分标准 30 分项的"多模型对比"）。

严格约束（代码层面强制）
------------------------
1. **只用正式 train 分区内部再划分**，正式 val / test **完全不参与**。
2. 输出目录必须是 artifacts/model_comparison/ 之下，且不得指向
   artifacts/full_training，启动前校验。
3. **不含任何测试集评估逻辑**（本脚本不加载 test 分区）。
4. 两模型共用同一实验划分、预处理、epoch、batch、种子。
5. 不修改正式训练脚本、模型代码、数据清单。

实验设计
--------
exp_train : 正式 train 内按类抽 120 张/类  (18×120 = 2160)
exp_val   : 正式 train 内按类抽 30 张/类   (18×30  = 540)
判定指标  : 仅在 exp_val 上计算 Acc / Macro F1

用法
----
    python scripts/compare_models.py --model resnet18
    python scripts/compare_models.py --model resnet50
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import time
import traceback

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

import src.core  # noqa: F401  规避原项目循环导入
from src.data.manifest_dataset import (
    ManifestImageDataset,
    build_train_transform,
    build_eval_transform,
)

MANIFEST = os.path.join(PROJECT_ROOT, "artifacts", "data_audit", "split_manifest.json")
MAPPING = os.path.join(PROJECT_ROOT, "artifacts", "full_training", "class_mapping.json")
COMPARE_ROOT = os.path.join(PROJECT_ROOT, "artifacts", "model_comparison")
FORBIDDEN = os.path.abspath(os.path.join(PROJECT_ROOT, "artifacts", "full_training"))

WEIGHT_URLS = {
    "resnet18": "https://download.pytorch.org/models/resnet18-f37072fd.pth",
    "resnet50": "https://download.pytorch.org/models/resnet50-0676ba61.pth",
}


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def sha256_of_str(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_exp_split(train_records, per_class_train=120, per_class_val=30, seed=42):
    """在正式 train 分区内部按类划分为实验训练/验证集。

    返回 (exp_train, exp_val, fingerprint)
    """
    groups = {}
    for r in train_records:
        groups.setdefault(r["class_name"], []).append(r)

    g = torch.Generator().manual_seed(seed)
    exp_train, exp_val = [], []
    for cls in sorted(groups):
        recs = sorted(groups[cls], key=lambda x: x["relative_path"])
        if len(recs) < per_class_train + per_class_val:
            raise RuntimeError(
                f"类别 {cls} 只有 {len(recs)} 张，不足 {per_class_train}+{per_class_val}"
            )
        perm = torch.randperm(len(recs), generator=g).tolist()
        shuffled = [recs[i] for i in perm]
        exp_train.extend(shuffled[:per_class_train])
        exp_val.extend(shuffled[per_class_train:per_class_train + per_class_val])

    # 指纹：只依赖路径与集合归属，确定性
    lines = [f"{r['relative_path']}|train" for r in sorted(exp_train, key=lambda x: x["relative_path"])]
    lines += [f"{r['relative_path']}|val" for r in sorted(exp_val, key=lambda x: x["relative_path"])]
    fp = sha256_of_str("\n".join(lines))
    return exp_train, exp_val, fp


def make_model(arch: str, num_classes: int, device):
    """构建模型并加载 ImageNet 预训练主干（fc 除外）。"""
    from torchvision import models as tvm

    if arch == "resnet18":
        net = tvm.resnet18(weights=None)
        feat = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(feat, 512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, num_classes),
        )
    elif arch == "resnet50":
        net = tvm.resnet50(weights=None)
        feat = net.fc.in_features
        net.fc = nn.Sequential(
            nn.Dropout(0.5), nn.Linear(feat, 512), nn.ReLU(),
            nn.Dropout(0.3), nn.Linear(512, num_classes),
        )
    else:
        raise ValueError(f"不支持的模型: {arch}")

    # 加载预训练主干（与正式训练一致的做法：剔除 fc.*）
    cache_dir = os.path.join(PROJECT_ROOT, "artifacts", "torch_cache", "hub", "checkpoints")
    os.makedirs(cache_dir, exist_ok=True)
    torch.hub.set_dir(os.path.join(PROJECT_ROOT, "artifacts", "torch_cache"))
    try:
        if arch == "resnet18":
            from torchvision.models import ResNet18_Weights
            pre = tvm.resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
        else:
            from torchvision.models import ResNet50_Weights
            pre = tvm.resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        pre_sd = pre.state_dict()
        backbone = {k: v for k, v in pre_sd.items() if not k.startswith("fc.")}
        res = net.load_state_dict(backbone, strict=False)
        miss = [k for k in res.missing_keys if not k.endswith("num_batches_tracked")]
        pretrained_ok = all(k.startswith("fc.") for k in miss) and not res.unexpected_keys
        pretrained_note = f"预训练加载成功，缺失仅分类头={all(k.startswith('fc.') for k in miss)}"
    except Exception as exc:
        pretrained_ok = False
        pretrained_note = f"预训练加载失败: {type(exc).__name__}: {exc}"

    # 冻结主干，仅训 fc（与正式阶段A同策略，但为了 3 epoch 对照更公平）
    for name, p in net.named_parameters():
        p.requires_grad = name.startswith("fc.")

    return net, pretrained_ok, pretrained_note


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds_all, labels_all = [], []
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            logits = model(x)
            loss = criterion(logits, y)
            total_loss += loss.item() * y.size(0)
            p = logits.argmax(1)
            correct += (p == y).sum().item()
            total += y.size(0)
            preds_all.extend(p.cpu().tolist())
            labels_all.extend(y.cpu().tolist())
    return total_loss / max(total, 1), 100.0 * correct / max(total, 1), preds_all, labels_all


def main(argv=None):
    ap = argparse.ArgumentParser(description="ResNet18 vs ResNet50 轻量对比实验")
    ap.add_argument("--model", required=True, choices=["resnet18", "resnet50"])
    ap.add_argument("--per-class-train", type=int, default=120)
    ap.add_argument("--per-class-val", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = os.path.join(COMPARE_ROOT, args.model)
    out_dir = os.path.abspath(out_dir)

    # ===== 安全校验 1：输出目录必须在 model_comparison 下，且不能是 full_training =====
    if not out_dir.startswith(os.path.abspath(COMPARE_ROOT) + os.sep):
        print(f"[FATAL] 输出目录越界: {out_dir}", file=sys.stderr)
        return 2
    if out_dir.startswith(FORBIDDEN):
        print(f"[FATAL] 输出目录指向正式训练产物目录，已中止: {out_dir}", file=sys.stderr)
        return 2
    os.makedirs(out_dir, exist_ok=True)

    log_lines = []

    def log(m=""):
        print(m, flush=True)
        log_lines.append(str(m))

    log("=" * 78)
    log(f"轻量模型对比实验 — {args.model}")
    log("=" * 78)
    log(f"Python : {sys.version.split()[0]}")
    log(f"torch  : {torch.__version__} | cuda={torch.cuda.is_available()}")
    log(f"设备   : {device}")
    if torch.cuda.is_available():
        log(f"GPU    : {torch.cuda.get_device_name(0)}")
    log(f"输出   : {out_dir}")
    log(f"种子   : {args.seed}")

    # ===== 读取 manifest =====
    man = json.load(open(MANIFEST, encoding="utf-8"))
    mapping = json.load(open(MAPPING, encoding="utf-8"))
    class_to_idx = mapping["class_to_idx"]
    idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}
    num_classes = mapping["num_classes"]

    train_records = [r for r in man["records"] if r["split"] == "train"]
    val_records = [r for r in man["records"] if r["split"] == "val"]
    test_records = [r for r in man["records"] if r["split"] == "test"]

    log(f"\n正式分区: train={len(train_records)} val={len(val_records)} test={len(test_records)}")
    log(f"manifest 指纹: {man['metadata']['split_fingerprint_sha256']}")

    # ===== 实验划分（只在 train 内部） =====
    exp_train, exp_val, fp = build_exp_split(
        train_records, args.per_class_train, args.per_class_val, args.seed)
    log(f"\n实验划分: exp_train={len(exp_train)} exp_val={len(exp_val)}")
    log(f"划分指纹: {fp}")

    # ===== 安全校验 2：与正式 val / test 路径交集必须为 0 =====
    exp_paths = {r["relative_path"] for r in exp_train} | {r["relative_path"] for r in exp_val}
    val_paths = {r["relative_path"] for r in val_records}
    test_paths = {r["relative_path"] for r in test_records}
    train_paths = {r["relative_path"] for r in train_records}

    inter_val = exp_paths & val_paths
    inter_test = exp_paths & test_paths
    outside_train = exp_paths - train_paths

    log(f"\n数据隔离校验:")
    log(f"  实验集 ∩ 正式 val  = {len(inter_val)}  {'OK' if not inter_val else 'FAIL'}")
    log(f"  实验集 ∩ 正式 test = {len(inter_test)} {'OK' if not inter_test else 'FAIL'}")
    log(f"  实验集未越出 train = {len(outside_train) == 0}  "
        f"(越界 {len(outside_train)} 条)")
    log(f"  实验集内部 train/val 交集 = {len({r['relative_path'] for r in exp_train} & {r['relative_path'] for r in exp_val})}")

    if inter_val or inter_test or outside_train:
        log("\n[FATAL] 数据隔离校验未通过，中止。")
        return 3

    # 落盘实验清单（两个模型共用同一份，文件内容一致可校验）
    split_dump = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_manifest": os.path.relpath(MANIFEST, PROJECT_ROOT).replace("\\", "/"),
        "source_manifest_fingerprint": man["metadata"]["split_fingerprint_sha256"],
        "rule": "仅从正式 train 分区内部按类分层抽取；正式 val / test 完全不参与",
        "per_class_train": args.per_class_train,
        "per_class_val": args.per_class_val,
        "seed": args.seed,
        "exp_train_count": len(exp_train),
        "exp_val_count": len(exp_val),
        "exp_split_fingerprint": fp,
        "isolation_check": {
            "exp_val_intersect_official_val": len(inter_val),
            "exp_intersect_official_test": len(inter_test),
            "outside_official_train": len(outside_train),
        },
        "exp_train": [r["relative_path"] for r in sorted(exp_train, key=lambda x: x["relative_path"])],
        "exp_val": [r["relative_path"] for r in sorted(exp_val, key=lambda x: x["relative_path"])],
    }
    split_path = os.path.join(COMPARE_ROOT, "exp_split_manifest.json")
    with open(split_path, "w", encoding="utf-8") as f:
        json.dump(split_dump, f, ensure_ascii=False, indent=2)
    log(f"\n实验清单已写入: {os.path.relpath(split_path, PROJECT_ROOT)}")

    # ===== 模型 =====
    log(f"\n构建 {args.model} …")
    net, pre_ok, pre_note = make_model(args.model, num_classes, device)
    net = net.to(device)
    log(f"  {pre_note}")
    if not pre_ok:
        log("[FATAL] 预训练权重未正确加载，中止（避免用随机权重重冒充满分实验）")
        return 4

    total_params = sum(p.numel() for p in net.parameters())
    trainable = sum(p.numel() for p in net.parameters() if p.requires_grad)
    log(f"  总参数量: {total_params:,}")
    log(f"  可训练参数: {trainable:,}（仅分类头）")

    # ===== 数据加载 =====
    train_ds = ManifestImageDataset(
        exp_train, class_to_idx, transform=build_train_transform(224, light=True),
        data_root=man["metadata"]["data_root"], split_name="exp_train",
        validate_on_init=True)
    val_ds = ManifestImageDataset(
        exp_val, class_to_idx, transform=build_eval_transform(224),
        data_root=man["metadata"]["data_root"], split_name="exp_val",
        validate_on_init=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers,
                              generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    # ===== 类别权重（与正式训练同公式） =====
    from collections import Counter
    cnt = Counter(r["class_name"] for r in exp_train)
    N = len(exp_train)
    K = num_classes
    weights = torch.tensor(
        [N / (K * cnt[idx_to_class[i]]) if cnt.get(idx_to_class[i]) else 1.0
         for i in range(K)], dtype=torch.float32).to(device)

    criterion_train = nn.CrossEntropyLoss(weight=weights)
    criterion_eval = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        [p for p in net.parameters() if p.requires_grad],
        lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ===== 训练 =====
    log(f"\n训练: epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
        f"train={len(exp_train)} val={len(exp_val)}")
    log(f"{'epoch':>6}{'train_loss':>13}{'train_acc':>12}{'val_loss':>12}{'val_acc':>11}{'lr':>12}{'秒':>9}")
    log("-" * 78)

    history = []
    best = {"val_acc": -1.0, "epoch": -1}
    best_path = os.path.join(out_dir, "best_model.pth")
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        net.train()
        run_loss, correct, total = 0.0, 0, 0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = net(x)
            loss = criterion_train(logits, y)
            loss.backward()
            optimizer.step()
            run_loss += loss.item() * y.size(0)
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)

        tr_loss = run_loss / max(total, 1)
        tr_acc = 100.0 * correct / max(total, 1)
        va_loss, va_acc, _, _ = evaluate(net, val_loader, device, criterion_eval)
        lr_now = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history.append({"epoch": ep, "train_loss": round(tr_loss, 6),
                        "train_acc": round(tr_acc, 4), "val_loss": round(va_loss, 6),
                        "val_acc": round(va_acc, 4), "lr": lr_now})
        log(f"{ep:>6}{tr_loss:>13.4f}{tr_acc:>11.2f}%{va_loss:>12.4f}{va_acc:>10.2f}%"
            f"{lr_now:>12.6f}{time.time()-t0:>9.1f}")

        if va_acc > best["val_acc"]:
            best = {"val_acc": va_acc, "epoch": ep}
            torch.save({"model_state_dict": net.state_dict(),
                        "arch": args.model,
                        "class_mapping": class_to_idx,
                        "epoch": ep, "val_acc": va_acc}, best_path)

    train_seconds = time.time() - t0
    gpu_peak = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else None

    # ===== 最终指标（仅 exp_val） =====
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    va_loss, va_acc, preds, labels = evaluate(net, val_loader, device, criterion_eval)
    acc = accuracy_score(labels, preds)
    macro_f1 = f1_score(labels, preds, average="macro", zero_division=0)
    macro_p = precision_score(labels, preds, average="macro", zero_division=0)
    macro_r = recall_score(labels, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(labels, preds, average="weighted", zero_division=0)

    log("\n" + "=" * 78)
    log(f"{args.model} 实验结果（仅实验验证集 {len(exp_val)} 张）")
    log("=" * 78)
    log(f"  Accuracy      : {acc*100:.2f}%")
    log(f"  Macro P       : {macro_p*100:.2f}%")
    log(f"  Macro R       : {macro_r*100:.2f}%")
    log(f"  Macro F1      : {macro_f1*100:.2f}%")
    log(f"  Weighted F1   : {weighted_f1*100:.2f}%")
    log(f"  最佳 val_acc  : {best['val_acc']:.2f}% (epoch {best['epoch']})")
    log(f"  训练耗时      : {train_seconds:.1f}s")
    log(f"  总参数量      : {total_params:,}")
    log(f"  可训练参数    : {trainable:,}")
    if gpu_peak:
        log(f"  显存峰值      : {gpu_peak:.0f} MB")

    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "model": args.model,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "config": {
            "epochs": args.epochs, "batch_size": args.batch_size,
            "lr": args.lr, "weight_decay": args.weight_decay, "seed": args.seed,
            "input_size": 224,
            "pretrained": "ImageNet IMAGENET1K_V1（仅加载主干，fc 不加载）",
            "frozen": "仅训练分类头（主干冻结）",
            "loss": "加权交叉熵 w=N/(K*n_c)",
        },
        "data": {
            "exp_train": len(exp_train), "exp_val": len(exp_val),
            "per_class_train": args.per_class_train,
            "per_class_val": args.per_class_val,
            "exp_split_fingerprint": fp,
            "isolation": split_dump["isolation_check"],
            "note": "实验集仅来自正式 train 分区内部；正式 val/test 未参与任何环节",
        },
        "params": {"total": total_params, "trainable": trainable},
        "history": history,
        "metrics_exp_val": {
            "accuracy": round(float(acc), 6),
            "macro_precision": round(float(macro_p), 6),
            "macro_recall": round(float(macro_r), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_f1": round(float(weighted_f1), 6),
            "samples": len(exp_val),
        },
        "best": best,
        "train_seconds": round(train_seconds, 2),
        "gpu_peak_mb": round(gpu_peak, 1) if gpu_peak else None,
        "pretrained_loaded": pre_ok,
    }

    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "train.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    # 曲线
    try:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        eps = [h["epoch"] for h in history]
        axes[0].plot(eps, [h["train_loss"] for h in history], "o-", label="训练")
        axes[0].plot(eps, [h["val_loss"] for h in history], "s-", label="实验验证")
        axes[0].set_title(f"{args.model} 损失"); axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=.3)
        axes[1].plot(eps, [h["train_acc"] for h in history], "o-", label="训练")
        axes[1].plot(eps, [h["val_acc"] for h in history], "s-", label="实验验证")
        axes[1].set_title(f"{args.model} 准确率"); axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)"); axes[1].legend(); axes[1].grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "curves.png"), dpi=130)
        plt.close()
    except Exception as exc:
        log(f"[警告] 绘图失败: {exc}")

    log(f"\n结果: {os.path.relpath(out_dir, PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
