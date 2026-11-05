# -*- coding: utf-8 -*-
"""第四阶段：预训练 ResNet50 小规模微调验证。

目的：验证 ImageNet 预训练权重能正常加载、分类头适配正确、
      微调流程有效（loss 明显下降）。**不是正式训练**。

约束：
- 数据完全来自 split_manifest.json，不重新划分；
- 每类 20 张训练、5 张验证（集合内部抽样）；
- 测试集不参与训练、模型选择或超参调整；
- 权重存到独立目录，不覆盖正式模型或阶段三冒烟权重。
"""

from __future__ import annotations

import argparse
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

import src.core  # noqa: F401  规避项目原有循环导入
from src.data.manifest_dataset import (
    ManifestDataModule,
    ManifestImageDataset,
    build_train_transform,
    build_eval_transform,
)
from src.models.resnet50.model import ResNet50Model

WEIGHT_FILE = os.path.join(PROJECT_ROOT, "artifacts", "torch_cache", "hub", "checkpoints",
                           "resnet50-0676ba61.pth")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def stratified_sample(records, per_class, seed, tag):
    """在给定记录集合内部按类别抽样，绝不跨集合。"""
    groups = {}
    for r in records:
        groups.setdefault(r["class_name"], []).append(r)
    g = torch.Generator().manual_seed(seed)
    picked = []
    for cls in sorted(groups):
        rs = sorted(groups[cls], key=lambda x: x["relative_path"])
        if len(rs) <= per_class:
            picked.extend(rs)
        else:
            perm = torch.randperm(len(rs), generator=g).tolist()
            picked.extend(rs[i] for i in perm[:per_class])
    print(f"  [{tag}] 从 {len(records)} 条中抽取 {len(picked)} 条，"
          f"覆盖 {len(set(r['class_name'] for r in picked))} 类")
    return picked


def evaluate(model, loader, device, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            preds = logits.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            all_preds.extend(preds.cpu().tolist())
            all_labels.extend(labels.cpu().tolist())
    return (total_loss / max(total, 1), 100.0 * correct / max(total, 1),
            all_preds, all_labels)


def main(argv=None):
    ap = argparse.ArgumentParser(description="预训练 ResNet50 微调验证")
    ap.add_argument("--manifest", default="artifacts/data_audit/split_manifest.json")
    ap.add_argument("--mapping", default="artifacts/smoke_test_gpu/class_mapping.json")
    ap.add_argument("--output-dir", default="artifacts/pretrained_validation")
    ap.add_argument("--train-per-class", type=int, default=20)
    ap.add_argument("--val-per-class", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args(argv)

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)
    log_lines = []

    def log(m=""):
        print(m, flush=True)
        log_lines.append(m)

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 74)
    log("预训练 ResNet50 小规模微调验证")
    log("=" * 74)
    log(f"Python  : {sys.version.split()[0]}")
    log(f"torch   : {torch.__version__} | cuda: {torch.version.cuda} | 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU     : {torch.cuda.get_device_name(0)}")
    log(f"设备    : {device}")
    log(f"权重    : {WEIGHT_FILE}")
    log(f"权重存在: {os.path.isfile(WEIGHT_FILE)}")

    if not os.path.isfile(WEIGHT_FILE):
        log("[FATAL] 权重文件不存在，终止")
        return 2

    # ---- 1. 数据 ----
    log("\n[1] 加载 manifest 并抽样")
    manifest_path = os.path.join(PROJECT_ROOT, args.manifest)
    mapping_path = os.path.join(PROJECT_ROOT, args.mapping)

    dm = ManifestDataModule(manifest_path, batch_size=args.batch_size,
                            num_workers=args.num_workers, input_size=224,
                            mapping_path=mapping_path, validate_on_init=False)
    integrity = dm.verify_integrity()
    log(f"    manifest 计数: {integrity['manifest_total']}")
    log(f"    加载计数    : {integrity['loaded_total']}")
    log(f"    计数一致    : {integrity['counts_match_manifest']}")
    log(f"    跨集合泄漏  : {integrity['cross_split_leaks']}")
    log(f"    类别数      : {len(dm.class_to_idx)}")

    split = dm._by_split
    train_recs = stratified_sample(split["train"], args.train_per_class, args.seed, "train")
    val_recs = stratified_sample(split["val"], args.val_per_class, args.seed, "val")

    # 确认抽样严格来自各自集合
    train_set = {r["relative_path"] for r in split["train"]}
    val_set = {r["relative_path"] for r in split["val"]}
    assert all(r["relative_path"] in train_set for r in train_recs), "训练抽样越界"
    assert all(r["relative_path"] in val_set for r in val_recs), "验证抽样越界"
    overlap = ({r["relative_path"] for r in train_recs} &
               {r["relative_path"] for r in val_recs})
    log(f"    抽样 train={len(train_recs)} val={len(val_recs)}，两者交集={len(overlap)}")

    train_tf = build_train_transform(224, light=True)
    eval_tf = build_eval_transform(224)

    train_ds = ManifestImageDataset(train_recs, dm.class_to_idx, transform=train_tf,
                                    data_root=dm.data_root, split_name="train(sample)",
                                    validate_on_init=True)
    val_ds = ManifestImageDataset(val_recs, dm.class_to_idx, transform=eval_tf,
                                  data_root=dm.data_root, split_name="val(sample)",
                                  validate_on_init=True)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)

    log(f"    train batches={len(train_loader)} val batches={len(val_loader)}")

    # ---- 2. 模型 + 预训练权重 ----
    log("\n[2] 构建 18 类模型并加载预训练权重")
    classes = [dm.idx_to_class[i] for i in range(len(dm.class_to_idx))]
    cfg = {"name": "ResNet50", "model_file": "",
           "input_size": [224, 224], "classes": classes, "classes_zh": classes}
    net = ResNet50Model(cfg)
    net._create_model_for_training(num_classes=18, pretrained=False, freeze_backbone=True)
    net.model = net.model.to(device)

    official_sd = torch.load(WEIGHT_FILE, map_location="cpu", weights_only=True)
    if isinstance(official_sd, dict) and "state_dict" in official_sd:
        official_sd = official_sd["state_dict"]
    backbone_sd = {k: v for k, v in official_sd.items() if not k.startswith("fc.")}
    load_res = net.model.load_state_dict(backbone_sd, strict=False)

    missing = list(load_res.missing_keys)
    unexpected = list(load_res.unexpected_keys)
    missing_non_buffer = [k for k in missing if not k.endswith("num_batches_tracked")]
    log(f"    官方权重张量数: {len(official_sd)}")
    log(f"    主干加载缺失(非 buffer): {missing_non_buffer}")
    log(f"    全部分类头缺失项: {missing}")
    log(f"    意外键: {unexpected}")
    log(f"    缺失项是否仅为分类头: {all(k.startswith('fc.') for k in missing_non_buffer)}")

    # 验证主干确实是预训练值
    conv1_ok = torch.equal(official_sd["conv1.weight"].cpu(),
                           net.model.conv1.weight.detach().cpu())
    log(f"    conv1.weight 与官方权重逐元素相同: {conv1_ok}")

    n_total = sum(p.numel() for p in net.model.parameters())
    n_trainable = sum(p.numel() for p in net.model.parameters() if p.requires_grad)
    log(f"    总参数 {n_total:,}，可训练 {n_trainable:,}")

    # ---- 3. 训练 ----
    log("\n[3] 微调")
    log(f"    epochs={args.epochs} batch={args.batch_size} lr={args.lr} "
        f"seed={args.seed} 设备={device}")

    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in net.model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    history = []
    best_val = -1.0
    run_dir = os.path.join(args.output_dir, "run")
    os.makedirs(run_dir, exist_ok=True)
    best_path = os.path.join(run_dir, "pretrained_finetune_best.pth")

    log("")
    log(f"{'epoch':>5} {'train_loss':>11} {'train_acc':>10} "
        f"{'val_loss':>10} {'val_acc':>9} {'lr':>9} {'用时(s)':>9}")
    log("-" * 74)

    for epoch in range(1, args.epochs + 1):
        ep_start = time.time()
        net.model.train()
        run_loss, correct, total = 0.0, 0, 0

        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = net.model(images)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            run_loss += loss.item() * labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()
            total += labels.size(0)

        tr_loss = run_loss / max(total, 1)
        tr_acc = 100.0 * correct / max(total, 1)
        va_loss, va_acc, _, _ = evaluate(net.model, val_loader, device, criterion)
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step()
        ep_time = time.time() - ep_start

        log(f"{epoch:>5} {tr_loss:>11.4f} {tr_acc:>9.2f}% "
            f"{va_loss:>10.4f} {va_acc:>8.2f}% {cur_lr:>9.6f} {ep_time:>9.1f}")

        history.append({
            "epoch": epoch, "train_loss": round(tr_loss, 6),
            "train_acc": round(tr_acc, 4), "val_loss": round(va_loss, 6),
            "val_acc": round(va_acc, 4), "lr": cur_lr,
            "seconds": round(ep_time, 2),
        })

        if va_acc > best_val:
            best_val = va_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": net.model.state_dict(),
                "class_mapping": dict(dm.class_to_idx),
                "val_acc": va_acc,
                "train_acc": tr_acc,
                "config": {"model_name": "resnet50", "num_classes": 18,
                           "input_size": [224, 224], "pretrained_weight":
                           "resnet50-0676ba61.pth (ImageNet IMAGENET1K_V1)"},
            }, best_path)
            log(f"       ↳ 保存最佳模型（val_acc={va_acc:.2f}%）")

    # ---- 4. 结果 ----
    total_time = time.time() - t_start
    first, last = history[0], history[-1]
    log("\n" + "=" * 74)
    log("微调结果")
    log("=" * 74)
    log(f"首 epoch: train_loss={first['train_loss']:.4f} acc={first['train_acc']:.2f}% | "
        f"val_loss={first['val_loss']:.4f} acc={first['val_acc']:.2f}%")
    log(f"末 epoch: train_loss={last['train_loss']:.4f} acc={last['train_acc']:.2f}% | "
        f"val_loss={last['val_loss']:.4f} acc={last['val_acc']:.2f}%")
    log(f"最佳 val_acc: {best_val:.2f}%")
    log(f"loss 下降: {first['train_loss']:.4f} -> {last['train_loss']:.4f} "
        f"（降幅 {(first['train_loss'] - last['train_loss']) / first['train_loss'] * 100:.1f}%）")
    log(f"总用时: {total_time:.1f}s")
    if torch.cuda.is_available():
        log(f"显存峰值: {torch.cuda.max_memory_allocated() / 1024**2:.0f} MB")

    # 曲线图
    try:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        eps = [h["epoch"] for h in history]
        axes[0].plot(eps, [h["train_loss"] for h in history], "o-", label="训练")
        axes[0].plot(eps, [h["val_loss"] for h in history], "s-", label="验证")
        axes[0].set_title("损失曲线"); axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=.3)
        axes[1].plot(eps, [h["train_acc"] for h in history], "o-", label="训练")
        axes[1].plot(eps, [h["val_acc"] for h in history], "s-", label="验证")
        axes[1].set_title("准确率曲线"); axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)"); axes[1].legend(); axes[1].grid(alpha=.3)
        plt.tight_layout()
        plt.savefig(os.path.join(run_dir, "finetune_curves.png"), dpi=140)
        plt.close()
        log("曲线图: run/finetune_curves.png")
    except Exception as e:
        log(f"[警告] 绘图失败: {e}")

    result = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "weight_file": WEIGHT_FILE,
        "weight_loaded": {
            "official_tensors": len(official_sd),
            "missing_non_buffer": missing_non_buffer,
            "all_missing": missing,
            "unexpected": unexpected,
            "missing_only_fc": all(k.startswith("fc.") for k in missing_non_buffer),
            "conv1_matches_official": bool(conv1_ok),
        },
        "data": {
            "manifest_counts": integrity["manifest_total"],
            "manifest_match": integrity["counts_match_manifest"],
            "cross_split_leaks": integrity["cross_split_leaks"],
            "train_samples": len(train_recs),
            "val_samples": len(val_recs),
            "train_val_overlap": len(overlap),
            "num_classes": len(dm.class_to_idx),
        },
        "params": {"total": n_total, "trainable": n_trainable},
        "history": history,
        "summary": {
            "first_epoch": first, "last_epoch": last,
            "best_val_acc": best_val,
            "loss_drop_pct": round(
                (first["train_loss"] - last["train_loss"]) / first["train_loss"] * 100, 2),
            "runtime_seconds": round(total_time, 2),
            "gpu_peak_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1)
            if torch.cuda.is_available() else None,
        },
        "best_model_path": best_path,
    }
    out_json = os.path.join(args.output_dir, "finetune_result.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.output_dir, "finetune.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))
    log(f"\n结果: {out_json}")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
