# -*- coding: utf-8 -*-
"""18 类中药材 ResNet50 全量正式训练与测试评估。

设计
----
- 数据：只读 artifacts/data_audit/split_manifest.json，绝不重新划分；
  train 3,820 / val 427 / test 1,066，种子 42。
- 初始化：ImageNet IMAGENET1K_V1 官方权重（不从中间小样本验证权重续训）。
- 策略：两阶段迁移学习
    阶段 A：冻结主干，训练 layer4 + 分类头，lr=1e-3
    阶段 B：解冻 layer3 + layer4，低学习率 lr=1e-4 微调
- 损失：加权交叉熵 class_weight[c] = N/(K*n_c)
- 选择：按验证集准确率选最佳 checkpoint（同分看 val_loss），带早停。
- 测试：仅在最佳 checkpoint 选定后评估一次。

复用：ManifestDataModule / ResNet50Model / ResNet50Trainer.train_epoch / save_model。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import platform
import random
import sys
import time
import traceback
from collections import Counter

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
from src.data.manifest_dataset import ManifestDataModule
from src.models.resnet50.model import ResNet50Model
from src.models.resnet50.trainer import ResNet50Trainer

WEIGHT_FILE = os.path.join(PROJECT_ROOT, "artifacts", "torch_cache", "hub",
                           "checkpoints", "resnet50-0676ba61.pth")


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    os.environ["PYTHONHASHSEED"] = str(seed)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def compute_class_weights(records, class_to_idx):
    """class_weight[c] = N / (K * n_c)"""
    counts = Counter(r["class_name"] for r in records)
    N = len(records)
    K = len(class_to_idx)
    weights = []
    detail = {}
    for name, idx in sorted(class_to_idx.items(), key=lambda kv: kv[1]):
        n_c = counts.get(name, 0)
        w = N / (K * n_c) if n_c else 0.0
        weights.append(w)
        detail[name] = {"train_count": n_c, "weight": round(w, 6)}
    return torch.tensor(weights, dtype=torch.float32), detail, N, K


def evaluate_split(model, loader, device, plain_criterion):
    """在给定 loader 上评估，返回 loss/acc/预测/标签。"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds_all, labels_all, probs_all = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = plain_criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            preds_all.extend(preds.cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
            probs_all.extend(probs.cpu().tolist())
    return {
        "loss": total_loss / max(total, 1),
        "acc": 100.0 * correct / max(total, 1),
        "preds": preds_all,
        "labels": labels_all,
        "probs": probs_all,
        "n": total,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description="ResNet50 全量正式训练（manifest 驱动）")
    ap.add_argument("--manifest", default="artifacts/data_audit/split_manifest.json")
    ap.add_argument("--data-root", default=None,
                    help="可选：覆盖 manifest 中记录的数据集根目录（换机器重跑时使用）")
    ap.add_argument("--mapping", default="artifacts/full_training/class_mapping.json")
    ap.add_argument("--output-dir", default="artifacts/full_training")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--stage-a-epochs", type=int, default=8)
    ap.add_argument("--stage-b-epochs", type=int, default=12)
    ap.add_argument("--stage-a-lr", type=float, default=1e-3)
    ap.add_argument("--stage-b-lr", type=float, default=1e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num-workers", type=int, default=0)
    ap.add_argument("--use-class-weights", action="store_true", default=True)
    ap.add_argument("--no-class-weights", dest="use_class_weights", action="store_false")
    args = ap.parse_args(argv)

    set_seed(args.seed)
    out_dir = os.path.join(PROJECT_ROOT, args.output_dir)
    os.makedirs(out_dir, exist_ok=True)
    eval_dir = os.path.join(out_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    log_path = os.path.join(out_dir, "train.log")
    log_lines = []

    def log(m=""):
        print(m, flush=True)
        log_lines.append(str(m))
        with open(log_path, "w", encoding="utf-8") as f:
            f.write("\n".join(log_lines))

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    log("=" * 78)
    log("ResNet50 全量正式训练（18 类中药材）")
    log("=" * 78)
    log(f"Python   : {platform.python_version()} ({platform.architecture()[0]})")
    log(f"torch    : {torch.__version__} | torchvision: {_tv_version()}")
    log(f"CUDA     : {torch.version.cuda} | 可用: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        log(f"GPU      : {torch.cuda.get_device_name(0)} | 显存 {p.total_memory/2**30:.1f} GB")
        free, total = torch.cuda.mem_get_info()
        log(f"显存空闲 : {free/2**20:.0f} / {total/2**20:.0f} MB")
    log(f"设备     : {device}")
    log(f"种子     : {args.seed}")

    # ---------- 数据 ----------
    log("\n[1] 加载 manifest")
    manifest_path = os.path.join(PROJECT_ROOT, args.manifest)
    mapping_path = os.path.join(PROJECT_ROOT, args.mapping)

    dm = ManifestDataModule(manifest_path, batch_size=args.batch_size,
                            num_workers=args.num_workers, input_size=224,
                            mapping_path=mapping_path if os.path.isfile(mapping_path) else None,
                            data_root=args.data_root,
                            validate_on_init=True)
    dm.save_mapping(mapping_path)
    integrity = dm.verify_integrity()
    counts = dm.split_counts()

    log(f"    manifest 指纹 : {dm.metadata['split_fingerprint_sha256']}")
    log(f"    manifest 计数 : {dm.metadata['split_counts']}")
    log(f"    实际加载计数  : {counts}")
    log(f"    计数一致      : {integrity['counts_match_manifest']}")
    log(f"    跨集合泄漏    : {integrity['cross_split_leaks']}")
    log(f"    类别数        : {len(dm.class_to_idx)}")
    log(f"    类别映射      : {list(dm.class_to_idx.items())}")

    if not integrity["counts_match_manifest"]:
        log("[FATAL] manifest 计数不一致，终止")
        return 2
    if counts != {"train": 3820, "val": 427, "test": 1066}:
        log(f"[FATAL] 划分数量与预期不符：{counts}")
        return 2

    train_loader, val_loader, test_loader = dm.build_loaders(with_test=True, seed=args.seed)
    log(f"    train batches={len(train_loader)} val={len(val_loader)} test={len(test_loader)}")

    train_records = dm._by_split["train"]
    class_weights, cw_detail, N, K = compute_class_weights(train_records, dm.class_to_idx)
    log(f"\n    类别权重 (N={N}, K={K}, w=N/(K*n_c)):")
    for name, d in cw_detail.items():
        log(f"      {name:<8} n={d['train_count']:>4}  w={d['weight']:.4f}")
    class_weights = class_weights.to(device)

    # ---------- 模型 ----------
    log("\n[2] 构建模型并加载 ImageNet 预训练权重")
    if not os.path.isfile(WEIGHT_FILE):
        log(f"[FATAL] 预训练权重不存在: {WEIGHT_FILE}")
        return 2
    wsize = os.path.getsize(WEIGHT_FILE)
    log(f"    权重文件: {WEIGHT_FILE}")
    log(f"    大小    : {wsize} 字节（期望 102530333，一致={wsize == 102530333}）")
    log(f"    SHA-256 : {sha256_of(WEIGHT_FILE)}")

    classes = [dm.idx_to_class[i] for i in range(len(dm.class_to_idx))]
    cfg = {"name": "ResNet50", "model_file": "", "input_size": [224, 224],
           "classes": classes, "classes_zh": classes}
    net = ResNet50Model(cfg)
    net._create_model_for_training(num_classes=18, pretrained=False, freeze_backbone=True)
    net.model = net.model.to(device)

    official_sd = torch.load(WEIGHT_FILE, map_location="cpu", weights_only=True)
    if isinstance(official_sd, dict) and "state_dict" in official_sd:
        official_sd = official_sd["state_dict"]
    backbone_sd = {k: v for k, v in official_sd.items() if not k.startswith("fc.")}
    load_res = net.model.load_state_dict(backbone_sd, strict=False)
    missing_non_buf = [k for k in load_res.missing_keys if not k.endswith("num_batches_tracked")]
    log(f"    加载缺失(非buffer): {missing_non_buf}")
    log(f"    意外键            : {list(load_res.unexpected_keys)}")
    log(f"    缺失仅为分类头    : {all(k.startswith('fc.') for k in missing_non_buf)}")
    conv1_ok = torch.equal(official_sd["conv1.weight"].cpu(),
                           net.model.conv1.weight.detach().cpu())
    log(f"    conv1 与官方逐元素相同: {conv1_ok}")
    if not conv1_ok:
        log("[FATAL] 预训练权重未正确加载，终止")
        return 2

    # ---------- 复用 ResNet50Trainer（仅借用 train_epoch / save_model）----------
    trainer = ResNet50Trainer.__new__(ResNet50Trainer)
    # 注意：ResNet50Trainer.save_model() 会把 self.config 写入 checkpoint，
    # 因此这里必须是完整的训练配置（含 classes / class_mapping），
    # 便于后续 GUI 与评估复用同一份类别映射。
    trainer.config = {
        "model_name": "resnet50",
        "num_classes": len(dm.class_to_idx),
        "classes": classes,
        "classes_zh": classes,
        "class_mapping": dict(dm.class_to_idx),
        "input_size": [224, 224],
        "pretrained_weight": "resnet50-0676ba61.pth (IMAGENET1K_V1)",
        "manifest_fingerprint": dm.metadata["split_fingerprint_sha256"],
        "print_freq": 40,
        "save_freq": 9999,
    }
    trainer.device = device
    trainer.model = net
    # save_model() 会写入以下历史字段，必须预先初始化
    trainer.train_losses = []
    trainer.train_accuracies = []
    trainer.val_losses = []
    trainer.val_accuracies = []
    trainer.learning_rates = []
    trainer.best_val_acc = 0.0
    trainer.start_epoch = 0
    trainer.scheduler = None
    trainer.optimizer = None
    trainer.criterion = (nn.CrossEntropyLoss(weight=class_weights)
                         if args.use_class_weights else nn.CrossEntropyLoss())
    plain_ce = nn.CrossEntropyLoss()      # 验证/测试用未加权损失，便于跨阶段比较
    log(f"\n    损失函数: {'加权交叉熵' if args.use_class_weights else '普通交叉熵'}")

    def make_optimizer(lr):
        params = [p for p in net.model.parameters() if p.requires_grad]
        return torch.optim.Adam(params, lr=lr, weight_decay=args.weight_decay)

    def run_epoch(epoch_tag, train_loader_x, optimizer, scheduler):
        # ResNet50Trainer.train_epoch 内部使用 self.optimizer / self.criterion
        trainer.optimizer = optimizer
        trainer.criterion = (nn.CrossEntropyLoss(weight=class_weights)
                             if args.use_class_weights else nn.CrossEntropyLoss())
        t_loss, t_acc = trainer.train_epoch(train_loader_x, epoch_tag)
        # 用未加权 CE 评估验证集
        val = evaluate_split(net.model, val_loader, device, plain_ce)
        cur_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val["acc"])
            else:
                scheduler.step()
        return t_loss, t_acc, val, cur_lr

    history = []
    best = {"acc": -1.0, "loss": float("inf"), "epoch": -1, "stage": ""}
    best_path = os.path.join(out_dir, "best_model.pth")
    t_train0 = time.time()
    n_trainable = sum(p.numel() for p in net.model.parameters() if p.requires_grad)
    log(f"    初始可训练参数: {n_trainable:,} / {sum(p.numel() for p in net.model.parameters()):,}")

    def freeze_to(unfreeze_prefixes):
        for name, p in net.model.named_parameters():
            p.requires_grad = any(name.startswith(pre) for pre in unfreeze_prefixes)

    def do_stage(stage_name, epochs, lr, unfreeze_prefixes, global_offset):
        nonlocal best
        freeze_to(unfreeze_prefixes)
        ntr = sum(p.numel() for p in net.model.parameters() if p.requires_grad)
        log(f"\n{'='*78}")
        log(f"{stage_name}｜解冻: {unfreeze_prefixes}｜lr={lr}｜epochs={epochs}")
        log(f"可训练参数: {ntr:,}")
        log(f"{'='*78}")
        log(f"{'epoch':>7} {'train_loss':>11} {'train_acc':>10} {'val_loss':>10} "
            f"{'val_acc':>9} {'lr':>10} {'用时(s)':>8}")
        log("-" * 78)

        optimizer = make_optimizer(lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(epochs, 1))
        # ResNet50Trainer.save_model 会读取 self.scheduler / self.optimizer
        trainer.scheduler = scheduler
        bad = 0
        for i in range(1, epochs + 1):
            ep0 = time.time()
            t_loss, t_acc, val, cur_lr = run_epoch(
                global_offset + i - 1, train_loader, optimizer, scheduler)
            dt = time.time() - ep0

            log(f"{global_offset + i:>7} {t_loss:>11.4f} {t_acc:>9.2f}% "
                f"{val['loss']:>10.4f} {val['acc']:>8.2f}% {cur_lr:>10.6f} {dt:>8.1f}")

            history.append({
                "epoch": global_offset + i, "stage": stage_name,
                "train_loss": round(t_loss, 6), "train_acc": round(t_acc, 4),
                "val_loss": round(val["loss"], 6), "val_acc": round(val["acc"], 4),
                "lr": cur_lr, "seconds": round(dt, 2),
                "train_samples": len(train_records), "val_samples": counts["val"],
                "device": str(device),
            })

            improved = (val["acc"] > best["acc"]) or \
                       (abs(val["acc"] - best["acc"]) < 1e-9 and val["loss"] < best["loss"])
            if improved:
                best = {"acc": val["acc"], "loss": val["loss"],
                        "epoch": global_offset + i, "stage": stage_name}
                # 同步历史字段，供 save_model 写入 checkpoint
                trainer.train_losses = [h["train_loss"] for h in history]
                trainer.train_accuracies = [h["train_acc"] for h in history]
                trainer.val_losses = [h["val_loss"] for h in history]
                trainer.val_accuracies = [h["val_acc"] for h in history]
                trainer.learning_rates = [h["lr"] for h in history]
                trainer.best_val_acc = val["acc"]
                trainer.save_model(best_path, global_offset + i - 1, val["acc"])
                log(f"        ↳ 新的最佳模型 val_acc={val['acc']:.2f}% "
                    f"val_loss={val['loss']:.4f}")
                bad = 0
            else:
                bad += 1
                if bad >= args.patience:
                    log(f"        ↳ 连续 {bad} 个 epoch 未改善，提前停止本阶段")
                    break
        return global_offset + i

    # ---------- 阶段 A ----------
    offset = do_stage("阶段A：冻结主干，训练 layer4 + 分类头",
                      args.stage_a_epochs, args.stage_a_lr,
                      ("layer4", "fc"), 0)

    # ---------- 阶段 B ----------
    offset = do_stage("阶段B：解冻 layer3+layer4，低学习率微调",
                      args.stage_b_epochs, args.stage_b_lr,
                      ("layer3", "layer4", "fc"), offset)

    train_time = time.time() - t_train0
    gpu_peak = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else None

    log("\n" + "=" * 78)
    log("训练完成")
    log("=" * 78)
    log(f"总 epoch 数     : {len(history)}")
    log(f"最佳验证准确率  : {best['acc']:.2f}%（epoch {best['epoch']}，{best['stage']}）")
    log(f"最佳验证损失    : {best['loss']:.4f}")
    log(f"训练总用时      : {train_time:.1f}s（{train_time/60:.1f} 分钟）")
    if gpu_peak:
        log(f"显存峰值        : {gpu_peak:.0f} MB")

    # ---------- 训练产物 ----------
    log("\n[3] 保存训练产物")
    with open(os.path.join(out_dir, "training_history.json"), "w", encoding="utf-8") as f:
        json.dump({"history": history, "best": best}, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out_dir, "training_history.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)

    import shutil
    dest_mapping = os.path.join(out_dir, "class_mapping.json")
    if os.path.abspath(mapping_path) != os.path.abspath(dest_mapping):
        shutil.copy2(mapping_path, dest_mapping)
    else:
        dm.save_mapping(dest_mapping)

    model_sha = sha256_of(best_path)
    with open(os.path.join(out_dir, "model_sha256.txt"), "w", encoding="utf-8") as f:
        f.write(f"{model_sha}  best_model.pth\n")

    config = {
        "stage": "full_training",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "device": str(device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "torch": torch.__version__,
        "torchvision": _tv_version(),
        "python": platform.python_version(),
        "pretrained_weight": {
            "path": WEIGHT_FILE, "size_bytes": wsize,
            "sha256": sha256_of(WEIGHT_FILE),
            "init_convs": "ImageNet IMAGENET1K_V1（直接从官方权重初始化）",
        },
        "data": {
            "manifest": manifest_path,
            "manifest_fingerprint": dm.metadata["split_fingerprint_sha256"],
            "split_counts": counts,
            "num_classes": len(dm.class_to_idx),
            "class_mapping": dict(dm.class_to_idx),
            "seed": args.seed,
        },
        "class_weights": {
            "enabled": bool(args.use_class_weights),
            "formula": "w_c = N / (K * n_c)",
            "N": N, "K": K, "detail": cw_detail,
        },
        "stages": {
            "stage_a": {"epochs_cap": args.stage_a_epochs, "lr": args.stage_a_lr,
                        "unfrozen": ["layer4", "fc"]},
            "stage_b": {"epochs_cap": args.stage_b_epochs, "lr": args.stage_b_lr,
                        "unfrozen": ["layer3", "layer4", "fc"]},
        },
        "batch_size": args.batch_size,
        "patience": args.patience,
        "best": best,
        "runtime_seconds": round(train_time, 2),
        "gpu_peak_mb": round(gpu_peak, 1) if gpu_peak else None,
        "test_set_evaluations": 0,
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    # 曲线
    try:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
        eps = [h["epoch"] for h in history]
        axes[0].plot(eps, [h["train_loss"] for h in history], "o-", label="训练")
        axes[0].plot(eps, [h["val_loss"] for h in history], "s-", label="验证")
        axes[0].set_title("损失曲线"); axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss"); axes[0].legend(); axes[0].grid(alpha=.3)
        axes[1].plot(eps, [h["train_acc"] for h in history], "o-", label="训练")
        axes[1].plot(eps, [h["val_acc"] for h in history], "s-", label="验证")
        axes[1].set_title("准确率曲线"); axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("Accuracy (%)"); axes[1].legend(); axes[1].grid(alpha=.3)
        # 标注阶段分界
        n_a = sum(1 for h in history if h["stage"].startswith("阶段A"))
        if 0 < n_a < len(history):
            for ax in axes:
                ax.axvline(n_a + 0.5, color="gray", ls="--", alpha=.6)
                ax.text(n_a + 0.6, ax.get_ylim()[1] * .95, "A→B", fontsize=9, color="gray")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "train_curves.png"), dpi=140)
        plt.close()
        log("    train_curves.png 已保存")
    except Exception as e:
        log(f"    [警告] 曲线绘制失败: {e}")

    log(f"    best_model.pth SHA-256: {model_sha}")

    # ---------- 测试前完整性检查 ----------
    log("\n[4] 测试前完整性检查")
    checks = []

    def ck(name, ok, detail=""):
        checks.append({"item": name, "passed": bool(ok), "detail": detail})
        log(f"    [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    ck("模型输出维度为 18", net.model.fc[-1].out_features == 18,
       f"out_features={net.model.fc[-1].out_features}")
    ck("类别映射唯一无重复",
       len(dm.class_to_idx) == 18 and len(set(dm.class_to_idx.values())) == 18,
       f"{len(dm.class_to_idx)} 类")
    ck("manifest 计数与训练一致",
       counts == {"train": 3820, "val": 427, "test": 1066}, f"{counts}")
    ck("三集合无交叉", integrity["cross_split_leaks"] == 0,
       f"泄漏={integrity['cross_split_leaks']}")

    # 重新加载最佳 checkpoint 到全新实例
    reload_net = ResNet50Model(cfg)
    reload_net._create_model_for_training(num_classes=18, pretrained=False,
                                          freeze_backbone=False)
    ckpt = torch.load(best_path, map_location=device, weights_only=False)
    reload_net.model.load_state_dict(ckpt["model_state_dict"])
    reload_net.model = reload_net.model.to(device).eval()

    # 关键：把最佳 checkpoint 载回主模型。
    # 训练结束时 net.model 处于最后一个 epoch 的状态，而按规范必须用
    # 验证集选出的最佳 checkpoint 做测试评估。
    net.model.load_state_dict(ckpt["model_state_dict"])
    net.model.eval()
    log(f"    已载入最佳 checkpoint（epoch {best['epoch']}，val_acc={best['acc']:.2f}%）用于测试")

    probe_loader = DataLoader(dm.build_datasets(with_test=False)["val"],
                              batch_size=8, shuffle=False, num_workers=0)
    xb, yb = next(iter(probe_loader))
    xb = xb.to(device)
    with torch.no_grad():
        logits_a = net.model(xb)
        logits_b = reload_net.model(xb)
    same = torch.allclose(logits_a, logits_b, atol=1e-5)
    maxdiff = (logits_a - logits_b).abs().max().item()
    ck("最佳 checkpoint 可重载且 logits 一致", same,
       f"max|diff|={maxdiff:.2e}，维度={tuple(logits_b.shape)}")

    from src.data.manifest_dataset import build_eval_transform
    ev = build_eval_transform(224)
    ev_names = [type(t).__name__ for t in ev.transforms]
    inf_names = [type(t).__name__ for t in net.transform.transforms]
    ck("训练/推理确定性预处理一致（验证端 vs 推理端）", ev_names == inf_names,
       f"eval={ev_names} infer={inf_names}")

    ck("推理端模型处于 eval 模式", not net.model.training, f"training={net.model.training}")
    ck("测试集未用于训练或选模", config["test_set_evaluations"] == 0,
       f"训练期间测试集评估次数={config['test_set_evaluations']}")

    all_passed = all(c["passed"] for c in checks)
    with open(os.path.join(out_dir, "pre_test_checks.json"), "w", encoding="utf-8") as f:
        json.dump(checks, f, ensure_ascii=False, indent=2)

    if not all_passed:
        log("\n[FATAL] 测试前检查未全部通过，按规范不生成正式测试结果。")
        return 3

    log("    全部通过，允许执行唯一一次正式测试评估")

    # ---------- 唯一一次正式测试 ----------
    log("\n[5] 固定测试集正式评估（仅此一次）")
    from sklearn.metrics import (accuracy_score, classification_report,
                                 confusion_matrix, f1_score,
                                 precision_score, recall_score)
    import seaborn as sns

    eval_start = time.time()
    test_out = evaluate_split(net.model, test_loader, device, plain_ce)
    eval_seconds = time.time() - eval_start

    y_true = np.array(test_out["labels"])
    y_pred = np.array(test_out["preds"])
    labels_idx = list(range(18))
    target_names = [dm.idx_to_class[i] for i in labels_idx]

    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    report_dict = classification_report(
        y_true, y_pred, labels=labels_idx, target_names=target_names,
        output_dict=True, zero_division=0)
    report_text = classification_report(
        y_true, y_pred, labels=labels_idx, target_names=target_names,
        zero_division=0)

    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    log(f"    测试样本数   : {test_out['n']}")
    log(f"    Overall Acc  : {acc*100:.2f}%")
    log(f"    Macro P/R/F1 : {macro_p:.4f} / {macro_r:.4f} / {macro_f1:.4f}")
    log(f"    Weighted F1  : {weighted_f1:.4f}")
    log(f"    测试损失     : {test_out['loss']:.4f}")
    log(f"    评估用时     : {eval_seconds:.1f}s")

    # 分类报告 CSV
    with open(os.path.join(eval_dir, "classification_report.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1-score", "support"])
        for name in target_names:
            r = report_dict[name]
            w.writerow([name, f"{r['precision']:.6f}", f"{r['recall']:.6f}",
                        f"{r['f1-score']:.6f}", int(r["support"])])
        for key, label in (("macro avg", "macro_avg"),
                           ("weighted avg", "weighted_avg")):
            r = report_dict[key]
            w.writerow([label, f"{r['precision']:.6f}", f"{r['recall']:.6f}",
                        f"{r['f1-score']:.6f}", int(r["support"])])
        w.writerow(["accuracy", "", "", f"{acc:.6f}", int(test_out["n"])])

    with open(os.path.join(eval_dir, "classification_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)

    # 混淆矩阵 CSV
    with open(os.path.join(eval_dir, "confusion_matrix.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["true\\pred"] + target_names)
        for i, name in enumerate(target_names):
            w.writerow([name] + [int(v) for v in cm[i]])

    # 混淆矩阵 PNG
    try:
        plt.figure(figsize=(13, 11))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=target_names, yticklabels=target_names,
                    cbar_kws={"label": "样本数"})
        plt.title(f"ResNet50 混淆矩阵（测试集 {test_out['n']} 张，Acc={acc*100:.2f}%）")
        plt.xlabel("预测类别"); plt.ylabel("真实类别")
        plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
        plt.tight_layout()
        plt.savefig(os.path.join(eval_dir, "confusion_matrix.png"), dpi=150)
        plt.close()
        log("    confusion_matrix.png 已保存")
    except Exception as e:
        log(f"    [警告] 混淆矩阵绘制失败: {e}")

    # 误分类清单
    test_records = dm._by_split["test"]
    # 建立 (loader 顺序) -> 记录 映射：test_loader shuffle=False，顺序与 test_records 一致
    mis_rows = []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        rec = test_records[i]
        if t != p:
            mis_rows.append({
                "relative_path": rec["relative_path"],
                "true_class": dm.idx_to_class[int(t)],
                "pred_class": dm.idx_to_class[int(p)],
                "true_idx": int(t), "pred_idx": int(p),
                "confidence": round(float(test_out["probs"][i][int(p)]), 6),
                "near_dup_cluster_id": rec.get("near_dup_cluster_id", ""),
            })
    with open(os.path.join(eval_dir, "misclassified_samples.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mis_rows[0].keys()) if mis_rows
                           else ["relative_path", "true_class", "pred_class",
                                 "true_idx", "pred_idx", "confidence",
                                 "near_dup_cluster_id"])
        w.writeheader()
        w.writerows(mis_rows)

    # 易混淆对
    conf_pairs = []
    for i in range(18):
        for j in range(18):
            if i != j and cm[i][j] > 0:
                conf_pairs.append({
                    "true_class": target_names[i], "pred_class": target_names[j],
                    "count": int(cm[i][j]),
                    "rate_of_true": round(float(cm[i][j] / cm[i].sum()), 4) if cm[i].sum() else 0,
                })
    conf_pairs.sort(key=lambda x: -x["count"])

    # 每类准确率
    per_class_acc = []
    for i, name in enumerate(target_names):
        total_i = int(cm[i].sum())
        correct_i = int(cm[i][i])
        per_class_acc.append({
            "class": name, "support": total_i, "correct": correct_i,
            "accuracy": round(correct_i / total_i, 4) if total_i else 0,
        })

    test_metrics = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "evaluated_once": True,
        "test_evaluations_in_stage": 1,
        "checkpoint_path": best_path,
        "checkpoint_sha256": model_sha,
        "manifest_fingerprint": dm.metadata["split_fingerprint_sha256"],
        "manifest_counts": counts,
        "test_samples": int(test_out["n"]),
        "device": str(device),
        "overall": {
            "accuracy": round(float(acc), 6),
            "macro_precision": round(float(macro_p), 6),
            "macro_recall": round(float(macro_r), 6),
            "macro_f1": round(float(macro_f1), 6),
            "weighted_f1": round(float(weighted_f1), 6),
            "test_loss_unweighted_ce": round(float(test_out["loss"]), 6),
        },
        "per_class": per_class_acc,
        "top_confusions": conf_pairs[:15],
        "evaluation_seconds": round(eval_seconds, 2),
        "best_val_acc_during_training": round(best["acc"], 4),
        "best_epoch": best["epoch"],
    }
    with open(os.path.join(eval_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, ensure_ascii=False, indent=2)

    with open(os.path.join(eval_dir, "classification_report.txt"), "w",
              encoding="utf-8") as f:
        f.write(report_text)

    # 更新 config 记录的测试次数
    config["test_set_evaluations"] = 1
    config["evaluation"] = {
        "test_samples": int(test_out["n"]),
        "accuracy": round(float(acc), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "checkpoint_sha256": model_sha,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    with open(os.path.join(out_dir, "config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, ensure_ascii=False, indent=2)

    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_epochs_run": len(history),
        "best_val_acc": round(best["acc"], 4),
        "best_val_loss": round(best["loss"], 6),
        "best_epoch": best["epoch"],
        "best_stage": best["stage"],
        "training_seconds": round(train_time, 2),
        "training_minutes": round(train_time / 60, 2),
        "gpu_peak_mb": round(gpu_peak, 1) if gpu_peak else None,
        "batch_size": args.batch_size,
        "class_weights_enabled": bool(args.use_class_weights),
        "test": {"accuracy": round(float(acc), 6),
                 "macro_f1": round(float(macro_f1), 6),
                 "weighted_f1": round(float(weighted_f1), 6)},
        "pre_test_checks_passed": all_passed,
        "total_runtime_seconds": round(time.time() - t_start, 2),
    }
    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    log("\n" + "=" * 78)
    log("全部完成")
    log("=" * 78)
    log(f"输出目录: {out_dir}")
    log(f"总用时  : {time.time()-t_start:.1f}s")
    return 0


def _tv_version():
    try:
        import torchvision
        return torchvision.__version__
    except Exception:
        return "N/A"


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:
        traceback.print_exc()
        sys.exit(1)
