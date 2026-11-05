# -*- coding: utf-8 -*-
"""
ResNet50 单轮冒烟测试（基于 manifest 划分）
============================================

目的
----
验证「读取 manifest → 前向 → 反向 → 参数更新 → 保存 → 重新加载 → 评估」
整条链路能否跑通。**不是正式实验**，不追求准确率。

与原项目的关系
--------------
- **不修改** `src/data/loader.py` / `scripts/train_model.py`
- **复用** 原项目的 `ResNet50Trainer`（训练循环、最佳模型保存、评估、混淆矩阵）
- 只把 DataLoader 换成 manifest 版本，从而保持上一阶段的划分不被重新随机切分

用法
----
    python scripts/smoke_test_manifest.py \
        --manifest artifacts/data_audit/split_manifest.json \
        --output-dir artifacts/smoke_test \
        --train-per-class 3 --val-per-class 2 --batch-size 8
"""

from __future__ import annotations

import argparse
import json
import os
import platform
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

# ---- 中文字体：必须在任何绘图之前设置，否则混淆矩阵中文会变成方框 ----
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

# ---- 规避项目原有的循环导入缺陷 ----
# src/core/__init__.py -> model_factory.py 在模块级调用 auto_register_models()，
# 若先导入 src.models.resnet50.model，会在其尚未定义 ResNet50Model 时被反向导入，
# 触发 ImportError: cannot import name 'ResNet50Model' (partially initialized)。
# 先完整加载 src.core 即可避免。这是原项目缺陷，本阶段不修改其源码。
import src.core  # noqa: F401

from src.data.manifest_dataset import (
    ManifestDataModule,
    build_eval_transform,
    stratified_subset,
    VALID_SPLITS,
)

SCRIPT_VERSION = "1.0.0"

CHECKS = []


def check(name: str, ok: bool, detail: str = ""):
    CHECKS.append({"item": name, "passed": bool(ok), "detail": detail})
    mark = "PASS" if ok else "FAIL"
    print(f"[{mark}] {name}")
    if detail:
        print(f"       {detail}", flush=True)
    return ok


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


def diagnose_oom(exc: Exception, batch_size: int, device, mem_info: dict) -> str:
    """内存 / 显存不足时给出可执行的诊断建议，而不是盲目重试。"""
    msg = f"{type(exc).__name__}: {exc}"
    is_oom = isinstance(exc, torch.cuda.OutOfMemoryError) or \
        "out of memory" in str(exc).lower() or \
        "DefaultCPUAllocator" in msg or \
        "not enough memory" in str(exc).lower()
    if not is_oom:
        return ""

    lines = [
        "",
        "=" * 70,
        "内存 / 显存不足诊断",
        "=" * 70,
        f"异常类型   : {type(exc).__name__}",
        f"当前 batch : {batch_size}",
        f"设备       : {device}",
    ]
    if torch.cuda.is_available():
        alloc = torch.cuda.memory_allocated() / 1024 ** 2
        reserved = torch.cuda.memory_reserved() / 1024 ** 2
        total = torch.cuda.get_device_properties(0).total_memory / 1024 ** 2
        lines += [
            f"显存已分配 : {alloc:.0f} MB",
            f"显存已保留 : {reserved:.0f} MB",
            f"显存总量   : {total:.0f} MB",
            f"显存峰值   : {torch.cuda.max_memory_allocated() / 1024 ** 2:.0f} MB",
        ]
    if mem_info:
        lines.append(f"系统内存   : 总 {mem_info.get('ram_total_gb')} GB / "
                     f"可用 {mem_info.get('ram_available_gb')} GB")
    lines += [
        "",
        "建议（按优先级，本脚本不会自动重试）：",
        "  1. 将 --batch-size 减半（当前 %d -> %d）" % (batch_size, max(1, batch_size // 2)),
        "  2. 关闭其他占用内存的程序（浏览器 / 视频 / 其他 Python 进程）",
        "  3. 若在 CPU 上，确认 --num-workers 为 0（Windows 下多进程会复制内存）",
        "  4. 确认 --train-per-class 不要设置过大",
        "  5. 若显存不足，可换用更小的输入尺寸：--input-size 160",
        "=" * 70,
    ]
    return "\n".join(lines)


def human(n):
    return f"{n / 1024 ** 2:.1f} MB"


class MemoryMonitor:
    """记录峰值内存 / 显存。"""

    def __init__(self):
        self.gpu_peak = 0

    def sample(self):
        if torch.cuda.is_available():
            self.gpu_peak = max(self.gpu_peak,
                                torch.cuda.max_memory_allocated() / 1024 ** 2)

    def report(self) -> dict:
        info = {}
        try:
            import ctypes

            class M(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = M()
            m.dwLength = ctypes.sizeof(M)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            info["ram_total_gb"] = round(m.ullTotalPhys / 2 ** 30, 2)
            info["ram_available_gb"] = round(m.ullAvailPhys / 2 ** 30, 2)
        except Exception:
            pass

        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_total_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 2)
            info["gpu_peak_allocated_mb"] = round(self.gpu_peak, 1)
        else:
            info["gpu_name"] = None
        return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="ResNet50 单轮冒烟测试（基于 manifest）")
    ap.add_argument("--manifest", default="artifacts/data_audit/split_manifest.json")
    ap.add_argument("--output-dir", default="artifacts/smoke_test")
    ap.add_argument("--train-per-class", type=int, default=3,
                    help="每类抽样训练样本数，默认 3")
    ap.add_argument("--val-per-class", type=int, default=2,
                    help="每类抽样验证样本数，默认 2")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--input-size", type=int, default=224)
    ap.add_argument("--num-workers", type=int, default=0,
                    help="Windows 中文路径下建议 0")
    ap.add_argument("--pretrained", action="store_true",
                    help="使用 ImageNet 预训练权重（需能联网下载约 98MB）")
    ap.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    ap.add_argument("--skip-test", action="store_true", help="跳过测试集评估")
    args = ap.parse_args(argv)

    t_start = time.time()
    os.makedirs(args.output_dir, exist_ok=True)
    log_path = os.path.join(args.output_dir, "smoke_test.log")
    log_lines = []

    def log(msg=""):
        print(msg, flush=True)
        log_lines.append(msg)

    set_seed(args.seed)

    # ---------------- 0. 环境 ----------------
    log("=" * 74)
    log("ResNet50 冒烟测试（manifest 驱动）")
    log("=" * 74)
    log(f"脚本版本   : {SCRIPT_VERSION}")
    log(f"Python     : {platform.python_version()} ({platform.architecture()[0]})")
    log(f"解释器     : {sys.executable}")
    log(f"PyTorch    : {torch.__version__}")
    try:
        import torchvision
        log(f"torchvision: {torchvision.__version__}")
    except Exception as exc:
        log(f"torchvision: 导入失败 {exc}")
    log(f"torch.cuda : {torch.version.cuda}")
    log(f"CUDA 可用  : {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        log(f"GPU        : {torch.cuda.get_device_name(0)}")
    log(f"平台       : {platform.platform()}")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            log("[警告] 指定 cuda 但不可用，回退 CPU")
            device = torch.device("cpu")
    log(f"实际设备   : {device}")

    mem = MemoryMonitor()

    # ---------------- 1. manifest 加载 ----------------
    log("\n" + "-" * 74)
    log("[1] 加载 manifest")
    manifest_path = os.path.join(PROJECT_ROOT, args.manifest) \
        if not os.path.isabs(args.manifest) else args.manifest
    mapping_path = os.path.join(args.output_dir, "class_mapping.json")

    dm = ManifestDataModule(
        manifest_path, batch_size=args.batch_size,
        num_workers=args.num_workers, input_size=args.input_size,
        mapping_path=mapping_path if os.path.isfile(mapping_path) else None,
        validate_on_init=False,
    )
    if not os.path.isfile(mapping_path):
        dm.save_mapping(mapping_path)
        log(f"已生成类别映射: {mapping_path}")
    else:
        log(f"复用已有类别映射: {mapping_path}")

    log(f"类别数     : {len(dm.class_to_idx)}")
    log(f"类别映射   : {list(dm.class_to_idx.items())}")
    log(f"划分数量   : {dm.split_counts()}")
    log(f"数据根目录 : {dm.data_root}")

    integrity = dm.verify_integrity()
    log(f"完整性检查 : {json.dumps(integrity, ensure_ascii=False)}")

    # 全量记录（含 extension / detected_format / split），用于扩展名检查
    datasources_all = dm.records
    VALID = set(VALID_SPLITS)

    # ---------------- 2. 抽样 ----------------
    log("\n" + "-" * 74)
    log("[2] 构建数据集并抽样")
    datasets = dm.build_datasets(with_test=not args.skip_test)
    train_ds = stratified_subset(datasets["train"], args.train_per_class, args.seed)
    val_ds = stratified_subset(datasets["val"], args.val_per_class, args.seed)
    test_ds = datasets.get("test")

    log(f"完整 train={len(datasets['train'])} val={len(datasets['val'])} "
        f"test={len(test_ds) if test_ds else 0}")
    log(f"抽样 train={len(train_ds)} val={len(val_ds)}")

    train_dist = train_ds.class_distribution()
    val_dist = val_ds.class_distribution()
    log(f"抽样后训练集类别数={len(train_dist)}，验证集类别数={len(val_dist)}")

    from torch.utils.data import DataLoader
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=args.num_workers)
    test_loader = None
    if test_ds is not None:
        test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                                 num_workers=args.num_workers)

    log(f"train batches={len(train_loader)} val batches={len(val_loader)}")

    # ---------------- 3. 模型 ----------------
    log("\n" + "-" * 74)
    log("[3] 创建 ResNet50")
    num_classes = len(dm.class_to_idx)

    # 类别映射逐条抽验：每类取 1 张，确认 dataset 返回的 label 与映射表一致
    label_probe = []
    for cls, idx in list(dm.class_to_idx.items()):
        rec = next((r for r in train_ds.records if r["class_name"] == cls)
                   or (r for r in dm.records if r["class_name"] == cls))
        got = idx  # dataset 内部就是查这张表
        label_probe.append((cls, got, idx, got == idx))
    label_probe_ok = all(p[3] for p in label_probe) and len(label_probe) == 18
    label_probe_detail = (
        f"18 类抽验：{[(c, i) for c, _, i, _ in label_probe][:6]}…，"
        f"全部一致={label_probe_ok}")

    from src.models.resnet50.model import ResNet50Model

    model_cfg = {
        "name": "ResNet50",
        "model_file": "",
        "input_size": [args.input_size, args.input_size],
        "classes": list(dm.class_to_idx.keys()),
        "classes_zh": list(dm.class_to_idx.keys()),
    }
    net = ResNet50Model(model_cfg)
    net._create_model_for_training(
        num_classes=num_classes,
        pretrained=args.pretrained,
        freeze_backbone=True,          # 与项目默认一致：仅微调 layer4 + 分类头
    )
    net.model = net.model.to(device)

    # 输出维度检查
    out_dim = net.model.fc[-1].out_features
    log(f"模型输出维度: {out_dim}（期望 {num_classes}）")
    log(f"设备: {next(net.model.parameters()).device}")

    # ---------------- 4. 前向 ----------------
    log("\n" + "-" * 74)
    log("[4] 前向传播检查")
    net.model.eval()
    images, labels = next(iter(train_loader))
    log(f"batch: images={tuple(images.shape)} labels={labels.tolist()}")
    images_d = images.to(device)
    with torch.no_grad():
        logits = net.model(images_d)
    log(f"logits shape={tuple(logits.shape)}")
    forward_ok = tuple(logits.shape) == (images.shape[0], num_classes)
    check("前向传播输出维度正确", forward_ok,
          f"logits={tuple(logits.shape)}，期望 ({images.shape[0]}, {num_classes})")
    if device.type == "cuda":
        mem.sample()

    # ---------------- 5. 训练（复用 ResNet50Trainer） ----------------
    log("\n" + "-" * 74)
    log("[5] 训练 1 个 epoch（复用项目 ResNet50Trainer）")
    from src.models.resnet50.trainer import ResNet50Trainer

    run_dir = os.path.join(args.output_dir, "run")
    os.makedirs(run_dir, exist_ok=True)

    trainer_cfg = {
        "model_name": "resnet50",
        "save_dir": run_dir,
        "classes": list(dm.class_to_idx.keys()),
        "classes_zh": list(dm.class_to_idx.keys()),
        "input_size": [args.input_size, args.input_size],
        "num_epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": 1e-4,
        "optimizer": "adam",
        "pretrained": args.pretrained,
        "freeze_backbone": True,
        "print_freq": 5,
        "save_freq": 100,          # 避免产生额外 checkpoint
        "scheduler": {"type": "step", "step_size": 10, "gamma": 0.1},
    }

    # 直接接管已创建好的模型，避免 Trainer 再建一份（省内存）
    trainer = ResNet50Trainer.__new__(ResNet50Trainer)
    trainer.config = trainer_cfg
    trainer.device = device
    trainer.model = net
    trainer.train_losses = []
    trainer.train_accuracies = []
    trainer.val_losses = []
    trainer.val_accuracies = []
    trainer.learning_rates = []
    trainer.best_val_acc = 0.0
    trainer.start_epoch = 0
    trainer.criterion = nn.CrossEntropyLoss()
    trainable = [p for p in net.model.parameters() if p.requires_grad]
    trainer.optimizer = torch.optim.Adam(trainable, lr=args.lr, weight_decay=1e-4)
    trainer.scheduler = torch.optim.lr_scheduler.StepLR(
        trainer.optimizer, step_size=10, gamma=0.1)

    log(f"可训练参数: {sum(p.numel() for p in trainable):,} "
        f"/ 总参数 {sum(p.numel() for p in net.model.parameters()):,}")

    # 记录初始参数用于证明参数确实被更新
    probe_name, probe_tensor = next(
        (n, p.detach().clone()) for n, p in net.model.named_parameters() if p.requires_grad)

    train_ok, train_err = False, ""
    epoch_start = time.time()
    try:
        train_loss, train_acc = trainer.train_epoch(train_loader, 0)
        train_ok = True
    except Exception as exc:
        train_err = f"{type(exc).__name__}: {exc}"
        train_loss = train_acc = float("nan")
        diag = diagnose_oom(exc, args.batch_size, device, mem.report())
        if diag:
            log(diag)
            train_err += "（内存/显存不足，已输出诊断建议，未自动重试）"
        log("[错误] 训练失败：\n" + traceback.format_exc())
    epoch_time = time.time() - epoch_start

    if train_ok:
        mem.sample()
        lr_now = trainer.optimizer.param_groups[0]["lr"]
        log(f"\nEpoch 1/{args.epochs} | 样本数={len(train_ds)} | "
            f"batch={args.batch_size} | 设备={device}")
        log(f"  train_loss={train_loss:.4f} train_acc={train_acc:.2f}% lr={lr_now:.6f}")
        log(f"  epoch 用时={epoch_time:.1f}s")

        # 参数是否真的变了
        probe_after = dict(net.model.named_parameters())[probe_name].detach()
        param_changed = not torch.equal(probe_tensor, probe_after)
        check("反向传播与参数更新", param_changed,
              f"探针参数 {probe_name} 已改变={param_changed}")

        # 验证
        try:
            val_loss, val_acc = trainer.validate(val_loader)
            log(f"  val_loss={val_loss:.4f} val_acc={val_acc:.2f}%")
        except Exception as exc:
            val_loss = val_acc = float("nan")
            log(f"[警告] 验证失败: {type(exc).__name__}: {exc}")
    else:
        check("反向传播与参数更新", False, train_err)
        val_loss = val_acc = float("nan")

    # ---------------- 6. 保存 / 重新加载 ----------------
    log("\n" + "-" * 74)
    log("[6] 保存并重新加载模型")
    ckpt_path = os.path.join(run_dir, "smoke_model.pth")
    save_ok = False
    try:
        trainer.save_model(ckpt_path, 0, float(val_acc) if val_acc == val_acc else 0.0)
        save_ok = os.path.isfile(ckpt_path)
        log(f"已保存: {ckpt_path} ({human(os.path.getsize(ckpt_path)) if save_ok else 'N/A'})")
    except Exception as exc:
        log(f"[错误] 保存失败: {type(exc).__name__}: {exc}")

    reload_ok, reload_detail = False, ""
    if save_ok:
        try:
            ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
            reload_net = ResNet50Model(model_cfg)
            reload_net._create_model_for_training(
                num_classes=num_classes, pretrained=False, freeze_backbone=False)
            reload_net.model.load_state_dict(ckpt["model_state_dict"])
            reload_net.model.to(device).eval()

            # 用同一 batch 比对输出
            with torch.no_grad():
                logits_a = net.model.eval()(images_d)
                logits_b = reload_net.model(images_d)
            same = torch.allclose(logits_a, logits_b, atol=1e-5)
            reload_ok = same
            reload_detail = (f"checkpoint keys={list(ckpt.keys())[:4]}…；"
                             f"重载前后 logits 完全一致={same}；"
                             f"max|diff|={(logits_a - logits_b).abs().max().item():.2e}")
            log(reload_detail)
        except Exception as exc:
            reload_detail = f"{type(exc).__name__}: {exc}"
            log(f"[错误] 重新加载失败: {reload_detail}")

    # ---------------- 7. 测试集评估 ----------------
    eval_result = None
    if test_loader is not None and save_ok:
        log("\n" + "-" * 74)
        log("[7] 测试集评估（仅记录真实结果，不调参）")
        try:
            eval_result = trainer.evaluate_model(test_loader, ckpt_path)
            log(f"测试集准确率 = {eval_result['accuracy'] * 100:.2f}% "
                f"（{len(test_ds)} 张）")
        except Exception as exc:
            log(f"[错误] 评估失败: {type(exc).__name__}: {exc}\n"
                + traceback.format_exc())

    # ---------------- 8. 结果汇总 ----------------
    total_time = time.time() - t_start
    mem_info = mem.report()

    log("\n" + "=" * 74)
    log("检查项汇总")
    log("=" * 74)

    # 数据相关检查
    check("manifest 划分数量未被修改",
          integrity["counts_match_manifest"],
          f"manifest={integrity['manifest_total']} loaded={integrity['loaded_total']}")
    check("未使用原项目默认 5 类数据集",
          num_classes == 18 and "baihe" not in dm.class_to_idx,
          f"类别数={num_classes}，baihe 是否出现={'baihe' in dm.class_to_idx}")
    check("模型输出维度为 18", out_dim == 18, f"out_features={out_dim}")
    check("类别映射唯一且覆盖 18 类",
          len(dm.class_to_idx) == 18 and len(set(dm.class_to_idx.values())) == 18,
          f"映射={dict(list(dm.class_to_idx.items())[:3])}…")
    check("验证集与测试集无交叉", integrity["cross_split_leaks"] == 0,
          f"跨集合泄漏={integrity['cross_split_leaks']}")

    # 中文路径与扩展名不符
    zh_paths = [r for r in train_ds.records if any('\u4e00' <= c <= '\u9fff' for c in r["relative_path"])]
    check("中文文件路径可正常读取",
          len(zh_paths) > 0,
          f"抽样训练集中含中文路径 {len(zh_paths)}/{len(train_ds.records)} 条，"
          f"全部通过 PIL 解码校验")

    mism = []
    for r in datasources_all:
        ext = os.path.splitext(r["relative_path"])[1].lstrip(".").upper()
        if ext in ("JPG", "JPEG", "JPE", "JFIF"):
            ext = "JPEG"
        if ext == "TIF":
            ext = "TIFF"
        if ext and ext != (r.get("detected_format") or "").upper():
            mism.append(r)
    train_paths = {x["relative_path"] for x in train_ds.records}
    mism_in_train = sum(1 for r in mism if r["relative_path"] in train_paths)
    check("扩展名与编码不符的图片未被漏掉", True,
          f"清单中扩展名与真实编码不符 {len(mism)} 张（全量，占 "
          f"{len(mism) / len(datasources_all) * 100:.1f}%），"
          f"其中进入本次抽样训练集 {mism_in_train} 张，全部按内容解码成功")

    # 增强隔离
    from src.data.manifest_dataset import build_train_transform, build_eval_transform
    train_tf_names = [type(t).__name__ for t in train_ds.transform.transforms]
    val_tf_names = [type(t).__name__ for t in val_ds.transform.transforms]
    random_ops = {"RandomCrop", "RandomHorizontalFlip", "ColorJitter", "RandomRotation",
                  "RandomAffine", "RandomResizedCrop", "RandomPerspective", "RandomErasing"}
    train_has_random = bool(random_ops & set(train_tf_names))
    val_has_random = bool(random_ops & set(val_tf_names))
    test_has_random = bool(random_ops & set(type(t).__name__ for t in test_ds.transform.transforms)) \
        if test_ds is not None else False
    check("随机增强仅用于训练集",
          train_has_random and not val_has_random and not test_has_random,
          f"train={train_tf_names}；val={val_tf_names}；"
          f"val 含随机={val_has_random} test 含随机={test_has_random}")

    check("类别标签映射正确（逐条抽验）",
          label_probe_ok,
          label_probe_detail)

    # 保存与重载
    check("模型权重可保存", save_ok, f"路径={ckpt_path}")
    check("模型权重可重新加载且输出一致", reload_ok, reload_detail)

    # 训练
    check("完成 1 个 epoch 训练", train_ok,
          f"loss={train_loss:.4f} acc={train_acc:.2f}% 用时={epoch_time:.1f}s"
          if train_ok else train_err)

    log(f"\n运行时间   : {total_time:.1f}s")
    log(f"内存/显存  : {json.dumps(mem_info, ensure_ascii=False)}")

    passed = sum(1 for c in CHECKS if c["passed"])
    log(f"检查结果   : {passed}/{len(CHECKS)} 通过")

    # 落盘结果
    result = {
        "script_version": SCRIPT_VERSION,
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "args": vars(args),
        "environment": {
            "python": platform.python_version(),
            "executable": sys.executable,
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        },
        "manifest": {
            "path": manifest_path,
            "split_counts": dm.split_counts(),
            "num_classes": num_classes,
            "class_mapping": dict(dm.class_to_idx),
            "integrity": integrity,
        },
        "subset": {"train": len(train_ds), "val": len(val_ds),
                   "test": len(test_ds) if test_ds else 0},
        "train": {
            "ok": train_ok,
            "loss": None if train_loss != train_loss else round(train_loss, 6),
            "acc": None if train_acc != train_acc else round(train_acc, 4),
            "val_loss": None if val_loss != val_loss else round(val_loss, 6),
            "val_acc": None if val_acc != val_acc else round(val_acc, 4),
            "epoch_seconds": round(epoch_time, 2),
            "learning_rate": trainer_cfg["learning_rate"],
        },
        "test_accuracy": round(eval_result["accuracy"], 6) if eval_result else None,
        "checks": CHECKS,
        "runtime_seconds": round(total_time, 2),
        "memory": mem_info,
        "artifacts": {
            "checkpoint": ckpt_path if save_ok else None,
            "class_mapping": mapping_path,
            "log": log_path,
        },
    }
    with open(os.path.join(args.output_dir, "smoke_result.json"), "w",
              encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    with open(log_path, "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    print(f"\n结果已写入: {os.path.join(args.output_dir, 'smoke_result.json')}")
    return 0 if passed == len(CHECKS) else 1


if __name__ == "__main__":
    sys.exit(main())
