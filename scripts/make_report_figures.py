#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成课程设计总结报告配图（阶段七 C）

用途
----
从**已有的产物 CSV/JSON** 重绘 4 张报告配图，不重新训练、不修改原始数据集、
不触碰 artifacts/full_training 等正式成果。

生成内容（输出到 artifacts/course_design/report_figures/）
----
  fig_A_class_distribution.png   18 类样本量柱状图（原始 vs 去重后 + 划分堆叠）
  fig_B_image_size_distribution.png  图片尺寸分布（宽高散点 + 最小边直方图）
  fig_C_sample_grid.png          18 类样本示例宫格（每类 1 张，来自 train 分区）
  fig_D_model_comparison.png     模型对比四联图（Acc / Macro F1 / 参数量 / 耗时）

数据来源
--------
  artifacts/data_audit/class_summary.csv
  artifacts/data_audit/image_inventory.csv
  artifacts/data_audit/split_manifest.json
  artifacts/full_training/class_mapping.json
  artifacts/model_comparison/comparison_summary.json

安全约束
--------
  * 原始图片只读打开，不写入、不移动、不复制到项目内
  * 只新增 report_figures/ 目录与其中的 PNG，不覆盖任何既有文件
  * 若同名文件已存在，先改名为 *.bak.<时间戳> 再写新文件

用法
----
  python scripts/make_report_figures.py
  python scripts/make_report_figures.py --only A D
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

# SimHei 没有 bold 字重，matplotlib 会刷 "findfont: Failed to find font weight bold" 警告，
# 不影响出图，这里降级屏蔽以免污染日志。
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_AUDIT = PROJECT_ROOT / "artifacts" / "data_audit"
FULL_TRAINING = PROJECT_ROOT / "artifacts" / "full_training"
MODEL_COMPARISON = PROJECT_ROOT / "artifacts" / "model_comparison"
OUT_DIR = PROJECT_ROOT / "artifacts" / "course_design" / "report_figures"

# 中文字体：优先黑体，保证中文标签不出方框
_CN_CANDIDATES = ["SimHei", "Microsoft YaHei", "SimSun", "DengXian", "KaiTi"]


def setup_chinese_font() -> str:
    """挑一个系统里真实存在的中文字体并设为默认，返回字体名。"""
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = next((n for n in _CN_CANDIDATES if n in available), None)
    if chosen is None:
        print("[WARN] 未找到中文字体，图中中文可能显示为方框")
        chosen = "DejaVu Sans"
    plt.rcParams["font.sans-serif"] = [chosen, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    return chosen


def load_class_mapping() -> dict:
    """返回 {'class_to_idx': {...}, 'order': [按 index 升序的类别名]}"""
    path = FULL_TRAINING / "class_mapping.json"
    obj = json.loads(path.read_text(encoding="utf-8"))
    mapping = obj["class_to_idx"]
    order = [name for name, _ in sorted(mapping.items(), key=lambda kv: kv[1])]
    return {"class_to_idx": mapping, "order": order}


def read_class_summary() -> list[dict]:
    """读 class_summary.csv，按 class_mapping 的 index 顺序排序。"""
    path = DATA_AUDIT / "class_summary.csv"
    rows = list(csv.DictReader(path.open(encoding="utf-8-sig")))
    order = load_class_mapping()["class_to_idx"]
    rows.sort(key=lambda r: order.get(r["class_name"], 999))
    return rows


def prepare_output(name: str) -> Path:
    """若目标已存在则改名备份，返回可写路径。"""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    target = OUT_DIR / name
    if target.exists():
        stamp = time.strftime("%Y%m%d_%H%M%S")
        backup = target.with_suffix(f".bak.{stamp}.png")
        shutil.move(str(target), str(backup))
        print(f"[INFO] 已存在同名文件，备份为 {backup.name}")
    return target


# ---------------------------------------------------------------- 图 A


def fig_a_class_distribution() -> Path:
    """18 类样本量：上半为原始 vs 去重后对比，下半为 train/val/test 堆叠。"""
    rows = read_class_summary()
    names = [r["class_name"] for r in rows]
    raw = np.array([int(r["raw_scan_count"]) for r in rows])
    uniq = np.array([int(r["unique_eligible_count"]) for r in rows])
    tr = np.array([int(r["train_count"]) for r in rows])
    va = np.array([int(r["val_count"]) for r in rows])
    te = np.array([int(r["test_count"]) for r in rows])

    fig, axes = plt.subplots(2, 1, figsize=(16, 10), constrained_layout=True)
    x = np.arange(len(names))

    ax = axes[0]
    w = 0.4
    b1 = ax.bar(x - w / 2, raw, w, label="原始扫描数", color="#4C72B0")
    b2 = ax.bar(x + w / 2, uniq, w, label="去重后可用数", color="#DD8452")
    ax.set_xticks(x, names, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("图片数量（张）", fontsize=11)
    ax.set_title(
        f"18 类中药材样本量分布（原始扫描 {raw.sum():,} 张 → 去重后可用 {uniq.sum():,} 张）",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)
    for bars in (b1, b2):
        ax.bar_label(bars, fontsize=7.5, padding=1)
    ratio = raw.max() / raw.min()
    ax.annotate(
        f"类别不平衡：最多 {names[int(raw.argmax())]} {raw.max()} 张 / "
        f"最少 {names[int(raw.argmin())]} {raw.min()} 张 = {ratio:.2f} : 1",
        xy=(0.99, 0.95),
        xycoords="axes fraction",
        ha="right",
        va="top",
        fontsize=10,
        bbox=dict(boxstyle="round,pad=0.5", fc="#FFF3CD", ec="#E0A800"),
    )

    ax = axes[1]
    ax.bar(x, tr, 0.6, label=f"训练集 {tr.sum():,}", color="#55A868")
    ax.bar(x, va, 0.6, bottom=tr, label=f"验证集 {va.sum():,}", color="#C44E52")
    ax.bar(x, te, 0.6, bottom=tr + va, label=f"测试集 {te.sum():,}", color="#8172B3")
    ax.set_xticks(x, names, rotation=45, ha="right", fontsize=10)
    ax.set_ylabel("图片数量（张）", fontsize=11)
    tot = tr + va + te
    ax.set_title(
        f"固定划分结果（train {tr.sum():,} / val {va.sum():,} / "
        f"test {te.sum():,}，合计 {tot.sum():,}，按类分层，种子 42）",
        fontsize=13,
        fontweight="bold",
    )
    ax.legend(fontsize=10, loc="upper right")
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    path = prepare_output("fig_A_class_distribution.png")
    fig.savefig(path, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[OK] {path.relative_to(PROJECT_ROOT)}  ({path.stat().st_size:,} B)")
    return path


# ---------------------------------------------------------------- 图 B


def fig_b_image_size_distribution() -> Path:
    """图片尺寸分布：左宽高散点 + 右最小边直方图，标出最小边<200 的样本。"""
    path = DATA_AUDIT / "image_inventory.csv"
    widths, heights, min_edges = [], [], []
    ok_status = {"ok", "readable"}  # 本项目实测 status 字段取值均为 'ok'
    with path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("status") or "").strip().lower() not in ok_status:
                continue
            try:
                w, h = int(row["width"]), int(row["height"])
            except (TypeError, ValueError):
                continue
            widths.append(w)
            heights.append(h)
            min_edges.append(min(w, h))

    if not widths:
        raise RuntimeError("image_inventory.csv 中没有可用的尺寸记录（status 过滤后为空）")

    widths = np.array(widths)
    heights = np.array(heights)
    min_edges = np.array(min_edges)
    n_small = int((min_edges < 200).sum())
    sizes = {f"{w}×{h}" for w, h in zip(widths, heights)}

    fig, axes = plt.subplots(1, 2, figsize=(17, 7), constrained_layout=True)

    ax = axes[0]
    small = min_edges < 200
    ax.scatter(
        widths[~small], heights[~small], s=12, alpha=0.35, c="#4C72B0", label="最小边 ≥ 200px"
    )
    ax.scatter(
        widths[small],
        heights[small],
        s=42,
        alpha=0.9,
        c="#C44E52",
        marker="^",
        edgecolors="black",
        linewidths=0.4,
        label=f"最小边 < 200px（{n_small} 张）",
    )
    lim = max(widths.max(), heights.max()) * 1.05
    ax.plot([0, lim], [0, lim], "k--", lw=1, alpha=0.6, label="宽 = 高（正方形）")
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.set_xlabel("图片宽度（像素）", fontsize=11)
    ax.set_ylabel("图片高度（像素）", fontsize=11)
    ax.set_title(
        f"宽高分布（{len(widths):,} 张，共 {len(sizes):,} 种尺寸组合）",
        fontsize=12,
        fontweight="bold",
    )
    ax.legend(fontsize=9, loc="lower right")
    ax.grid(alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    ax = axes[1]
    bins = np.arange(0, min(min_edges.max() + 100, 4200), 100)
    ax.hist(min_edges, bins=bins, color="#55A868", edgecolor="white", linewidth=0.6)
    ax.axvline(200, color="#C44E52", linestyle="--", lw=1.8)
    ax.annotate(
        f"阈值 200px 以下 {n_small} 张\n（占比 {n_small / len(min_edges) * 100:.2f}%）",
        xy=(200, ax.get_ylim()[1] * 0.75),
        xytext=(200 + min_edges.max() * 0.18, ax.get_ylim()[1] * 0.78),
        fontsize=10,
        arrowprops=dict(arrowstyle="->", color="#C44E52", lw=1.4),
        bbox=dict(boxstyle="round,pad=0.45", fc="#F8D7DA", ec="#C44E52"),
    )
    ax.set_xlabel("最小边长度（像素）", fontsize=11)
    ax.set_ylabel("图片数量（张）", fontsize=11)
    ax.set_title(
        f"最小边长度分布（中位数 {int(np.median(min_edges))}px，"
        f"最小 {min_edges.min()}px，最大 {min_edges.max()}px）",
        fontsize=12,
        fontweight="bold",
    )
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_axisbelow(True)

    path_out = prepare_output("fig_B_image_size_distribution.png")
    fig.savefig(path_out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[OK] {path_out.relative_to(PROJECT_ROOT)}  ({path_out.stat().st_size:,} B)")
    return path_out


# ---------------------------------------------------------------- 图 C


def fig_c_sample_grid(per_class: int = 1, prefer_split: str = "train") -> Path:
    """18 类样本宫格：每类取 1 张（优先 train 分区、优先非近似重复簇代表图）。"""
    mapping = load_class_mapping()
    order = mapping["order"]

    manifest = json.loads((DATA_AUDIT / "split_manifest.json").read_text(encoding="utf-8"))
    records = manifest["records"]

    # 每类候选：优先 非近似重复簇 + train 分区，其次放宽
    picked: dict[str, list[dict]] = {name: [] for name in order}
    for rec in records:
        cname = rec.get("class_name")
        if cname not in picked:
            continue
        picked[cname].append(rec)

    chosen: list[tuple[str, Path]] = []
    for name in order:
        cands = picked[name]
        tiers = [
            [r for r in cands if r["split"] == prefer_split and not r.get("near_dup_cluster_id")],
            [r for r in cands if r["split"] == prefer_split],
            [r for r in cands if not r.get("near_dup_cluster_id")],
            cands,
        ]
        bucket = next((t for t in tiers if t), [])
        for rec in bucket[:per_class]:
            p = Path(rec["absolute_path"])
            if p.is_file():
                chosen.append((name, p))

    if not chosen:
        raise RuntimeError("没有可用样本图，请检查 split_manifest.json 的 absolute_path")

    cols = 6
    rows = (len(chosen) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3.1, rows * 3.35), constrained_layout=True)
    axes = np.atleast_1d(axes).ravel()

    for ax in axes:
        ax.axis("off")

    for ax, (name, path) in zip(axes, chosen):
        try:
            with Image.open(path) as im:
                im = im.convert("RGB")
                w, h = im.size
                ax.imshow(im)
        except Exception as exc:  # noqa: BLE001
            ax.text(0.5, 0.5, f"读取失败\n{exc}", ha="center", va="center", fontsize=8)
            ax.set_title(name, fontsize=13, fontweight="bold")
            ax.axis("off")
            continue
        ax.set_title(f"{name}", fontsize=13, fontweight="bold", color="#1F4E79")
        ax.axis("off")
        ax.text(
            0.5,
            -0.06,
            f"{w}×{h}",
            transform=ax.transAxes,
            ha="center",
            va="top",
            fontsize=9,
            color="#555555",
        )

    fig.suptitle(
        f"18 类中药材样本示例（每类 {per_class} 张，"
        f"取自固定划分的 {prefer_split} 分区，未做任何美化）",
        fontsize=15,
        fontweight="bold",
    )

    path_out = prepare_output("fig_C_sample_grid.png")
    fig.savefig(path_out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[OK] {path_out.relative_to(PROJECT_ROOT)}  ({path_out.stat().st_size:,} B)")
    print(f"     已选用 {len(chosen)} 张真实样本（原始图片只读，未修改）")
    return path_out


# ---------------------------------------------------------------- 图 D


def fig_d_model_comparison() -> Path:
    """ResNet18 vs ResNet50 四联对比图。"""
    obj = json.loads((MODEL_COMPARISON / "comparison_summary.json").read_text(encoding="utf-8"))
    models = obj["models"]
    labels = ["ResNet18", "ResNet50"]
    keys = ["resnet18", "resnet50"]
    colors = ["#4C72B0", "#C44E52"]

    acc = [models[k]["metrics_exp_val"]["accuracy"] * 100 for k in keys]
    f1 = [models[k]["metrics_exp_val"]["macro_f1"] * 100 for k in keys]
    params = [models[k]["params_total"] / 1e6 for k in keys]
    times = [models[k]["train_seconds"] for k in keys]
    trainable = [models[k]["params_trainable"] for k in keys]
    gpu = [models[k]["gpu_peak_mb"] for k in keys]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), constrained_layout=True)

    def bar_pair(ax, values, title, ylabel, fmt, note=None):
        bars = ax.bar(labels, values, color=colors, width=0.55)
        ax.bar_label(bars, fmt=fmt, fontsize=12, fontweight="bold", padding=3)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=11)
        ax.grid(axis="y", alpha=0.3, linestyle="--")
        ax.set_axisbelow(True)
        if note:
            ax.annotate(
                note,
                xy=(0.5, 0.06),
                xycoords="axes fraction",
                ha="center",
                fontsize=10,
                bbox=dict(boxstyle="round,pad=0.45", fc="#FFF3CD", ec="#E0A800"),
            )
        return bars

    ax = axes[0][0]
    bar_pair(
        ax,
        acc,
        "实验验证集准确率（Accuracy）",
        "Accuracy (%)",
        "%.2f%%",
        note=f"差值 +{acc[1] - acc[0]:.2f} pp",
    )
    ax.set_ylim(0, 108)

    ax = axes[0][1]
    bar_pair(
        ax,
        f1,
        "实验验证集宏平均 F1（Macro F1）",
        "Macro F1 (%)",
        "%.2f%%",
        note=f"差值 +{f1[1] - f1[0]:.2f} pp",
    )
    ax.set_ylim(0, 108)

    ax = axes[1][0]
    bars = bar_pair(
        ax,
        params,
        "总参数量（Total Parameters）",
        "参数量（百万）",
        "%.2f M",
        note=f"ResNet50 是 ResNet18 的 {params[1] / params[0]:.2f} 倍",
    )
    ax.set_ylim(0, max(params) * 1.18)
    for i, b in enumerate(bars):
        ax.text(
            b.get_x() + b.get_width() / 2,
            b.get_height() * 0.5,
            f"可训练\n{trainable[i]:,}",
            ha="center",
            va="center",
            fontsize=9,
            color="white",
            fontweight="bold",
        )

    ax = axes[1][1]
    bar_pair(
        ax,
        times,
        "训练耗时（3 epoch / 2,160 张）",
        "耗时（秒）",
        "%.2f s",
        note=f"显存峰值：R18 {gpu[0]:.1f} MB / R50 {gpu[1]:.1f} MB",
    )
    ax.set_ylim(0, max(times) * 1.18)

    fig.suptitle(
        "轻量模型对比实验：ResNet18 vs ResNet50\n"
        "（实验集取自正式 train 分区内部，每类 120 训练 + 30 验证 = 2,160 / 540 张；"
        "正式 val/test 全程未参与）",
        fontsize=13,
        fontweight="bold",
    )

    path_out = prepare_output("fig_D_model_comparison.png")
    fig.savefig(path_out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[OK] {path_out.relative_to(PROJECT_ROOT)}  ({path_out.stat().st_size:,} B)")
    return path_out


# ---------------------------------------------------------------- 图 E


def fig_e_function_structure() -> Path:
    """功能结构图：界面层 — 业务层 — 模型层 — 数据层。

    纯结构示意图，不含任何实验数据；模块名与文件路径取自项目实际结构。
    """
    layers = [
        ("界面层", "#4C72B0", [
            ("主窗口  main_window.py",
             "图片选择与预览 · 发起识别\n类别与置信度展示 · 18 类概率分布\n"
             "训练曲线/混淆矩阵入口 · 状态栏"),
            ("历史面板  history_panel.py",
             "搜索框与刷新按钮\n记录表格（时间/文件名/类别/置信度/状态）\n双击记录回显"),
        ]),
        ("业务层", "#55A868", [
            ("统一预测器  predictor.py",
             "predict(image_path)\nget_prediction_history(limit)\n界面只依赖此接口"),
            ("历史存储  history_store.py",
             "建表 / 写入 / 查询 / 搜索 / 取详情\n全参数化 SQL，LIKE 通配符转义"),
        ]),
        ("模型层", "#C44E52", [
            ("模型工厂  model_factory.py",
             "按配置 enabled 开关注册模型\n不再无条件导入全部模型"),
            ("ResNet50 模型  model.py",
             "三重校验（结构/输出维度/映射顺序）\n预处理构建 · 前向推理 · 记录 model_version"),
        ]),
        ("数据层", "#8172B2", [
            ("原始图片（只读）", "18 类 5,366 张\n治理阶段零改动"),
            ("split_manifest.json", "5,313 条记录\n指纹 ff242b80…"),
            ("class_mapping.json", "18 类名 → 序号\n与 checkpoint 内嵌映射一致"),
            ("history.db", "prediction_history 表\n12 字段 + 2 索引"),
        ]),
    ]

    fig, ax = plt.subplots(figsize=(15, 9.6), constrained_layout=True)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    band_h, gap, top = 20.0, 5.0, 96.0
    for i, (name, color, boxes) in enumerate(layers):
        y_top = top - i * (band_h + gap)
        y_bot = y_top - band_h

        ax.add_patch(mpatches.FancyBboxPatch(
            (1.5, y_bot), 11.0, band_h,
            boxstyle="round,pad=0.35,rounding_size=0.8",
            linewidth=1.6, edgecolor=color, facecolor=color, alpha=0.93))
        ax.text(7.0, (y_top + y_bot) / 2, name, ha="center", va="center",
                fontsize=15, color="white", fontweight="bold")

        n = len(boxes)
        x0, right = 15.0, 98.0
        bw = (right - x0 - (n - 1) * 1.6) / n
        for j, (title, detail) in enumerate(boxes):
            bx = x0 + j * (bw + 1.6)
            ax.add_patch(mpatches.FancyBboxPatch(
                (bx, y_bot + 0.9), bw, band_h - 1.8,
                boxstyle="round,pad=0.3,rounding_size=0.7",
                linewidth=1.3, edgecolor=color, facecolor="white"))
            ax.text(bx + bw / 2, y_top - 5.6, title, ha="center", va="center",
                    fontsize=11.0, color="#1a1a1a", fontweight="bold")
            ax.text(bx + bw / 2, y_bot + 6.0, detail, ha="center", va="center",
                    fontsize=9.4, color="#333333", linespacing=1.5)

    # 左侧单条方向标注：各层内部模块数不同（2/2/2/4），逐层画多条箭头会产生
    # 无意义的“模块 A → 模块 B”对应关系，故只用一条统一的依赖方向标注。
    y_first_top = top
    y_last_bot = top - (len(layers) - 1) * (band_h + gap) - band_h
    ax.annotate(
        "", xy=(0.55, y_last_bot + 0.5), xytext=(0.55, y_first_top - 0.5),
        arrowprops=dict(arrowstyle="-|>", color="#999999", lw=3.0,
                        shrinkA=0, shrinkB=0))
    ax.text(-1.6, (y_first_top + y_last_bot) / 2, "上层只依赖下层接口，不直接访问下层实现",
            rotation=90, ha="center", va="center", fontsize=10.0, color="#666666")

    fig.suptitle("系统功能结构：界面层 — 业务层 — 模型层 — 数据层",
                 fontsize=14, fontweight="bold")

    path_out = prepare_output("fig_E_function_structure.png")
    fig.savefig(path_out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[OK] {path_out.relative_to(PROJECT_ROOT)}  ({path_out.stat().st_size:,} B)")
    return path_out


# ---------------------------------------------------------------- 图 F


def fig_f_business_flow() -> Path:
    """业务流程图：左侧离线训练流程，右侧在线识别流程。

    流程节点取自项目实际脚本的执行顺序，非示意性虚构。
    """
    left = [
        ("① 全量扫描原始图片",
         "逐张校验可读性 · 记录真实编码格式/像素尺寸/颜色模式 · 计算 SHA-256"),
        ("② 重复与近似重复检测",
         "SHA-256 归并完全重复（53 组）· dHash 汉明距离 ≤ 6 聚出近似重复簇（309 簇）"),
        ("③ 固定划分并落盘",
         "按类分层，以近似重复簇为最小分配单位 · train/val/test = 3,820 / 427 / 1,066 · "
         "计算并记录划分指纹"),
        ("④ 构建数据集与加载器",
         "训练端：Resize(256)→RandomCrop(224)→水平翻转→ColorJitter\n"
         "验证端：Resize(256)→CenterCrop(224)，完全确定性"),
        ("⑤ 两阶段迁移训练",
         "阶段A 解冻 layer4+分类头 lr=1e-3；阶段B 解冻 layer3+layer4 lr=1e-4\n"
         "加权交叉熵 w=N/(K·n_c) · 余弦退火 · 早停（连续 3 轮无提升）"),
        ("⑥ 校验后评估测试集（仅一次）",
         "把最佳 checkpoint 载回主模型 → 一致性校验 → 输出 Accuracy / Macro F1 / 混淆矩阵 / 误分类清单"),
    ]
    right = [
        ("① 启动与模型实例化",
         "读取 config/models_config.yaml · 工厂只注册 enabled=true 的模型（本项目仅 ResNet50）"),
        ("② 加载权重并执行三重校验",
         "必须含 model_state_dict · 分类头输出维度 == 配置类别数 · "
         "checkpoint 内嵌映射顺序 == 配置顺序"),
        ("③ 选择图片与预览",
         "按 JPG/JPEG/PNG/BMP/TIFF 过滤 · 校验存在性与 10 MB 上限 · 等比缩放居中显示"),
        ("④ 后台线程推理",
         "Resize(256)→CenterCrop(224)→ToTensor→ImageNet 归一化 → 前向计算\n"
         "推理在 QThread 中执行，主线程保持可响应"),
        ("⑤ 展示识别结果",
         "中文类别名 + 置信度 + 18 类概率降序列表\n"
         "同时标注“固定测试集 Accuracy 94.84%”，与单张置信度区分"),
        ("⑥ 落库与刷新历史",
         "写入 prediction_history（含模型版本与耗时）· 刷新历史面板\n"
         "失败操作同样记录为 failed 并保存错误原因"),
    ]

    fig = plt.figure(figsize=(16.4, 10.6), constrained_layout=True)
    gs = fig.add_gridspec(2, 2, height_ratios=[1.0, 0.055])
    ax_left = fig.add_subplot(gs[0, 0])
    ax_right = fig.add_subplot(gs[0, 1])
    ax_note = fig.add_subplot(gs[1, :])

    def stack(ax, steps, color, heading):
        ax.set_xlim(0, 100)
        ax.set_ylim(0, 100)
        ax.axis("off")
        height, gapp, top_y = 11.8, 4.2, 97.0
        for i, (title, detail) in enumerate(steps):
            y_top = top_y - i * (height + gapp)
            y_bot = y_top - height
            ax.add_patch(mpatches.FancyBboxPatch(
                (3, y_bot), 94, height,
                boxstyle="round,pad=0.3,rounding_size=0.8",
                linewidth=1.5, edgecolor=color, facecolor="#F7F9FC"))
            ax.text(50, y_top - 3.9, title, ha="center", va="center",
                    fontsize=11.2, fontweight="bold", color=color)
            ax.text(50, y_bot + 3.6, detail, ha="center", va="center",
                    fontsize=9.1, color="#333333", linespacing=1.45)
            if i < len(steps) - 1:
                ax.annotate("", xy=(50, y_bot - gapp + 0.7), xytext=(50, y_bot - 0.4),
                            arrowprops=dict(arrowstyle="-|>", color=color, lw=1.9))
        ax.set_title(heading, fontsize=13, fontweight="bold", pad=12)

    stack(ax_left, left, "#C44E52", "离线训练流程（scripts/ 下的数据治理与训练脚本）")
    stack(ax_right, right, "#4C72B0", "在线识别流程（PySide6 界面 + 统一预测器）")

    ax_note.set_xlim(0, 100)
    ax_note.set_ylim(0, 1)
    ax_note.axis("off")
    ax_note.add_patch(mpatches.FancyBboxPatch(
        (2, 0.05), 96, 0.9,
        boxstyle="round,pad=0.02,rounding_size=0.15",
        linewidth=1.2, edgecolor="#E0A800", facecolor="#FFF3CD",
        transform=ax_note.transData))
    ax_note.text(
        50, 0.5,
        "两条流程的交汇点：最佳 checkpoint（内嵌类别映射）与 class_mapping.json —— "
        "在线识别加载时做三方一致性校验，任一不一致即拒绝加载并禁用识别",
        ha="center", va="center", fontsize=10.5, color="#5c4700")

    fig.suptitle("业务流程设计：离线训练流程与在线识别流程", fontsize=14, fontweight="bold")

    path_out = prepare_output("fig_F_business_flow.png")
    fig.savefig(path_out, dpi=150, facecolor="white")
    plt.close(fig)
    print(f"[OK] {path_out.relative_to(PROJECT_ROOT)}  ({path_out.stat().st_size:,} B)")
    return path_out


# ---------------------------------------------------------------- main


def main() -> int:
    parser = argparse.ArgumentParser(description="生成课程设计总结报告配图")
    parser.add_argument(
        "--only",
        nargs="+",
        choices=["A", "B", "C", "D", "E", "F"],
        help="只生成指定图（默认全部）",
    )
    parser.add_argument(
        "--per-class",
        type=int,
        default=1,
        help="图 C 每类取几张（默认 1）",
    )
    args = parser.parse_args()

    font = setup_chinese_font()
    print(f"[INFO] 中文字体：{font}")
    print(f"[INFO] 输出目录：{OUT_DIR}")
    print()

    todo = args.only or ["A", "B", "C", "D", "E", "F"]
    made: list[Path] = []

    if "A" in todo:
        made.append(fig_a_class_distribution())
    if "B" in todo:
        made.append(fig_b_image_size_distribution())
    if "C" in todo:
        made.append(fig_c_sample_grid(per_class=args.per_class))
    if "D" in todo:
        made.append(fig_d_model_comparison())
    if "E" in todo:
        made.append(fig_e_function_structure())
    if "F" in todo:
        made.append(fig_f_business_flow())

    manifest = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "script": "scripts/make_report_figures.py",
        "purpose": "课程设计总结报告配图（阶段七 C）",
        "note": "全部由已有 CSV/JSON 重绘；未重新训练、未修改原始数据集、未触碰正式成果",
        "font": font,
        "figures": [
            {
                "file": p.name,
                "bytes": p.stat().st_size,
                "sha256_prefix": __import__("hashlib").sha256(p.read_bytes()).hexdigest()[:16],
            }
            for p in made
        ],
    }
    mf = OUT_DIR / "figures_manifest.json"
    mf.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print(f"[DONE] 生成 {len(made)} 张图，清单：{mf.relative_to(PROJECT_ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
