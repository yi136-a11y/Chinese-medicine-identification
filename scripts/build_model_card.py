# -*- coding: utf-8 -*-
"""
根据正式训练与评估产物自动生成 MODEL_CARD.md（模型说明卡）。

读取（全部来自真实训练输出，不硬编码指标）：
    artifacts/data_audit/summary.json
    artifacts/full_training/config.json
    artifacts/full_training/training_summary.json
    artifacts/full_training/evaluation/test_metrics.json
    artifacts/full_training/evaluation/classification_report.csv

用法：
    python scripts/build_model_card.py
"""

from __future__ import annotations

import csv
import json
import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _read_json(rel_path: str) -> dict:
    p = os.path.join(PROJECT_ROOT, rel_path)
    if not os.path.isfile(p):
        raise FileNotFoundError(f"缺少产物文件：{rel_path}（请先完成数据准备与正式训练）")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    data_summary = _read_json("artifacts/data_audit/summary.json")
    cfg = _read_json("artifacts/full_training/config.json")
    summary = _read_json("artifacts/full_training/training_summary.json")
    metrics = _read_json("artifacts/full_training/evaluation/test_metrics.json")

    classes = list(cfg["data"]["class_mapping"].keys())
    split = cfg["data"]["split_counts"]
    ov = metrics["overall"]

    cls_rows = []
    report_csv = os.path.join(PROJECT_ROOT, "artifacts", "full_training", "evaluation", "classification_report.csv")
    with open(report_csv, "r", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["class"] in classes:
                cls_rows.append(row)

    lines = [
        "# MODEL CARD — 中药材图像分类 ResNet50（18 类）",
        "",
        "## 1. 模型概览",
        "",
        "- **任务**：18 类常见中药材图像分类（单标签多分类）",
        "- **架构**：ResNet50（ImageNet IMAGENET1K_V1 预训练主干）+ Dropout(0.5) → Linear(2048,512) → ReLU → Dropout(0.3) → Linear(512,18)",
        f"- **运行环境**：Python {cfg.get('python')} · PyTorch {cfg.get('torch')} · {cfg.get('gpu') or 'CPU'}",
        "- **预训练权重**：`resnet50-0676ba61.pth`（官方 SHA-256 校验）",
        f"- **权重文件**：`best_model.pth`（训练完整 checkpoint SHA-256 `{metrics['checkpoint_sha256']}`）",
        "- **Release 分发包说明**：GitHub Releases 提供去除优化器状态的精简推理包（模型参数与上述 checkpoint 完全一致），按 <20MB 分片打包分发",
        "",
        "## 2. 数据治理与划分",
        "",
        f"- **扫描原始图片**：{data_summary['totals']['scanned_image_files']} 张，最终进入划分 **{data_summary['split']['total']}** 张",
        f"- **固定划分**：train {split['train']} / val {split['val']} / test {split['test']}",
        f"- **划分指纹（SHA-256）**：`{cfg['data']['manifest_fingerprint']}`",
        "- **防数据泄漏**：精确重复（SHA-256）去冗余、跨类别冲突排除；dHash 近似重复簇作为最小划分单位（同簇必在同一集合）",
        "- **测试集纪律**：训练阶段测试集评估次数为 0，仅在验证集选出最佳 checkpoint 后评估一次",
        "",
        "## 3. 训练策略",
        "",
        "- 阶段 A：冻结主干（conv1~layer3），训练 `layer4 + fc`，lr=1e-3，Cosine 退火",
        "- 阶段 B：解冻 `layer3 + layer4 + fc` 低学习率微调，lr=1e-4，patience=3 早停",
        f"- 损失函数：加权交叉熵（`w_c = N / (K * n_c)`，类别权重启用={cfg['class_weights']['enabled']}）",
        f"- 实际训练 {summary['total_epochs_run']} 个 epoch，用时约 {summary['training_minutes']} 分钟，最佳验证准确率 **{summary['best_val_acc']:.2f}%**（epoch {summary['best_epoch']}）",
        "",
        "## 4. 固定测试集结果（1,066 张）",
        "",
        "| 指标 | 数值 |",
        "|---|---|",
        f"| Overall Accuracy | **{ov['accuracy']*100:.2f}%** |",
        f"| Macro Precision | {ov['macro_precision']*100:.2f}% |",
        f"| Macro Recall | {ov['macro_recall']*100:.2f}% |",
        f"| Macro F1 | **{ov['macro_f1']*100:.2f}%** |",
        f"| Weighted F1 | {ov['weighted_f1']*100:.2f}% |",
        f"| 测试损失（未加权 CE） | {ov['test_loss_unweighted_ce']:.4f} |",
        "",
        "### 4.1 混淆矩阵与曲线",
        "",
        "- 训练曲线：[docs/images/train_curves.png](./docs/images/train_curves.png)",
        "- 混淆矩阵：[docs/images/confusion_matrix.png](./docs/images/confusion_matrix.png)",
        "",
        "### 4.2 逐类 Precision / Recall / F1",
        "",
        "| 类别 | Precision | Recall | F1 | 样本数 |",
        "|---|---|---|---|---|",
    ]
    for r in cls_rows:
        lines.append(
            f"| {r['class']} | {float(r['precision']):.4f} | {float(r['recall']):.4f} | "
            f"{float(r['f1-score']):.4f} | {int(float(r['support']))} |"
        )

    lines += [
        "",
        "## 5. 类别与标签顺序",
        "",
        "标签顺序由 `config/models_config.yaml`、`class_mapping.json` 与 checkpoint 内嵌 `config.class_mapping` 三方一致性校验保证：",
        "",
        "```text",
        ", ".join(classes),
        "```",
        "",
        "## 6. 局限性与使用边界",
        "",
        "- 本模型基于特定来源的 18 类图片训练，**仅供学习与演示，不构成医疗诊断、处方或用药建议**；",
        "- 相似形态切片类药材（如部分根类、果皮类）仍存在误分类，需结合外观以外的鉴别手段；",
        "- 非上述 18 类的药材输入模型时仍会强行给出 18 类中置信度最高的结果（闭集分类假设），生产环境需额外增加 OOD / 未知类拒识策略。",
        "",
    ]

    out = os.path.join(PROJECT_ROOT, "MODEL_CARD.md")
    with open(out, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"MODEL_CARD.md 已生成: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
