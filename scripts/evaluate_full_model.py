# -*- coding: utf-8 -*-
"""从已保存的最佳 checkpoint 出发，做测试前完整性检查并执行唯一一次正式测试评估。

为什么单独成脚本：
正式训练脚本 train_full_manifest.py 在"测试前完整性检查"中正确拦下了一个缺陷
（评估时用的是最后一个 epoch 的模型，而不是验证集选出的最佳 checkpoint）。
训练本身已完整结束且产物已落盘，重新训练没有必要，因此这里直接从
artifacts/full_training/best_model.pth 恢复，重新做检查与评估。

本脚本不训练、不改任何权重，只做只读加载与评估。
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import sys
import time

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

import src.core  # noqa: F401
from src.data.manifest_dataset import ManifestDataModule, build_eval_transform
from src.models.resnet50.model import ResNet50Model
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score,
                             precision_score, recall_score)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def evaluate_split(model, loader, device, criterion):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    preds_all, labels_all, probs_all = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            logits = model(images)
            loss = criterion(logits, labels)
            total_loss += loss.item() * labels.size(0)
            probs = torch.softmax(logits, dim=1)
            preds = probs.argmax(1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
            preds_all.extend(preds.cpu().tolist())
            labels_all.extend(labels.cpu().tolist())
            probs_all.extend(probs.cpu().tolist())
    return {"loss": total_loss / max(total, 1),
            "acc": 100.0 * correct / max(total, 1),
            "preds": preds_all, "labels": labels_all,
            "probs": probs_all, "n": total}


def main():
    out_dir = os.path.join(PROJECT_ROOT, "artifacts", "full_training")
    eval_dir = os.path.join(out_dir, "evaluation")
    os.makedirs(eval_dir, exist_ok=True)

    log_lines = []

    def log(m=""):
        print(m, flush=True)
        log_lines.append(str(m))

    cfg_path = os.path.join(out_dir, "config.json")
    ckpt_path = os.path.join(out_dir, "best_model.pth")
    mapping_path = os.path.join(out_dir, "class_mapping.json")

    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)

    log("=" * 78)
    log("正式测试评估（从已保存的最佳 checkpoint 恢复）")
    log("=" * 78)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"设备   : {device}")
    log(f"checkpoint: {ckpt_path}")
    log(f"大小   : {os.path.getsize(ckpt_path)} 字节")
    sha = sha256_of(ckpt_path)
    log(f"SHA-256: {sha}")
    expected_sha = cfg["data"]["manifest_fingerprint"]
    log(f"manifest 指纹: {expected_sha}")
    log(f"最佳 epoch: {cfg['best']['epoch']}（{cfg['best']['stage']}）")
    log(f"最佳 val_acc: {cfg['best']['acc']:.2f}%")

    # ---- 数据 ----
    log("\n[1] 加载 manifest")
    dm = ManifestDataModule(cfg["data"]["manifest"], batch_size=cfg["batch_size"],
                            num_workers=0, input_size=224,
                            mapping_path=mapping_path, validate_on_init=True)
    integrity = dm.verify_integrity()
    counts = dm.split_counts()
    log(f"    manifest 计数: {dm.metadata['split_counts']}")
    log(f"    加载计数    : {counts}")
    log(f"    指纹一致    : {dm.metadata['split_fingerprint_sha256'] == expected_sha}")
    log(f"    跨集合泄漏  : {integrity['cross_split_leaks']}")
    log(f"    类别数      : {len(dm.class_to_idx)}")

    _, val_loader, test_loader = dm.build_loaders(with_test=True, seed=cfg["data"]["seed"])

    # ---- 模型 ----
    log("\n[2] 构建模型并载入最佳权重")
    classes = [dm.idx_to_class[i] for i in range(len(dm.class_to_idx))]
    mcfg = {"name": "ResNet50", "model_file": "", "input_size": [224, 224],
            "classes": classes, "classes_zh": classes}

    net = ResNet50Model(mcfg)
    net._create_model_for_training(num_classes=18, pretrained=False,
                                   freeze_backbone=False)
    net.model = net.model.to(device)

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    net.model.load_state_dict(ckpt["model_state_dict"])
    net.model.eval()
    log(f"    checkpoint epoch: {ckpt.get('epoch')}")
    log(f"    checkpoint val_acc: {ckpt.get('accuracy')}")
    log(f"    checkpoint 内类别映射与当前一致: "
        f"{ckpt.get('class_mapping') == dict(dm.class_to_idx)}")

    # 独立再建一个实例做重载一致性对比
    reload_net = ResNet50Model(mcfg)
    reload_net._create_model_for_training(num_classes=18, pretrained=False,
                                          freeze_backbone=False)
    reload_net.model.load_state_dict(ckpt["model_state_dict"])
    reload_net.model = reload_net.model.to(device).eval()

    # ---- 测试前完整性检查 ----
    log("\n[3] 测试前完整性检查")
    checks = []

    def ck(name, ok, detail=""):
        checks.append({"item": name, "passed": bool(ok), "detail": detail})
        log(f"    [{'PASS' if ok else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))

    ck("模型输出维度为 18", net.model.fc[-1].out_features == 18,
       f"out_features={net.model.fc[-1].out_features}")
    ck("类别映射唯一无重复",
       len(dm.class_to_idx) == 18 and len(set(dm.class_to_idx.values())) == 18,
       f"{len(dm.class_to_idx)} 类，索引 0..17")
    ck("类别索引顺序与阶段三/四一致",
       [dm.idx_to_class[i] for i in range(18)] ==
       ["九层塔", "人参", "冬虫夏草", "干枸杞", "当归", "无花果", "柿蒂", "槐花",
        "灵芝", "罗汉果", "艾叶", "芦荟", "苍耳子", "车前草", "金钱草", "金银花",
        "陈皮", "黄芪"],
       "前3=" + str([dm.idx_to_class[i] for i in range(3)]))
    ck("manifest 计数与训练一致", counts == {"train": 3820, "val": 427, "test": 1066},
       f"{counts}")
    ck("三集合无交叉", integrity["cross_split_leaks"] == 0,
       f"泄漏={integrity['cross_split_leaks']}")

    probe_loader = DataLoader(dm.build_datasets(with_test=False)["val"],
                              batch_size=8, shuffle=False, num_workers=0)
    xb, yb = next(iter(probe_loader))
    xb = xb.to(device)
    with torch.no_grad():
        la = net.model(xb)
        lb = reload_net.model(xb)
    same = torch.allclose(la, lb, atol=1e-5)
    ck("最佳 checkpoint 可重载且 logits 一致", same,
       f"max|diff|={(la - lb).abs().max().item():.2e}，形状={tuple(lb.shape)}")

    ev = build_eval_transform(224)
    ev_names = [type(t).__name__ for t in ev.transforms]
    inf_names = [type(t).__name__ for t in net.transform.transforms]
    ck("训练/推理确定性预处理一致", ev_names == inf_names,
       f"eval={ev_names} infer={inf_names}")

    ck("评估时模型处于 eval 模式", not net.model.training, f"training={net.model.training}")

    # 测试集记录顺序与 loader 顺序一致（shuffle=False）
    test_records = dm._by_split["test"]
    ck("测试集记录数与 loader 样本数一致",
       len(test_records) == len(test_loader.dataset),
       f"{len(test_records)} vs {len(test_loader.dataset)}")

    ck("测试集未用于训练或选模", cfg.get("test_set_evaluations", 0) == 0,
       f"训练期间测试集评估次数={cfg.get('test_set_evaluations', 0)}")

    all_passed = all(c["passed"] for c in checks)
    with open(os.path.join(out_dir, "pre_test_checks.json"), "w", encoding="utf-8") as f:
        json.dump({"checks": checks, "all_passed": all_passed,
                   "checked_at": time.strftime("%Y-%m-%d %H:%M:%S")},
                  f, ensure_ascii=False, indent=2)

    if not all_passed:
        log("\n[FATAL] 检查未通过，不生成测试结果")
        return 3

    log("    全部通过 → 执行唯一一次正式测试评估")

    # ---- 测试评估 ----
    log("\n[4] 固定测试集正式评估（1,066 张，仅此一次）")
    plain_ce = nn.CrossEntropyLoss()
    t0 = time.time()
    test_out = evaluate_split(net.model, test_loader, device, plain_ce)
    eval_seconds = time.time() - t0

    y_true = np.array(test_out["labels"])
    y_pred = np.array(test_out["preds"])
    labels_idx = list(range(18))
    names = [dm.idx_to_class[i] for i in labels_idx]

    acc = accuracy_score(y_true, y_pred)
    macro_p = precision_score(y_true, y_pred, average="macro", zero_division=0)
    macro_r = recall_score(y_true, y_pred, average="macro", zero_division=0)
    macro_f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
    weighted_f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    report_dict = classification_report(y_true, y_pred, labels=labels_idx,
                                        target_names=names, output_dict=True,
                                        zero_division=0)
    report_text = classification_report(y_true, y_pred, labels=labels_idx,
                                        target_names=names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=labels_idx)

    log(f"    测试样本    : {test_out['n']}")
    log(f"    Overall Acc : {acc*100:.2f}%")
    log(f"    Macro P/R/F1: {macro_p:.4f} / {macro_r:.4f} / {macro_f1:.4f}")
    log(f"    Weighted F1 : {weighted_f1:.4f}")
    log(f"    测试损失    : {test_out['loss']:.4f}")
    log(f"    评估用时    : {eval_seconds:.1f}s")

    # CSV 报告
    with open(os.path.join(eval_dir, "classification_report.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["class", "precision", "recall", "f1-score", "support"])
        for nm in names:
            r = report_dict[nm]
            w.writerow([nm, f"{r['precision']:.6f}", f"{r['recall']:.6f}",
                        f"{r['f1-score']:.6f}", int(r["support"])])
        for key, lab in (("macro avg", "macro_avg"), ("weighted avg", "weighted_avg")):
            r = report_dict[key]
            w.writerow([lab, f"{r['precision']:.6f}", f"{r['recall']:.6f}",
                        f"{r['f1-score']:.6f}", int(r["support"])])
        w.writerow(["accuracy", "", "", f"{acc:.6f}", int(test_out["n"])])

    with open(os.path.join(eval_dir, "classification_report.json"), "w",
              encoding="utf-8") as f:
        json.dump(report_dict, f, ensure_ascii=False, indent=2)
    with open(os.path.join(eval_dir, "classification_report.txt"), "w",
              encoding="utf-8") as f:
        f.write(report_text)

    with open(os.path.join(eval_dir, "confusion_matrix.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["真实\\预测"] + names)
        for i, nm in enumerate(names):
            w.writerow([nm] + [int(v) for v in cm[i]])

    import seaborn as sns
    plt.figure(figsize=(13, 11))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=names, yticklabels=names, cbar_kws={"label": "样本数"})
    plt.title(f"ResNet50 混淆矩阵（测试集 {test_out['n']} 张，Acc={acc*100:.2f}%）")
    plt.xlabel("预测类别"); plt.ylabel("真实类别")
    plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(os.path.join(eval_dir, "confusion_matrix.png"), dpi=150)
    plt.close()
    log("    confusion_matrix.png 已保存")

    # 误分类清单
    mis = []
    for i, (t, p) in enumerate(zip(y_true, y_pred)):
        if t != p:
            rec = test_records[i]
            mis.append({
                "relative_path": rec["relative_path"],
                "true_class": dm.idx_to_class[int(t)],
                "pred_class": dm.idx_to_class[int(p)],
                "true_idx": int(t), "pred_idx": int(p),
                "confidence": round(float(test_out["probs"][i][int(p)]), 6),
                "near_dup_cluster_id": rec.get("near_dup_cluster_id", ""),
            })
    with open(os.path.join(eval_dir, "misclassified_samples.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(mis[0].keys()))
        w.writeheader()
        w.writerows(mis)
    log(f"    误分类样本: {len(mis)} / {test_out['n']}")

    # 每类
    per_class = []
    for i, nm in enumerate(names):
        tot = int(cm[i].sum())
        cor = int(cm[i][i])
        r = report_dict[nm]
        per_class.append({
            "class": nm, "support": tot, "correct": cor,
            "class_accuracy": round(cor / tot, 4) if tot else 0,
            "precision": round(r["precision"], 4),
            "recall": round(r["recall"], 4),
            "f1": round(r["f1-score"], 4),
        })

    conf_pairs = []
    for i in range(18):
        for j in range(18):
            if i != j and cm[i][j] > 0:
                conf_pairs.append({
                    "true_class": names[i], "pred_class": names[j],
                    "count": int(cm[i][j]),
                    "share_of_true": round(float(cm[i][j] / cm[i].sum()), 4),
                })
    conf_pairs.sort(key=lambda x: -x["count"])

    # ---- 易混淆类别对 Top-10（真实类 -> 预测类）----
    log("\n    易混淆类别对 Top-10（真实类 -> 预测类, 错分张数）:")
    for cp in conf_pairs[:10]:
        log(f"      {cp['true_class']} -> {cp['pred_class']} : {cp['count']} 张")
    with open(os.path.join(eval_dir, "top_confusions.csv"), "w", newline="",
              encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(conf_pairs[0].keys()))
        w.writeheader()
        w.writerows(conf_pairs[:10])
    log("    top_confusions.csv 已保存")

    metrics = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "evaluated_once": True,
        "checkpoint_path": ckpt_path,
        "checkpoint_sha256": sha,
        "checkpoint_epoch": ckpt.get("epoch"),
        "checkpoint_val_acc_at_save": ckpt.get("accuracy"),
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
        "per_class": per_class,
        "top_confusions": conf_pairs[:15],
        "misclassified_count": len(mis),
        "evaluation_seconds": round(eval_seconds, 2),
        "best_val_acc_during_training": cfg["best"]["acc"],
        "best_epoch": cfg["best"]["epoch"],
    }
    with open(os.path.join(eval_dir, "test_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    # 更新 config + summary
    cfg["test_set_evaluations"] = 1
    cfg["evaluation"] = {
        "test_samples": int(test_out["n"]),
        "accuracy": round(float(acc), 6),
        "macro_f1": round(float(macro_f1), 6),
        "weighted_f1": round(float(weighted_f1), 6),
        "checkpoint_sha256": sha,
        "evaluated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "evaluated_once": True,
    }
    with open(cfg_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=2)

    hist = json.load(open(os.path.join(out_dir, "training_history.json"),
                          encoding="utf-8"))
    summary = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_epochs_run": len(hist["history"]),
        "epochs_stage_a": sum(1 for h in hist["history"] if h["stage"].startswith("阶段A")),
        "epochs_stage_b": sum(1 for h in hist["history"] if h["stage"].startswith("阶段B")),
        "best_val_acc": cfg["best"]["acc"],
        "best_val_loss": cfg["best"]["loss"],
        "best_epoch": cfg["best"]["epoch"],
        "best_stage": cfg["best"]["stage"],
        "training_seconds": cfg["runtime_seconds"],
        "training_minutes": round(cfg["runtime_seconds"] / 60, 2),
        "gpu_peak_mb": cfg["gpu_peak_mb"],
        "batch_size": cfg["batch_size"],
        "class_weights_enabled": cfg["class_weights"]["enabled"],
        "test": {"accuracy": round(float(acc), 6),
                 "macro_precision": round(float(macro_p), 6),
                 "macro_recall": round(float(macro_r), 6),
                 "macro_f1": round(float(macro_f1), 6),
                 "weighted_f1": round(float(weighted_f1), 6),
                 "samples": int(test_out["n"])},
        "pre_test_checks_passed": all_passed,
        "note": ("训练阶段曾被正确拦下一次缺陷（评估前模型处于最后 epoch 而非最佳 "
                 "checkpoint），修复后从已保存的最佳 checkpoint 重新检查并评估一次。"),
    }
    with open(os.path.join(out_dir, "training_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(os.path.join(out_dir, "evaluate.log"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines))

    log("\n" + "=" * 78)
    log("评估完成")
    log("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
