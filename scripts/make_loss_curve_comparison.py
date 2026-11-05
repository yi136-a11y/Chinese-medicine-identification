# -*- coding: utf-8 -*-
"""生成 ResNet18 vs ResNet50 训练曲线对比图（左：损失；右：准确率）。"""
import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MC = os.path.join(BASE, "artifacts", "model_comparison")

r18 = json.load(open(os.path.join(MC, "resnet18", "result.json"), encoding="utf-8"))
r50 = json.load(open(os.path.join(MC, "resnet50", "result.json"), encoding="utf-8"))

def hist(r):
    h = r["history"]
    eps = [x["epoch"] for x in h]
    return eps, [x["train_loss"] for x in h], [x["val_loss"] for x in h], \
           [x["train_acc"] for x in h], [x["val_acc"] for x in h]

e18, trl18, val18, tra18, vaa18 = hist(r18)
e50, trl50, val50, tra50, vaa50 = hist(r50)

fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

# 左：损失
axes[0].plot(e18, trl18, "o-", color="#e67e22", label="ResNet18 训练损失")
axes[0].plot(e18, val18, "s-", color="#f39c12", label="ResNet18 验证损失")
axes[0].plot(e50, trl50, "o-", color="#2c6fbb", label="ResNet50 训练损失")
axes[0].plot(e50, val50, "s-", color="#5dade2", label="ResNet50 验证损失")
axes[0].set_xlabel("epoch")
axes[0].set_ylabel("损失（加权交叉熵）")
axes[0].set_title("损失曲线对比")
axes[0].legend(fontsize=8)
axes[0].grid(alpha=0.3)

# 右：准确率
axes[1].plot(e18, tra18, "o-", color="#e67e22", label="ResNet18 训练准确率")
axes[1].plot(e18, vaa18, "s-", color="#f39c12", label="ResNet18 验证准确率")
axes[1].plot(e50, tra50, "o-", color="#2c6fbb", label="ResNet50 训练准确率")
axes[1].plot(e50, vaa50, "s-", color="#5dade2", label="ResNet50 验证准确率")
axes[1].set_xlabel("epoch")
axes[1].set_ylabel("准确率 (%)")
axes[1].set_title("准确率曲线对比")
axes[1].legend(fontsize=8)
axes[1].grid(alpha=0.3)

fig.suptitle("模型对比实验：ResNet18 vs ResNet50（同口径：每类 120 训练 / 30 验证，仅训练分类头，3 epoch）",
             fontsize=10.5)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out = os.path.join(MC, "loss_curve_comparison.png")
plt.savefig(out, dpi=130)
print("saved:", out)
