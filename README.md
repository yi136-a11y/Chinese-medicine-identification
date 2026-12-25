# 中药材图像识别系统（18 类 · ResNet50 迁移学习）

基于 **PyTorch + ResNet50 迁移学习** 的中药材图像分类项目，支持 **18 类常见中药材**识别，同时提供 **PySide6 桌面 GUI** 与 **FastAPI Web / HTTP 推理服务** 两种使用形态。

项目覆盖数据治理与防泄漏划分、两阶段微调训练与评估、标签一致性校验、桌面应用与 Web 服务化部署的完整流程。

---

## 核心指标（固定测试集 1,066 张，仅最终评估一次）

| 指标 | 本次可复现重训结果 |
|---|---|
| **测试集准确率（Overall Accuracy）** | **94.47%**（94.4653%） |
| **Macro F1** | **94.14%** |
| Macro Precision / Recall | 94.27% / 94.39% |
| Weighted F1 | 94.49% |
| 最佳验证集准确率 | 95.08%（Epoch 17，阶段 B） |
| 有效样本数 | 5,313 张（train 3,820 / val 427 / test 1,066） |
| 训练耗时 / 显存峰值 | 12.0 分钟（20 个 epoch，batch=32）/ 约 1,035 MB（RTX 4060 Laptop 8GB） |

完整逐类 Precision/Recall/F1 与易混淆对统计见 [`MODEL_CARD.md`](./MODEL_CARD.md) 与 [`docs/metrics/`](./docs/metrics)。

## 界面预览

**Web 版（FastAPI 内置上传页面 + REST API）**：

![Web 演示页面](docs/images/web_demo.png)

<details>
<summary>查看桌面版 PySide6 GUI 截图</summary>

![桌面 GUI](docs/images/gui_demo.png)

</details>

---

## 项目亮点

1. **严格的数据治理与防泄漏划分**
   - 扫描原始 5,366 张图片，用 Pillow 完整解码校验坏图；**68.5%（3,641 张）图片的扩展名与真实编码不符**（如 `.png` 后缀实为 JPEG），统一按二进制内容解码，避免按扩展名过滤漏掉样本。
   - **SHA-256 精确去重**：识别 53 个重复组并只保留代表样本进入划分；跨类别标签冲突检查（本数据集为 0 组）。
   - **近似重复簇防泄漏**：dHash 感知哈希（汉明距离 ≤ 6）聚出 309 个近似重复簇，以“簇”为最小分配单位（**同簇必在同一集合**），防止高度相似图片同时出现在训练集和测试集导致指标虚高。
   - **可复现清单**：seed=42 分层划分，只生成清单不移动原图；按 `(relative_path, split)` 计算的划分指纹固定为：
     `ff242b803bf6bf3b1f602943137bac095d1661413aff8595deec5fb6e952a682`。
2. **两阶段迁移学习 + 类别权重**
   - 分类头：`Dropout(0.5) → Linear(2048, 512) → ReLU → Dropout(0.3) → Linear(512, 18)`。
   - **阶段 A**：冻结主干，训练 `layer4 + fc`（`lr=1e-3`）；**阶段 B**：解冻 `layer3 + layer4 + fc` 低学习率微调（`lr=1e-4`），Cosine 退火 + `patience=3` 早停。
   - 针对类别样本不均衡（如灵芝 1,000+ 张 vs 部分类 200+ 张）使用类别权重交叉熵 `w_c = N / (K·n_c)`。
3. **测试集纪律与标签防错位**
   - 训练与选模只看验证集（训练阶段测试集评估次数为 **0**），选出最佳 checkpoint 并跑完完整性检查后才对测试集评估一次。
   - 验证/测试端与推理端使用完全一致的确定性预处理（`Resize → CenterCrop(224) → ToTensor → Normalize`），训练端随机增强严格隔离。
   - 加载权重时执行**三方一致性校验**（`models_config.yaml` 类别顺序、checkpoint 内嵌 `class_mapping`、外部 `class_mapping.json`），任一不一致拒绝加载，防止标签错位静默出错。
4. **可部署的双形态交付**
   - 桌面端：拖拽上传、Top-K 概率展示、SQLite 历史记录与按类别/关键词查询。
   - 服务端：FastAPI 提供 `POST /api/v1/predict`、健康检查 `/health`、自动 Swagger 文档 `/docs` 和内置网页体验页 `/`，并附 CPU 推理 `Dockerfile`。

---

## 快速开始

### 环境准备

- Python 3.10+（本仓库在 Python 3.14 + PyTorch 2.14 环境实测通过）
- 安装依赖（推理只需 CPU；训练建议使用支持 CUDA 的 GPU）：

```bash
pip install -r requirements.txt
# 如果需要 GPU 版 PyTorch，请先按 https://pytorch.org/get-started/locally/ 安装对应 CUDA 版的 torch/torchvision
```

### 方式 A：下载现成权重直接推理

模型权重通过 **[GitHub Releases（v1.0.0）](https://github.com/yi136-a11y/Chinese-medicine-identification/releases/tag/v1.0.0)** 分发，不放进 git 仓库。Release 中提供的是**精简推理包**（已去除推理用不到的优化器状态，模型权重参数与训练最佳 checkpoint 逐元素完全相同），并拆分为 5 个不超过 20MB 的独立 zip 分片包（`best_model_part1.zip` ~ `best_model_part5.zip`）以避开上传大小限制。

在仓库根目录运行下载脚本即可自动完成「下载 5 个 zip 分片 → 哈希校验 → 合并解压 → 最终权重 SHA-256 校验」：

```bash
python scripts/download_weights.py
# 如果直连 GitHub 下载较慢，可加代理参数：
# python scripts/download_weights.py --proxy http://127.0.0.1:7897
```

完成后，`best_model.pth` 与 `class_mapping.json` 会就位到 `artifacts/full_training/`。接着任选一种方式启动：

- **启动 Web 服务 / 浏览器体验页**（推荐）：
  ```bash
  python serve.py
  ```
  浏览器打开 `http://localhost:8000` 上传图片体验；接口文档见 `http://localhost:8000/docs`。

- **启动桌面 GUI**：双击 `启动中药材识别系统.bat`，或运行：
  ```bash
  python main.py
  ```

#### 调用 HTTP 接口示例

```bash
curl -X POST "http://localhost:8000/api/v1/predict?top_k=3" -F "file=@sample.jpg"
```

返回示例：

```json
{
  "predicted_class": "金银花",
  "confidence": 0.8829,
  "top_k": [
    {"class_name": "金银花", "probability": 0.8829},
    {"class_name": "艾叶", "probability": 0.1016},
    {"class_name": "槐花", "probability": 0.0048}
  ],
  "inference_ms": 64.29,
  "model_version": "ep16_acc95.0820"
}
```

### 方式 B：Docker 运行推理服务

在有 Docker 的环境下（权重先通过方式 A 或方式 C 放到 `artifacts/full_training/`）：

```bash
docker build -t herb-resnet50 .
docker run --rm -p 8000:8000 \
  -v "$(pwd)/artifacts/full_training:/app/artifacts/full_training:ro" \
  herb-resnet50
```

### 方式 C：从原始数据集重新训练

原始数据集需整理为「根目录下 18 个中文类别子文件夹」的结构（本仓库不随代码分发原始图片数据集）。在仓库根目录执行：

```bash
# 1) 数据治理与固定划分（只读原图，约 1~2 分钟生成清单与审计报告）
python scripts/prepare_dataset.py \
  --data-dir "/path/to/你的数据集根目录" \
  --output-dir "artifacts/data_audit" \
  --seed 42 --train-ratio 0.72 --val-ratio 0.08 --test-ratio 0.20

# 2)（可选）单轮冒烟测试，验证训练/保存/重载链路（--skip-test 保证测试集不被提前触碰）
python scripts/smoke_test_manifest.py --device cuda --skip-test --output-dir artifacts/smoke_test_gpu

# 3) 正式两阶段训练 + 完整性检查 + 唯一一次测试集评估（自动保存最佳权重与指标图表）
python scripts/train_full_manifest.py --data-root "/path/to/你的数据集根目录"

# 4) 重新生成 MODEL_CARD.md
python scripts/build_model_card.py
```

如果已有划分清单但换了一台电脑（数据路径变了），加 `--data-root` 覆盖即可，无需重新划分。

### 运行单元测试

```bash
python -m unittest discover -s tests -v
```

---

## 评估图表

| 训练 / 验证曲线（虚线为阶段 A → B 分界） | 混淆矩阵 |
|---|---|
| ![训练曲线](docs/images/train_curves.png) | ![混淆矩阵](docs/images/confusion_matrix.png) |

**主要易混淆对**（基于真实测试集混淆矩阵）：

| 真实类别 → 误判类别 | 数量 | 可能原因 |
|---|---:|---|
| 灵芝 → 当归 | 7 | 切片纹理与棕褐色泽相近 |
| 人参 → 黄芪 | 6 | 根类饮片形态、颜色接近（人参类召回率受小样本量影响较明显） |
| 黄芪 → 当归 | 5 | 同为黄色系根类切片，纹理特征重叠 |
| 车前草 → 九层塔 | 4 | 叶片形态与边缘特征相似 |

---

## 项目结构

```text
.
├── main.py                     # PySide6 桌面版入口（自动切换工作目录到项目根）
├── serve.py                    # FastAPI 推理服务（内置网页上传页 + REST API）
├── config/
│   ├── models_config.yaml      # 模型与 18 类标签顺序（权威来源）
│   └── app_config.yaml         # GUI 与日志配置
├── src/
│   ├── core/                   # base_model / model_factory / predictor / history_store
│   ├── data/
│   │   └── manifest_dataset.py # 基于清单的 Dataset/DataModule、增强与完整性校验
│   ├── models/resnet50/        # ResNet50 模型、加载三重校验与训练器
│   ├── gui/                    # PySide6 主窗口与历史查询面板
│   └── utils/                  # 配置加载与日志工具
├── scripts/
│   ├── prepare_dataset.py      # 数据治理（SHA-256/dHash 去重）与确定性清单划分
│   ├── near_duplicate.py       # dHash 感知哈希聚类
│   ├── train_full_manifest.py  # 两阶段正式训练 + 测试前检查 + 单次测试评估
│   ├── evaluate_full_model.py  # 从 checkpoint 恢复独立复评
│   ├── smoke_test_manifest.py  # 冒烟测试
│   ├── compare_models.py       # 模型对比实验脚本
│   ├── download_weights.py     # 从 GitHub Releases 下载权重并校验 SHA-256
│   └── build_model_card.py     # 由真实产物生成 MODEL_CARD.md
├── tests/                      # 数据管线单元测试
├── docs/                       # 受 git 跟踪的图表、审计报告与评估 JSON
├── MODEL_CARD.md               # 自动生成的模型说明卡
├── Dockerfile                  # CPU 推理服务镜像
└── 启动中药材识别系统.bat       # Windows 一键启动桌面 GUI
```

---

## 使用边界声明

本项目仅用于**计算机视觉学习与技术演示**，识别结果**不构成任何医疗诊断、中药材真伪鉴定或用药建议**。模型为闭集 18 类分类器，对未训练过的药材品种或无关物体输入也会输出最高置信度的类别。
