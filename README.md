# 中药材图像识别系统（18 类）

基于 **ResNet50 迁移学习** 的中药材图像分类系统，支持 **18 类** 中药材的图片上传、实时预测与历史查询。提供两套界面：

- **桌面版**：`main.py`（PySide6）
- **Web 版**：`app_streamlit.py`（Streamlit，浏览器访问）

> 机器学习期末课程答辩 · 项目二「中药材图像分类」 · 软工2023级

---

## 核心结果（固定测试集 1,066 张，仅评估一次）

| 指标 | 数值 |
|------|------|
| 测试集准确率 | **94.84%** |
| Macro F1 | **94.69%** |
| 类别数 | 18 类 |
| 有效样本 | 5,313 张（train 3,820 / val 427 / test 1,066） |
| 误分类 | 55 张 |

模型对比实验（同口径，仅训分类头 3 epoch）：ResNet18 80.19% / F1 80.24% → ResNet50 **87.04%** / F1 **87.00%**（+6.85pp / +6.75pp）。

---

## 目录结构

```
chinese_herbal_medicine_identification/
├── main.py                     # 桌面版入口（PySide6）
├── app_streamlit.py            # Web 版入口（Streamlit）
├── config/
│   ├── models_config.yaml      # 模型与 18 类配置（类别映射的唯一权威来源）
│   └── app_config.yaml         # 界面与日志配置
├── src/
│   ├── core/                   # base_model / model_factory / predictor / history_store
│   ├── data/                   # dataset / loader / transforms / manifest_dataset
│   ├── models/resnet50/        # 正式模型（三重一致性校验）与训练器
│   └── gui/                    # PySide6 主窗口 + 历史查询面板
├── scripts/
│   ├── prepare_dataset.py      # 任务①数据治理与固定划分
│   ├── near_duplicate.py       # 近似重复检测（dHash）
│   ├── train_full_manifest.py  # 任务②③正式训练（两阶段微调）
│   ├── evaluate_full_model.py  # 任务③正式评估（混淆矩阵 / 逐类指标 / 易混淆对）
│   ├── compare_models.py       # 任务③多模型对比实验（ResNet18 vs ResNet50）
│   ├── make_report_figures.py  # 报告配图
│   └── make_loss_curve_comparison.py
├── requirements.txt
└── artifacts/                  # 全部产物（数据清单 / 权重 / 评估 / 截图）
```

> 权重与数据集不随 git 提交：`artifacts/` 与 `datasets/` 均在 `.gitignore` 中。

---

## 快速开始

### 环境

- Python 3.14（Anaconda）
- PyTorch 2.14.0+cu126（CUDA 版，本机手工解压安装，见 `AGENTS.md`）
- RTX 4060 Laptop GPU（可选，CPU 也能推理）

> ⚠️ 请勿直接执行 `pip install -r requirements.txt` 覆盖现有 CUDA 环境。
> `requirements.txt` 仅作为依赖清单参考；重建环境见 `AGENTS.md` 第 8 节。

### 启动桌面版

```powershell
cd "D:\desktop\Chinese Medicine\chinese_herbal_medicine_identification"
python main.py
```

### 启动 Web 版

```powershell
cd "D:\desktop\Chinese Medicine\chinese_herbal_medicine_identification"
streamlit run app_streamlit.py
```

浏览器自动打开，支持上传图片 → 实时预测（Top-3 + 全 18 类概率）→ 历史查询。

---

## 五项任务 ↔ 代码位置

| 老师要求 | 实现位置 |
|---------|---------|
| ① 数据治理（尺寸标准化、数据增强） | `scripts/prepare_dataset.py`、`scripts/near_duplicate.py`、`artifacts/data_audit/` |
| ② 构建深度学习分类模型 | `src/models/resnet50/model.py`（ResNet50 + 迁移学习） |
| ③ 训练、调优、评估 + 混淆矩阵 | `scripts/train_full_manifest.py`、`scripts/evaluate_full_model.py`、`scripts/compare_models.py` |
| ④ 可视化系统（上传/实时预测/结果查询） | `main.py` + `src/gui/`；`app_streamlit.py` |
| ⑤ 完整分析报告 | `artifacts/course_design/课程设计总结报告_中药材图像分类.docx` |

---

## 数据与模型

- 原始数据集（只读）：`D:\desktop\Chinese Medicine\` 下 18 个中文类别文件夹
- 划分清单：`artifacts/data_audit/split_manifest.json`
- 划分指纹：`ff242b803bf6bf3b1f602943137bac095d1661413aff8595deec5fb6e952a682`
- 正式权重：`artifacts/full_training/best_model.pth`（283 MB）
  - SHA-256：`d5ff0c5c58e7737acac2d5d9801dcb12ad2778b8734b54dce717132b48de8fa2`
- 类别映射：`artifacts/full_training/class_mapping.json`（18 类中文，顺序与配置/权重三方一致）
- 预测历史：`artifacts/gui_runtime/history.db`（SQLite）

### 18 类

九层塔、人参、冬虫夏草、干枸杞、当归、无花果、柿蒂、槐花、灵芝、罗汉果、艾叶、芦荟、苍耳子、车前草、金钱草、金银花、陈皮、黄芪

---

## 关键设计

- **确定性预处理**：推理与验证一致（Resize 256 → CenterCrop 224 → Normalize），不随长宽比拉伸
- **三重一致性校验**：类别映射在 `models_config.yaml`、权重内嵌 `class_mapping`、`class_mapping.json` 三处比对，不一致拒绝加载，防止标签错位
- **固定数据划分**：以近似重复簇为最小单位（同簇同集合），划分指纹全程可审计，杜绝数据泄漏
- **测试集纪律**：1,066 张测试集只用于最终评估一次，不参与调参/选模

---

## 技术栈

PyTorch · torchvision · PySide6 · Streamlit · SQLite · scikit-learn · Matplotlib / Seaborn

## License

MIT License（基于 `xumou-li/Chinese_herbal_medicine_identification` 二次开发）
