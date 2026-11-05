# -*- coding: utf-8 -*-
"""中药材识别可视化系统 —— Web 版入口（Streamlit）。

与桌面版（main.py / PySide6）共享同一套核心：
    - UniversalPredictor  统一预测器（模型加载 + 推理）
    - HistoryStore        SQLite 预测历史（artifacts/gui_runtime/history.db）
    - ResNet50Model       18 类中药材正式模型（三重一致性校验 + 确定性预处理）

运行方式（必须在项目根目录执行）：
    streamlit run app_streamlit.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# 路径与沙箱兼容
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent
os.chdir(PROJECT_ROOT)  # config_loader 使用相对路径 "config"，必须先切到项目根
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 预训练权重缓存重定向到项目内，避免系统 .cache 目录的权限问题
os.environ.setdefault("TORCH_HOME", str(PROJECT_ROOT / "artifacts" / "torch_cache"))

# Streamlit 会在 $USERPROFILE/.streamlit 写机器 ID；沙箱/只读主目录下会失败。
# 这里把 USERPROFILE 指到项目内（必须在 import streamlit 之前设置）。
os.environ.setdefault("USERPROFILE", str(PROJECT_ROOT / "artifacts" / "streamlit_home"))

import pandas as pd
import streamlit as st

from src.core.history_store import HistoryStore, record_from_prediction
from src.core.predictor import UniversalPredictor

# ---------------------------------------------------------------------------
# 配置
# ---------------------------------------------------------------------------
HISTORY_DB = PROJECT_ROOT / "artifacts" / "gui_runtime" / "history.db"
UPLOAD_DIR = PROJECT_ROOT / "artifacts" / "gui_runtime" / "streamlit_uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

# 评估产物（在侧栏一键查看）
EVAL_IMAGES = {
    "训练曲线（正式 ResNet50）": PROJECT_ROOT / "artifacts" / "full_training" / "train_curves.png",
    "混淆矩阵（固定测试集）": PROJECT_ROOT / "artifacts" / "full_training" / "evaluation" / "confusion_matrix.png",
    "模型对比曲线": PROJECT_ROOT / "artifacts" / "model_comparison" / "loss_curve_comparison.png",
}


# ---------------------------------------------------------------------------
# 模型与预测（复用 src/core，不重复实现加载/预处理逻辑）
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="正在加载正式模型（ResNet50）…")
def load_predictor() -> UniversalPredictor:
    predictor = UniversalPredictor()
    if not predictor.load_model("resnet50"):
        st.error("正式模型加载失败，请确认 artifacts/full_training/best_model.pth 存在。")
        st.stop()
    return predictor


def predict_uploaded(predictor: UniversalPredictor, image_path: str) -> dict:
    """调用统一预测器，并把结果写入 SQLite 历史。"""
    result = predictor.predict(image_path)
    model_version = ""
    model_info = predictor.get_current_model_info()
    if model_info:
        model_version = getattr(predictor.current_model, "model_version", "") or ""
    try:
        store = HistoryStore(str(HISTORY_DB))
        if store.available:
            store.add(record_from_prediction(result, image_path, model_version))
    except Exception:
        # 历史写入失败不应阻断识别主流程；仅记录日志由上层感知
        pass
    return result


# ---------------------------------------------------------------------------
# 页面
# ---------------------------------------------------------------------------
st.set_page_config(page_title="中药材图像分类系统", page_icon="🌿", layout="wide")

st.markdown(
    """
    <style>
    .main-title {color:#2c3e50; font-size:34px; font-weight:700; text-align:center; margin-bottom:4px;}
    .sub-title {color:#7f8c8d; text-align:center; margin-bottom:18px;}
    .result-card {background:#f8f9fa; border:1px solid #e0e0e0; border-radius:10px; padding:16px;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="main-title">🌿 18 类中药材图像识别系统</div>',
    unsafe_allow_html=True,
)
st.markdown(
    '<div class="sub-title">ResNet50 迁移学习 · 图片上传 / 实时预测 / 历史查询（Web 版）</div>',
    unsafe_allow_html=True,
)

predictor = load_predictor()
model_info = predictor.get_current_model_info() or {}
class_names = model_info.get("classes_zh") or model_info.get("classes") or []

# ---- 侧栏：模型信息 + 评估产物 ----
st.sidebar.header("🎯 模型信息")
st.sidebar.info(
    f"架构：{model_info.get('architecture', 'ResNet50')}\n\n"
    f"类别数：{len(class_names)}\n\n"
    f"设备：{model_info.get('device', '')}"
)

st.sidebar.header("📈 评估产物")
for name, path in EVAL_IMAGES.items():
    with st.sidebar.expander(f"查看{name}"):
        if path.exists():
            st.image(str(path))
        else:
            st.caption("图片不存在")

tab_upload, tab_history = st.tabs(["📤 图片识别", "📋 历史记录"])

# ---- Tab1：上传识别 ----
with tab_upload:
    col_left, col_right = st.columns([1, 1.2], gap="large")

    with col_left:
        st.subheader("📷 图片预览")
        uploaded = st.file_uploader(
            "选择图片（jpg / jpeg / png / bmp / tiff）",
            type=["jpg", "jpeg", "png", "bmp", "tiff"],
        )
        if uploaded is not None:
            img_bytes = uploaded.getvalue()
            image_path = str(UPLOAD_DIR / uploaded.name)
            with open(image_path, "wb") as f:
                f.write(img_bytes)
            st.image(image_path, caption=uploaded.name)

    with col_right:
        st.subheader("📊 预测结果")
        if uploaded is None:
            st.info("请先在左侧上传中药材图片")
        else:
            t0 = time.perf_counter()
            try:
                result = predict_uploaded(predictor, image_path)
                top1 = result.get("predicted_class_zh") or result.get("predicted_class")
                conf = float(result.get("confidence", 0.0))
                elapsed = (time.perf_counter() - t0) * 1000
                st.markdown(
                    f'<div class="result-card">🎯 <b>预测类别：{top1}</b><br>'
                    f"置信度：{conf:.2%}<br>"
                    f"耗时：{elapsed:.0f} ms · 设备：{result.get('device_type', '')}</div>",
                    unsafe_allow_html=True,
                )
            except Exception as exc:
                st.error(f"识别失败：{exc}")
                st.stop()

            all_probs = result.get("all_probabilities") or {}
            st.markdown("**Top-3 预测：**")
            top3 = sorted(all_probs.items(), key=lambda kv: -kv[1])[:3]
            for rank, (cls, prob) in enumerate(top3, 1):
                st.progress(int(prob * 100), text=f"{rank}. {cls} — {prob:.2%}")

            with st.expander("查看全部 18 类概率分布"):
                prob_df = (
                    pd.DataFrame(list(all_probs.items()), columns=["类别", "概率"])
                    .sort_values("概率", ascending=False)
                    .set_index("类别")
                )
                st.bar_chart(prob_df)

            st.caption("识别结果中的置信度为单张图片置信度，与固定测试集整体准确率含义不同。")

# ---- Tab2：历史记录 ----
with tab_history:
    st.subheader("历史预测记录")
    try:
        store = HistoryStore(str(HISTORY_DB))
        rows = store.query(limit=200) if store.available else []
    except Exception:
        rows = []

    if not rows:
        st.info("暂无记录")
    else:
        df = pd.DataFrame(rows)
        cols = ["created_at", "image_name", "predicted_class", "confidence",
                "model_version", "elapsed_ms"]
        cols = [c for c in cols if c in df.columns]
        st.dataframe(df[cols], width="stretch")
        st.caption(f"共 {len(rows)} 条记录（按时间倒序，最近 200 条）")
