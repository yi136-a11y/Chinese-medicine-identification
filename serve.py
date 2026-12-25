# -*- coding: utf-8 -*-
"""
中药材图像识别 HTTP 推理服务（FastAPI）

启动方式（在项目根目录）：
    python serve.py
    # 或：uvicorn serve:app --host 0.0.0.0 --port 8000

接口：
    GET  /                     内置 Web 上传体验页
    GET  /health               健康检查与模型加载状态
    POST /api/v1/predict       multipart 文件上传预测（参数 top_k，默认 3）
    GET  /docs                 Swagger 自动接口文档
"""

from __future__ import annotations

import io
import os
import sys
import threading
import time
import uuid

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
# 项目配置和模型路径采用相对路径，统一切换工作目录到项目根
os.chdir(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse
from PIL import Image
import uvicorn

from src.core.model_factory import auto_register_models
from src.core.predictor import UniversalPredictor

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB
UPLOAD_TMP_DIR = os.path.join(PROJECT_ROOT, "artifacts", "api_uploads")

app = FastAPI(
    title="中药材图像识别 API",
    description="基于 ResNet50 迁移学习的 18 类中药材图像分类服务",
    version="1.0.0",
)

_predictor = UniversalPredictor()
_lock = threading.Lock()
_ready = False


@app.on_event("startup")
def _startup() -> None:
    global _ready
    os.makedirs(UPLOAD_TMP_DIR, exist_ok=True)
    auto_register_models()
    _ready = _predictor.load_model("resnet50")


@app.get("/health")
def health() -> dict:
    info = _predictor.get_current_model_info() or {}
    return {
        "status": "ok" if _ready else "model_not_loaded",
        "model_loaded": _ready,
        "num_classes": len(info.get("classes", [])),
    }


@app.post("/api/v1/predict")
async def predict(
    file: UploadFile = File(..., description="中药材图片（JPG/PNG/BMP/TIFF）"),
    top_k: int = Query(default=3, ge=1, le=18),
) -> dict:
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="上传文件为空")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="图片大小不能超过 10MB")

    # 用 PIL 按真实二进制解码验证，防止伪造扩展名或非图片文件
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.verify()
    except Exception:
        raise HTTPException(status_code=400, detail="无法解码为有效图片，请检查文件格式")

    os.makedirs(UPLOAD_TMP_DIR, exist_ok=True)
    tmp_path = os.path.join(UPLOAD_TMP_DIR, f"{uuid.uuid4().hex}.jpg")
    try:
        with Image.open(io.BytesIO(raw)) as im:
            im.convert("RGB").save(tmp_path, format="JPEG")
        with _lock:
            result = _predictor.predict(tmp_path)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"推理失败: {exc}")
    finally:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass

    probs = result["all_probabilities"]
    ranked = sorted(probs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
    return {
        "predicted_class": result["predicted_class_zh"],
        "confidence": round(float(result["confidence"]), 6),
        "top_k": [{"class_name": k, "probability": round(float(v), 6)} for k, v in ranked],
        "inference_ms": round(float(result["prediction_time"]) * 1000, 2),
        "model_version": getattr(_predictor.current_model, "model_version", ""),
    }


_INDEX_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>中药材图像识别系统</title>
<style>
  body { font-family: system-ui, "Microsoft YaHei", sans-serif; max-width: 880px; margin: 40px auto; padding: 0 20px; color: #1f2937; background: #f8fafc; }
  .card { background: #fff; border-radius: 12px; padding: 24px; box-shadow: 0 2px 12px rgba(0,0,0,.06); }
  h1 { margin-top: 0; font-size: 24px; }
  .drop { border: 2px dashed #94a3b8; border-radius: 10px; padding: 24px; text-align: center; cursor: pointer; transition: .2s; }
  .drop:hover { border-color: #16a34a; background: #f0fdf4; }
  button { margin-top: 16px; background: #16a34a; color: #fff; border: 0; padding: 10px 24px; border-radius: 8px; font-size: 15px; cursor: pointer; }
  button:disabled { background: #9ca3af; cursor: not-allowed; }
  #out { margin-top: 20px; display: flex; gap: 24px; align-items: flex-start; flex-wrap: wrap; }
  img.preview { max-width: 280px; max-height: 280px; border-radius: 8px; border: 1px solid #e5e7eb; }
  .bar-row { margin: 8px 0; }
  .bar-bg { background: #e5e7eb; height: 10px; border-radius: 5px; overflow: hidden; width: 260px; }
  .bar { background: #22c55e; height: 10px; }
  .muted { color: #64748b; font-size: 14px; }
</style>
</head>
<body>
<div class="card">
  <h1>🌿 中药材图像识别（18 类 · ResNet50）</h1>
  <p class="muted">选择或拖入一张中药材图片，点击「开始识别」。接口文档见 <a href="/docs">/docs</a>。</p>
  <div class="drop" id="drop">点击选择图片，或将图片拖到这里<input type="file" id="file" accept="image/*" style="display:none"></div>
  <button id="btn" disabled>开始识别</button>
  <div id="out"></div>
</div>
<script>
const drop = document.getElementById('drop'), fileInput = document.getElementById('file'), btn = document.getElementById('btn');
let selected = null;
drop.onclick = () => fileInput.click();
fileInput.onchange = e => setFile(e.target.files[0]);
drop.ondragover = e => { e.preventDefault(); };
drop.ondrop = e => { e.preventDefault(); setFile(e.dataTransfer.files[0]); };
function setFile(f) {
  if (!f) return;
  selected = f;
  drop.textContent = '已选择：' + f.name;
  btn.disabled = false;
}
async function runPredict(f) {
  btn.disabled = true; btn.textContent = '识别中...';
  const fd = new FormData(); fd.append('file', f);
  const res = await fetch('/api/v1/predict?top_k=5', { method: 'POST', body: fd });
  const data = await res.json();
  btn.disabled = false; btn.textContent = '开始识别';
  if (!res.ok) { document.getElementById('out').innerHTML = '<p style="color:red">出错：' + (data.detail || '未知错误') + '</p>'; return; }
  const url = URL.createObjectURL(f);
  let bars = data.top_k.map(item => `<div class="bar-row">${item.class_name} — ${(item.probability*100).toFixed(2)}%<div class="bar-bg"><div class="bar" style="width:${(item.probability*100).toFixed(1)}%"></div></div></div>`).join('');
  document.getElementById('out').innerHTML = `<img class="preview" src="${url}"><div><h2>${data.predicted_class}</h2><p class="muted">置信度 ${(data.confidence*100).toFixed(2)}% · 推理 ${data.inference_ms} ms</p>${bars}</div>`;
}
btn.onclick = () => { if (selected) runPredict(selected); };
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return _INDEX_HTML


if __name__ == "__main__":
    uvicorn.run("serve:app", host="0.0.0.0", port=8000, reload=False)
