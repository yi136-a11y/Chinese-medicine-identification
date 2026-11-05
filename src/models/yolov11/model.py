"""
YOLOv11 分类模型实现
"""

import os
import time
from typing import Any, Dict, Optional

import torch

try:
    from ultralytics import YOLO
except ImportError as exc:  # pragma: no cover - 仅在缺少依赖时执行
    raise ImportError("请先安装 ultralytics 库以使用 YOLOv11 模型") from exc

from ...core.base_model import ClassificationModel
from ...utils.logger import setup_logger


logger = setup_logger(__name__)


class YOLOv11ClassificationModel(ClassificationModel):
    """基于 Ultralytics YOLOv11 的图像分类模型"""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.top_k = config.get("top_k", 5)
        self.pretrained_variant = config.get("pretrained_variant")
        self._yolo_model: Optional[YOLO] = None

    # ------------------------------------------------------------------
    # 模型加载与设备管理
    # ------------------------------------------------------------------
    def load_model(self) -> bool:
        """加载 YOLOv11 模型"""
        weight_path = self._resolve_weight_path()
        if not weight_path:
            logger.error("未找到可用的 YOLOv11 权重文件")
            return False

        try:
            logger.info("正在加载 YOLOv11 分类模型: %s", weight_path)
            self._yolo_model = YOLO(weight_path)
            self.model = self._yolo_model.model

            if not self.model:
                raise RuntimeError("YOLOv11 模型实例化失败")

            self._configure_device()
            self._ensure_class_names()

            self.is_loaded = True
            logger.info("YOLOv11 模型加载成功")
            return True

        except Exception as exc:  # pragma: no cover - 捕获运行期异常
            logger.error("YOLOv11 模型加载失败: %s", exc, exc_info=True)
            self.is_loaded = False
            return False

    def _resolve_weight_path(self) -> Optional[str]:
        """确定权重文件路径，优先使用模型配置中的权重"""
        if self.model_file and os.path.exists(self.model_file):
            return self.model_file

        if self.pretrained_variant:
            logger.warning(
                "使用预训练变体 %s，建议您尽快微调并更新 models_config.yaml 中的 model_file",
                self.pretrained_variant,
            )
            return self.pretrained_variant

        return None

    def _configure_device(self):
        """设置模型运行设备"""
        desired_device = self.config.get("device")
        if desired_device:
            self.device = torch.device(desired_device)

        if self._yolo_model is None:
            return

        if self.device.type == "cuda" and torch.cuda.is_available():
            index = self.device.index if self.device.index is not None else 0
            device_str = f"cuda:{index}"
        else:
            device_str = "cpu"
            self.device = torch.device("cpu")

        logger.info("YOLOv11 推理设备: %s", device_str)
        self._yolo_model.to(device_str)

    def _ensure_class_names(self):
        """确保类别名称与模型保持一致"""
        if not self._yolo_model:
            return

        names = self._yolo_model.names
        if names and len(self.classes) == 0:
            # 使用模型自带的类别名称
            sorted_items = sorted(names.items(), key=lambda item: item[0])
            self.classes = [item[1] for item in sorted_items]
            if not self.classes_zh:
                self.classes_zh = self.classes

        if self.classes and self.classes_zh and len(self.classes) != len(self.classes_zh):
            logger.warning("classes 与 classes_zh 数量不一致，可能导致显示问题")

    # ------------------------------------------------------------------
    # 预测流程
    # ------------------------------------------------------------------
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """YOLOv11 在内部执行预处理，这里仅进行文件校验"""
        if not self.validate_image(image_path):
            raise ValueError(f"无效的图片文件: {image_path}")
        # 返回一个占位 Tensor，保持接口一致性（不会在 YOLO 中使用）
        return torch.zeros(1)

    def predict(self, image_path: str) -> Dict[str, Any]:
        """执行预测并返回统一格式结果"""
        if not self.is_loaded or not self._yolo_model:
            raise RuntimeError("模型尚未加载，请先调用 load_model()")

        if not self.validate_image(image_path):
            raise ValueError(f"无效的图片文件: {image_path}")

        start_time = time.time()

        device_str = (
            f"cuda:{self.device.index}" if self.device.type == "cuda" and self.device.index is not None else self.device.type
        )

        results = self._yolo_model.predict(  # type: ignore[arg-type]
            image_path,
            device=device_str,
            verbose=False,
        )

        if not results:
            raise RuntimeError("YOLOv11 返回空结果")

        result = results[0]
        probs = result.probs

        if probs is None or probs.data is None:
            raise RuntimeError("YOLOv11 未输出概率信息，可能权重与任务不匹配")

        prob_tensor = probs.data.to("cpu")
        confidence, predicted_idx = torch.max(prob_tensor, dim=0)

        probabilities = prob_tensor.tolist()

        if len(probabilities) != len(self.classes):
            logger.warning(
                "预测类别数量(%d)与配置中的类别数量(%d)不同，建议检查模型权重",
                len(probabilities),
                len(self.classes),
            )

        all_probabilities = {}
        for idx, prob in enumerate(probabilities):
            class_zh = self.classes_zh[idx] if idx < len(self.classes_zh) else str(idx)
            all_probabilities[class_zh] = float(prob)

        prediction_time = time.time() - start_time

        predicted_idx_value = predicted_idx.item() if isinstance(predicted_idx, torch.Tensor) else int(predicted_idx)
        predicted_class = (
            self.classes[predicted_idx_value] if predicted_idx_value < len(self.classes) else str(predicted_idx_value)
        )
        predicted_class_zh = (
            self.classes_zh[predicted_idx_value]
            if predicted_idx_value < len(self.classes_zh)
            else predicted_class
        )

        return {
            "predicted_class": predicted_class,
            "predicted_class_zh": predicted_class_zh,
            "confidence": float(confidence.item()),
            "all_probabilities": all_probabilities,
            "prediction_time": prediction_time,
            "device_type": "GPU" if self.device.type == "cuda" and torch.cuda.is_available() else "CPU",
            "model_name": self.model_name,
        }

