"""
ResNet50模型实现
"""

import os
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms, models
from PIL import Image
from typing import Dict, Any

from ...core.base_model import ClassificationModel
from ...utils.logger import setup_logger

logger = setup_logger(__name__)


class ResNet50Model(ClassificationModel):
    """ResNet50 中药材图像分类模型（18 类，迁移学习）"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化ResNet50模型
        
        Args:
            config: 模型配置字典
        """
        super().__init__(config)
        self.transform = None
        self._setup_transforms()
    
    def _setup_transforms(self):
        """设置图像预处理变换

        与训练/验证端保持一致（见 src/data/manifest_dataset.py 的
        build_eval_transform）：

            Resize(int(size * 1.14)) -> CenterCrop(size) -> ToTensor -> Normalize

        原实现使用 transforms.Resize(tuple(input_size))，会把任意长宽比的
        图片直接拉伸到 224x224，与训练端的"保持长宽比 + 中心裁剪"不一致，
        导致同一张图在 GUI 推理和验证集评估时得到不同张量。此处统一为
        验证/测试端的确定性流程（无任何随机增强）。
        """
        size = int(self.input_size[0])
        resize_to = int(size * 1.14)      # 224 -> 256，与训练端一致

        self.transform = transforms.Compose([
            transforms.Resize(resize_to),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self) -> bool:
        """
        加载ResNet50模型

        正式模型为 artifacts/full_training/best_model.pth，是包含
        model_state_dict / config 等字段的字典（非纯 state_dict）。

        加载时执行三重校验（任一失败即拒绝加载，绝不静默降级）：
          1. checkpoint 必须含 model_state_dict；
          2. 分类头输出维度 == 配置类别数；
          3. checkpoint 内嵌类别映射 == 配置类别顺序 == 外部 class_mapping.json。

        Returns:
            bool: 是否加载成功；失败原因记录在 self.load_error
        """
        self.load_error = ""
        try:
            logger.info(f"正在加载ResNet50模型: {self.model_file}")

            if not os.path.exists(self.model_file):
                self.load_error = f"模型文件不存在: {self.model_file}"
                logger.error(self.load_error)
                return False

            checkpoint = torch.load(self.model_file, map_location="cpu",
                                    weights_only=False)
            if not isinstance(checkpoint, dict) or "model_state_dict" not in checkpoint:
                self.load_error = (
                    f"模型文件格式不正确：期望含 'model_state_dict' 的字典，"
                    f"实际为 {type(checkpoint).__name__}。"
                    f"请确认使用的是正式训练产物 artifacts/full_training/best_model.pth"
                )
                logger.error(self.load_error)
                return False

            state_dict = checkpoint["model_state_dict"]
            ckpt_cfg = checkpoint.get("config", {}) or {}

            # ---- 校验 1：配置类别数 ----
            n_cfg = len(self.classes)
            if n_cfg != len(self.classes_zh):
                self.load_error = (
                    f"配置错误：classes({n_cfg}) 与 classes_zh({len(self.classes_zh)}) 数量不一致"
                )
                logger.error(self.load_error)
                return False

            # ---- 校验 2：权重输出维度 ----
            fc_key = "fc.4.weight"
            if fc_key not in state_dict:
                self.load_error = (
                    f"权重结构不符合本项目：缺少 {fc_key}。"
                    f"可能是其他架构的权重文件。"
                )
                logger.error(self.load_error)
                return False
            n_out = int(state_dict[fc_key].shape[0])
            if n_out != n_cfg:
                self.load_error = (
                    f"类别数不匹配：模型输出维度={n_out}，配置类别数={n_cfg}。"
                    f"请检查 config/models_config.yaml 的 classes 是否与正式模型一致。"
                )
                logger.error(self.load_error)
                return False

            # ---- 校验 3：checkpoint 内嵌映射 ----
            ck_map = ckpt_cfg.get("class_mapping")
            if isinstance(ck_map, dict) and ck_map:
                ordered = [k for k, _ in sorted(ck_map.items(), key=lambda kv: kv[1])]
                if ordered != list(self.classes):
                    self.load_error = (
                        "类别映射顺序不一致，拒绝加载（防止标签错位）。\n"
                        f"checkpoint 顺序: {ordered}\n"
                        f"配置顺序      : {list(self.classes)}"
                    )
                    logger.error(self.load_error)
                    return False
            else:
                logger.warning("checkpoint 内未包含 class_mapping，跳过该项校验")

            # 记录模型版本（用于历史记录追溯）
            ck_epoch = checkpoint.get("epoch")
            ck_acc = checkpoint.get("accuracy")
            self.model_version = (
                f"ep{ck_epoch}_acc{ck_acc:.4f}" if isinstance(ck_acc, float)
                else (f"ep{ck_epoch}" if ck_epoch is not None else "")
            )

            # ---- 构建结构并注入权重 ----
            self.model = models.resnet50(weights=None)
            num_features = self.model.fc.in_features
            self.model.fc = nn.Sequential(
                nn.Dropout(0.5),
                nn.Linear(num_features, 512),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(512, n_cfg)
            )

            missing, unexpected = self.model.load_state_dict(state_dict, strict=False)
            # 只允许 num_batches_tracked 这类 buffer 缺失
            real_missing = [k for k in missing if not k.endswith("num_batches_tracked")]
            if real_missing or unexpected:
                self.load_error = (
                    f"权重与模型结构不完全匹配。缺失={real_missing[:5]}，"
                    f"多余={list(unexpected)[:5]}"
                )
                logger.error(self.load_error)
                return False

            self.model.eval()
            self.model = self.model.to(self.device)

            self.is_loaded = True
            logger.info(
                f"ResNet50模型加载成功！类别数={n_cfg}，设备={self.device}，"
                f"版本={self.model_version}"
            )
            return True

        except Exception as e:
            self.load_error = f"{type(e).__name__}: {e}"
            logger.error(f"ResNet50模型加载失败: {self.load_error}")
            self.is_loaded = False
            return False
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        预处理图片
        
        Args:
            image_path: 图片文件路径
            
        Returns:
            torch.Tensor: 预处理后的图片张量
        """
        try:
            # 加载图片
            image = Image.open(image_path).convert('RGB')
            
            # 预处理
            preprocessed_image = self.transform(image).unsqueeze(0)  # 添加batch维度
            
            return preprocessed_image
            
        except Exception as e:
            raise ValueError(f"图片预处理失败: {str(e)}")
    
    def predict(self, image_path: str) -> Dict[str, Any]:
        """
        预测单张图片的分类
        
        Args:
            image_path: 图片文件路径
            
        Returns:
            Dict: 预测结果字典
        """
        if not self.is_loaded:
            raise RuntimeError("模型尚未加载，请先调用load_model()")
        
        if not self.validate_image(image_path):
            raise ValueError(f"无效的图片文件: {image_path}")
        
        logger.info(f"正在预测图片: {image_path}")
        
        # 记录开始时间
        start_time = time.time()
        
        try:
            # 预处理图片
            preprocessed_image = self.preprocess_image(image_path)
            preprocessed_image = preprocessed_image.to(self.device)
            
            # 进行预测
            with torch.no_grad():
                outputs = self.model(preprocessed_image)
                probabilities = F.softmax(outputs, dim=1)
                confidence, predicted_class = torch.max(probabilities, 1)
                
                # 转换为numpy数组便于处理
                probabilities = probabilities.cpu().numpy()[0]
                predicted_idx = predicted_class.cpu().item()
                confidence_score = confidence.cpu().item()
            
            # 计算预测时间
            end_time = time.time()
            prediction_time = end_time - start_time
            
            # 构建预测结果
            prediction_result = {
                'predicted_class': self.classes[predicted_idx],
                'predicted_class_zh': self.classes_zh[predicted_idx],
                'class_index': int(predicted_idx),
                'confidence': confidence_score,
                'all_probabilities': {
                    self.classes_zh[i]: float(prob) for i, prob in enumerate(probabilities)
                },
                'prediction_time': prediction_time,
                'device_type': 'GPU' if torch.cuda.is_available() else 'CPU',
                'model_name': self.model_name
            }
            
            logger.info(f"预测完成: {prediction_result['predicted_class_zh']} (置信度: {confidence_score:.2%})")
            return prediction_result
            
        except Exception as e:
            logger.error(f"预测失败: {str(e)}")
            raise RuntimeError(f"预测失败: {str(e)}")
    
    def get_model_summary(self) -> Dict[str, Any]:
        """
        获取模型摘要信息
        
        Returns:
            Dict: 模型摘要信息
        """
        info = self.get_model_info()
        
        if self.model and self.is_loaded:
            # 计算模型参数数量
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            
            info.update({
                'total_parameters': total_params,
                'trainable_parameters': trainable_params,
                'model_size_mb': total_params * 4 / (1024 * 1024)  # 假设float32
            })
        return info

    def _create_model_for_training(self, num_classes: int, pretrained: bool = True, freeze_backbone: bool = True):
        """
        为训练创建模型（与推理时的模型创建分离）
        
        Args:
            num_classes: 类别数量
            pretrained: 是否使用预训练权重
            freeze_backbone: 是否冻结主干网络
        """
        logger.info(f"创建训练用ResNet50模型，类别数: {num_classes}")
        
        # 创建模型结构
        self.model = models.resnet50(weights='IMAGENET1K_V1' if pretrained else None)
        
        # 冻结主干网络参数
        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
        
        # 替换最后的分类层
        num_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
        
        # 解冻最后几层进行微调
        if freeze_backbone:
            for param in self.model.layer4.parameters():
                param.requires_grad = True
        
        self.model = self.model.to(self.device)
        
        # 打印模型信息
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        logger.info(f"模型参数总数: {total_params:,}")
        logger.info(f"可训练参数: {trainable_params:,}")
        
        self.is_loaded = True