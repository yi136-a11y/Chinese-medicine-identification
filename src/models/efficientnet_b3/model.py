"""
EfficientNet-B3模型实现
"""

import os
import time
import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from typing import Dict, Any
import logging
import warnings


import timm

from ...core.base_model import ClassificationModel

logger = logging.getLogger(__name__)


class EfficientNetB3Model(ClassificationModel):
    """EfficientNet-B3 中药材图像分类模型（备用，未启用）"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化EfficientNet-B3模型
        
        Args:
            config: 模型配置字典
        """
        super().__init__(config)
        self.transform = None
        self._setup_transforms()
    
    def _setup_transforms(self):
        """设置图像预处理变换，与训练时保持一致"""
        # 使用与训练脚本相同的预处理方式
        self.transform = transforms.Compose([
            transforms.Resize(int(300 * 1.15)),  # 345
            transforms.CenterCrop(300),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
    
    def load_model(self) -> bool:
        """
        加载EfficientNet-B3模型
        
        Returns:
            bool: 是否加载成功
        """
        try:

                
            logger.info(f"正在加载EfficientNet-B3模型: {self.model_file}")
            
            if not os.path.exists(self.model_file):
                logger.error(f"模型文件不存在: {self.model_file}")
                return False
            
            # 创建模型结构
            self.model = timm.create_model('efficientnet_b3', pretrained=False, num_classes=len(self.classes))
            
            # 加载模型权重
            checkpoint = torch.load(self.model_file, map_location=self.device)
            
            # 处理不同的权重文件格式
            if 'model' in checkpoint:
                state_dict = checkpoint['model']
            elif 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # 加载权重
            self.model.load_state_dict(state_dict)
            
            # 设置为评估模式
            self.model.eval()
            self.model = self.model.to(self.device)
            
            self.is_loaded = True
            logger.info("EfficientNet-B3模型加载成功！")
            return True
            
        except Exception as e:
            logger.error(f"EfficientNet-B3模型加载失败: {str(e)}")
            self.is_loaded = False
            return False
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        预处理图片，与训练时保持一致
        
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
                # 使用与训练脚本相同的softmax方式
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                confidence, predicted_idx = torch.max(probabilities, 0)
                
                # 转换为numpy数组便于处理
                probabilities = probabilities.cpu().numpy()
                predicted_idx = predicted_idx.cpu().item()
                confidence_score = confidence.cpu().item()
            
            # 计算预测时间
            end_time = time.time()
            prediction_time = end_time - start_time
            
            # 构建预测结果
            prediction_result = {
                'predicted_class': self.classes[predicted_idx],
                'predicted_class_zh': self.classes_zh[predicted_idx],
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