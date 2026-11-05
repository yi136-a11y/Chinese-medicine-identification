"""
模型基类 - 定义所有模型的统一接口
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Any, Optional
import torch
from PIL import Image


class BaseModel(ABC):
    """模型基类，所有模型都应该继承此类"""
    
    def __init__(self, config: Dict[str, Any]):
        """
        初始化模型
        
        Args:
            config: 模型配置字典
        """
        self.config = config
        self.model_name = config.get('name', 'Unknown')
        self.model_file = config.get('model_file')
        self.input_size = config.get('input_size', [224, 224])
        self.classes = config.get('classes', [])
        self.classes_zh = config.get('classes_zh', [])
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.is_loaded = False
    
    @abstractmethod
    def load_model(self) -> bool:
        """
        加载模型
        
        Returns:
            bool: 是否加载成功
        """
        pass
    
    @abstractmethod
    def predict(self, image_path: str) -> Dict[str, Any]:
        """
        预测图片
        
        Args:
            image_path: 图片路径
            
        Returns:
            Dict: 预测结果字典
                {
                    'predicted_class': str,
                    'predicted_class_zh': str,
                    'confidence': float,
                    'all_probabilities': Dict[str, float],
                    'prediction_time': float,
                    'device_type': str,
                    'model_name': str
                }
        """
        pass
    
    @abstractmethod
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        图片预处理
        
        Args:
            image_path: 图片路径
            
        Returns:
            torch.Tensor: 预处理后的图片张量
        """
        pass
    
    def get_model_info(self) -> Dict[str, Any]:
        """
        获取模型信息
        
        Returns:
            Dict: 模型信息字典
        """
        return {
            'name': self.model_name,
            'description': self.config.get('description', ''),
            'architecture': self.config.get('architecture', ''),
            'input_size': self.input_size,
            'classes': self.classes,
            'classes_zh': self.classes_zh,
            'device': str(self.device),
            'is_loaded': self.is_loaded
        }
    
    def validate_image(self, image_path: str) -> bool:
        """
        验证图片是否有效
        
        Args:
            image_path: 图片路径
            
        Returns:
            bool: 图片是否有效
        """
        try:
            with Image.open(image_path) as img:
                img.verify()
            return True
        except Exception:
            return False
    
    def get_supported_formats(self) -> List[str]:
        """
        获取支持的图片格式
        
        Returns:
            List[str]: 支持的格式列表
        """
        return ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']


class ClassificationModel(BaseModel):
    """分类模型基类"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_type = "classification"


class DetectionModel(BaseModel):
    """检测模型基类"""
    
    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self.model_type = "detection"
    
    @abstractmethod
    def detect_objects(self, image_path: str) -> List[Dict[str, Any]]:
        """
        检测图片中的对象
        
        Args:
            image_path: 图片路径
            
        Returns:
            List[Dict]: 检测结果列表
        """
        pass