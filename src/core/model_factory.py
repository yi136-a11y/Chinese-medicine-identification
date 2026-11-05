"""
模型工厂 - 用于创建不同类型的模型实例
"""

from typing import Dict, Any, Optional
import logging
from .base_model import BaseModel

logger = logging.getLogger(__name__)


class ModelFactory:
    """模型工厂类，使用工厂模式创建模型实例"""
    
    _model_registry = {}
    
    @classmethod
    def register_model(cls, model_name: str, model_class: type):
        """
        注册模型类
        
        Args:
            model_name: 模型名称
            model_class: 模型类
        """
        cls._model_registry[model_name] = model_class
        logger.info(f"注册模型: {model_name} -> {model_class.__name__}")
    
    @classmethod
    def create_model(cls, model_name: str, config: Dict[str, Any]) -> Optional[BaseModel]:
        """
        创建模型实例
        
        Args:
            model_name: 模型名称
            config: 模型配置
            
        Returns:
            BaseModel: 模型实例，如果失败返回None
        """
        logger.info(f"创建模型实例: {model_name}")
        
        if model_name not in cls._model_registry:
            logger.error(f"未知的模型类型: {model_name}")
            return None
        
        try:
            model_class = cls._model_registry[model_name]
            logger.info(f"使用类 {model_class.__name__} 创建模型实例")
            model_instance = model_class(config)
            logger.info(f"成功创建模型实例: {model_name}")
            return model_instance
        except Exception as e:
            logger.error(f"创建模型实例失败 {model_name}: {str(e)}", exc_info=True)
            return None
    
    @classmethod
    def get_available_models(cls) -> list:
        """
        获取可用的模型列表
        
        Returns:
            list: 已注册的模型名称列表
        """
        models = list(cls._model_registry.keys())
        logger.info(f"可用模型列表: {models}")
        return models
    
    @classmethod
    def is_model_registered(cls, model_name: str) -> bool:
        """
        检查模型是否已注册
        
        Args:
            model_name: 模型名称
            
        Returns:
            bool: 是否已注册
        """
        is_registered = model_name in cls._model_registry
        logger.debug(f"模型 {model_name} 是否已注册: {is_registered}")
        return is_registered


def auto_register_models():
    """按配置自动注册可用模型

    原实现无条件 import 全部 5 个模型模块，导致：
      1. EfficientNet-B3 因缺少 timm 抛 ImportError；
      2. YOLOv11 因缺少 ultralytics 抛 ImportError；
      3. 即使 import 成功，后续预加载也会去加载不存在的权重，
         甚至触发 Ultralytics 自动下载。
    现改为先读 models_config.yaml，只导入 enabled=True 的模型。
    """
    logger.info("开始自动注册模型（按配置过滤）")

    # 延迟导入，避免 config_loader 与本模块的循环依赖
    try:
        from ..utils.config_loader import config_loader
        models_cfg = (config_loader.get_models_config() or {}).get("models", {})
    except Exception as exc:  # pragma: no cover
        logger.warning(f"读取模型配置失败，退回仅注册 ResNet50: {exc}")
        models_cfg = {}

    if not models_cfg:
        models_cfg = {"resnet50": {"enabled": True}}

    enabled = [n for n, c in models_cfg.items() if c.get("enabled", True)]
    logger.info(f"配置中启用的模型: {enabled}")

    # 模型名 -> (模块路径, 类名)
    registry_map = {
        "resnet50": ("..models.resnet50.model", "ResNet50Model"),
        "vgg16": ("..models.vgg16.model", "VGG16Model"),
        "vgg19": ("..models.vgg19.model", "VGG19Model"),
        "efficientnet_b3": ("..models.efficientnet_b3.model", "EfficientNetB3Model"),
        "yolov11": ("..models.yolov11.model", "YOLOv11ClassificationModel"),
    }

    import importlib

    for name in enabled:
        if name not in registry_map:
            logger.warning(f"未知模型配置项，跳过: {name}")
            continue
        module_path, class_name = registry_map[name]
        try:
            mod = importlib.import_module(module_path, package=__package__)
            cls = getattr(mod, class_name)
            ModelFactory.register_model(name, cls)
            logger.info(f"成功注册模型: {name}")
        except ImportError as exc:
            logger.warning(f"{name} 模型导入失败（依赖缺失）: {exc}")
        except AttributeError as exc:
            logger.warning(f"{name} 模块缺少类 {class_name}: {exc}")
        except Exception as exc:  # pragma: no cover
            logger.warning(f"{name} 模型注册异常: {exc}")

    logger.info(f"模型自动注册完成，已注册 {len(ModelFactory.get_available_models())} 个模型")


# 在模块导入时自动注册模型
auto_register_models()