"""
配置文件加载器
"""

import yaml
import os
from typing import Dict, Any, Optional
import logging

from .logger import setup_logger_from_config,setup_logger

logger = logging.getLogger(__name__)


# 初始化日志记录器
app_config = None
try:
    with open(os.path.join("config", "app_config.yaml"), 'r', encoding='utf-8') as f:
        app_config = yaml.safe_load(f)
except Exception:
    pass

if app_config and 'logging' in app_config:
    setup_logger_from_config(__name__, app_config['logging'])
else:
    setup_logger(__name__)


class ConfigLoader:
    """配置文件加载器"""
    
    def __init__(self, config_dir: str = "config"):
        """
        初始化配置加载器
        
        Args:
            config_dir: 配置文件目录
        """
        self.config_dir = config_dir
        self._cache = {}
    
    def load_config(self, config_name: str) -> Optional[Dict[str, Any]]:
        """
        加载配置文件
        
        Args:
            config_name: 配置文件名（不含扩展名）
            
        Returns:
            Dict: 配置字典，如果失败返回None
        """
        if config_name in self._cache:
            return self._cache[config_name]
        
        config_file = os.path.join(self.config_dir, f"{config_name}.yaml")
        
        if not os.path.exists(config_file):
            logger.error(f"配置文件不存在: {config_file}")
            return None
        
        try:
            with open(config_file, 'r', encoding='utf-8') as f:
                config = yaml.safe_load(f)
            
            self._cache[config_name] = config
            logger.info(f"成功加载配置文件: {config_file}")
            return config
            
        except Exception as e:
            logger.error(f"加载配置文件失败 {config_file}: {str(e)}")
            return None
    
    def get_models_config(self) -> Optional[Dict[str, Any]]:
        """获取模型配置"""
        return self.load_config("models_config")
    
    def get_app_config(self) -> Optional[Dict[str, Any]]:
        """获取应用配置"""
        return self.load_config("app_config")
    
    def get_model_config(self, model_name: str) -> Optional[Dict[str, Any]]:
        """
        获取特定模型的配置
        
        Args:

        Returns:
            Dict: 模型配置字典
        """
        models_config = self.get_models_config()
        if not models_config:
            return None
        
        return models_config.get('models', {}).get(model_name)
    
    def clear_cache(self):
        """清空配置缓存"""
        self._cache.clear()
        logger.info("配置缓存已清空")


# 全局配置加载器实例
config_loader = ConfigLoader()