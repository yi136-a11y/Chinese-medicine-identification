"""
统一预测器 - 管理多个模型的预测
"""

from typing import Dict, Any, List, Optional
import logging
from .model_factory import ModelFactory
from .base_model import BaseModel
from ..utils.config_loader import config_loader

logger = logging.getLogger(__name__)


class UniversalPredictor:
    """统一预测器，支持多种模型"""
    
    def __init__(self):
        """初始化预测器"""
        self.models: Dict[str, BaseModel] = {}
        self.current_model_name: Optional[str] = None
        self.current_model: Optional[BaseModel] = None
        self._load_models_config()
        logger.info("预测器初始化完成")
    
    def _load_models_config(self):
        """加载模型配置"""
        self.models_config = config_loader.get_models_config()
        if not self.models_config:
            logger.error("无法加载模型配置文件")
            self.models_config = {}
        else:
            logger.info("成功加载模型配置")
    
    def get_available_models(self) -> List[Dict[str, Any]]:
        """
        获取可用的模型列表
        
        Returns:
            List[Dict]: 模型信息列表
        """
        available_models = []
        
        if not self.models_config:
            logger.warning("模型配置为空")
            return available_models
        
        models = self.models_config.get('models', {})
        logger.info(f"找到 {len(models)} 个模型配置")
        
        for model_name, model_config in models.items():
            # 检查模型是否启用
            if model_config.get('enabled', True):
                model_info = {
                    'name': model_name,
                    'display_name': model_config.get('name', model_name),
                    'description': model_config.get('description', ''),
                    'architecture': model_config.get('architecture', ''),
                    'model_type': model_config.get('model_type', 'classification'),
                    'is_loaded': model_name in self.models and self.models[model_name].is_loaded
                }
                available_models.append(model_info)
        
        logger.info(f"可用模型数量: {len(available_models)}")
        return available_models
    
    def load_model(self, model_name: str) -> bool:
        """
        加载指定模型
        
        Args:
            model_name: 模型名称
            
        Returns:
            bool: 是否加载成功
        """
        logger.info(f"开始加载模型: {model_name}")
        
        try:
            # 检查模型是否已加载
            if model_name in self.models and self.models[model_name].is_loaded:
                logger.info(f"模型 {model_name} 已经加载")
                self.current_model_name = model_name
                self.current_model = self.models[model_name]
                return True
            
            # 获取模型配置
            model_config = config_loader.get_model_config(model_name)
            if not model_config:
                logger.error(f"未找到模型配置: {model_name}")
                return False
            
            # 检查模型是否启用
            if not model_config.get('enabled', True):
                logger.error(f"模型 {model_name} 未启用")
                return False
            
            # 创建模型实例
            model_instance = ModelFactory.create_model(model_name, model_config)
            if not model_instance:
                logger.error(f"无法创建模型实例: {model_name}")
                return False
            
            # 加载模型
            logger.info(f"开始加载模型文件: {model_name}")
            if not model_instance.load_model():
                logger.error(f"模型加载失败: {model_name}")
                return False
            
            # 保存模型实例
            self.models[model_name] = model_instance
            self.current_model_name = model_name
            self.current_model = model_instance
            
            logger.info(f"模型 {model_name} 加载成功")
            return True
            
        except Exception as e:
            logger.error(f"加载模型 {model_name} 时发生异常: {str(e)}", exc_info=True)
            return False
    
    def switch_model(self, model_name: str) -> bool:
        """
        切换当前使用的模型
        
        Args:
            model_name: 模型名称
            
        Returns:
            bool: 是否切换成功
        """
        logger.info(f"切换模型: {model_name}")
        
        if model_name in self.models and self.models[model_name].is_loaded:
            self.current_model_name = model_name
            self.current_model = self.models[model_name]
            logger.info(f"切换到模型: {model_name}")
            return True
        else:
            # 尝试加载模型
            return self.load_model(model_name)
    
    def predict(self, image_path: str, model_name: Optional[str] = None) -> Dict[str, Any]:
        """
        使用指定模型进行预测
        
        Args:
            image_path: 图片路径
            model_name: 模型名称，如果为None则使用当前模型
            
        Returns:
            Dict: 预测结果
        """
        logger.info(f"开始预测，图片路径: {image_path}, 模型: {model_name}")
        
        # 确定使用的模型
        if model_name:
            if not self.switch_model(model_name):
                error_msg = f"无法切换到模型: {model_name}"
                logger.error(error_msg)
                raise RuntimeError(error_msg)
        elif not self.current_model:
            # 尝试加载默认模型
            default_model = self.models_config.get('default_model', 'resnet50')
            logger.info(f"使用默认模型: {default_model}")
            if not self.load_model(default_model):
                error_msg = "没有可用的模型"
                logger.error(error_msg)
                raise RuntimeError(error_msg)
        
        # 执行预测
        logger.info(f"使用模型 {self.current_model_name} 进行预测")
        result = self.current_model.predict(image_path)
        logger.info("预测完成")
        return result
    
    def get_current_model_info(self) -> Optional[Dict[str, Any]]:
        """
        获取当前模型信息
        
        Returns:
            Dict: 当前模型信息，如果没有模型则返回None
        """
        if self.current_model:
            return self.current_model.get_model_info()
        return None
    
    def unload_model(self, model_name: str) -> bool:
        """
        卸载指定模型
        
        Args:
            model_name: 模型名称
            
        Returns:
            bool: 是否卸载成功
        """
        if model_name in self.models:
            del self.models[model_name]
            
            # 如果卸载的是当前模型，清空当前模型
            if self.current_model_name == model_name:
                self.current_model_name = None
                self.current_model = None
            
            logger.info(f"模型 {model_name} 已卸载")
            return True
        
        logger.warning(f"模型 {model_name} 未找到")
        return False
    
    def unload_all_models(self):
        """卸载所有模型"""
        model_count = len(self.models)
        self.models.clear()
        self.current_model_name = None
        self.current_model = None
        logger.info(f"所有模型已卸载，共卸载 {model_count} 个模型")
    
    def get_prediction_history(self, limit: int = 100) -> List[Dict[str, Any]]:
        """获取预测历史

        实际数据保存在 SQLite（artifacts/gui_runtime/history.db），
        由 HistoryStore 统一管理。此方法保留为兼容接口，直接转发查询。

        Args:
            limit: 最多返回条数

        Returns:
            List[Dict]: 历史记录列表；存储不可用时返回空列表并记录错误
        """
        try:
            from .history_store import HistoryStore
            import os

            root = os.path.dirname(os.path.dirname(os.path.dirname(
                os.path.abspath(__file__))))
            db = os.path.join(root, "artifacts", "gui_runtime", "history.db")
            store = HistoryStore(db)
            if not store.available:
                logger.error(f"历史数据库不可用: {store.init_error}")
                return []
            return store.query(limit=limit)
        except Exception as exc:
            logger.error(f"读取预测历史失败: {exc}")
            return []