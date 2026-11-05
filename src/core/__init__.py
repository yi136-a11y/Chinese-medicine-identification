"""
核心模块 - 包含基础类和接口
"""

from .base_model import BaseModel
from .model_factory import ModelFactory
from .predictor import UniversalPredictor

__all__ = ['BaseModel', 'ModelFactory', 'UniversalPredictor']