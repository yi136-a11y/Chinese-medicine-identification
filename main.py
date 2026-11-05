"""
中药材图像识别系统 - 桌面版入口（PySide6）

在项目根目录运行：python main.py
"""

import sys
import os
import logging

# 添加src目录到Python路径
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from src.utils.logger import setup_logger
from src.utils.config_loader import config_loader
from src.gui.main_window import main

if __name__ == "__main__":
    # 初始化日志系统
    app_config = config_loader.get_app_config()
    if app_config and 'logging' in app_config:
        log_config = app_config['logging']
        setup_logger(
            name="app",
            level=log_config.get('level', 'INFO'),
            log_file=log_config.get('file', 'logs/app.log')
        )
    else:
        # 默认日志配置
        setup_logger(name="app", level="INFO", log_file="logs/app.log")
    
    # 获取日志记录器
    logger = logging.getLogger("app")
    logger.info("中药材图像识别系统（桌面版）启动")
    
    main()