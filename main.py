"""
中药材图像识别系统 - 桌面版入口（PySide6）

在项目根目录运行：python main.py
"""

import sys
import os
import logging

# 无论从哪里启动，都以项目根目录作为工作目录，确保 config/ 与 artifacts/ 相对路径正确
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(PROJECT_ROOT)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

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