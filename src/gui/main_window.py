"""
主窗口 - 重构后的GUI主界面
"""

import sys
import os
import time
import logging
from datetime import datetime
from typing import Optional, Dict, Any

from PySide6.QtWidgets import (QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, 
                               QLabel, QPushButton, QFileDialog, QTextEdit, 
                               QProgressBar, QGroupBox, QComboBox, QSplitter,
                               QMessageBox, QFrame, QApplication, QDialog,
                               QScrollArea)
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtGui import QPixmap, QFont

from ..core.predictor import UniversalPredictor
from ..core.history_store import (
    HistoryStore, HistoryStoreError, record_from_prediction, failed_record,
)
from ..utils.config_loader import config_loader
from .history_panel import HistoryPanel

# 项目根目录（本文件在 <root>/src/gui/main_window.py）
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HISTORY_DB = os.path.join(PROJECT_ROOT, "artifacts", "gui_runtime", "history.db")


class ModelPreloadThread(QThread):
    """模型预加载线程类"""
    
    # 定义信号
    model_loaded = Signal(str, bool)  # 模型名称, 是否加载成功
    all_models_loaded = Signal()  # 所有模型加载完成
    
    def __init__(self, predictor: UniversalPredictor):
        super().__init__()
        self.predictor = predictor
        self.logger = logging.getLogger(__name__)
    
    def run(self):
        """在后台线程中预加载所有模型"""
        self.logger.info("开始预加载模型")
        try:
            available_models = self.predictor.get_available_models()
            self.logger.info(f"找到 {len(available_models)} 个可用模型")
            
            for model_info in available_models:
                model_name = model_info['name']
                self.logger.info(f"预加载模型: {model_name}")
                # 尝试加载模型
                success = self.predictor.load_model(model_name)
                # 发送模型加载完成信号
                self.model_loaded.emit(model_name, success)
            
            # 发送所有模型加载完成信号
            self.all_models_loaded.emit()
            self.logger.info("所有模型预加载完成")
        except Exception as e:
            self.logger.error(f"模型预加载过程中发生错误: {e}", exc_info=True)


class PredictionThread(QThread):
    """预测线程类"""
    
    # 定义信号
    prediction_finished = Signal(dict)
    error_occurred = Signal(str)
    
    def __init__(self, predictor: UniversalPredictor, image_path: str, model_name: str):
        super().__init__()
        self.predictor = predictor
        self.image_path = image_path
        self.model_name = model_name
        self.logger = logging.getLogger(__name__)
    
    def run(self):
        """在后台线程中运行预测"""
        self.logger.info(f"开始预测线程，图片: {self.image_path}，模型: {self.model_name}")
        try:
            # 记录开始时间
            start_time = time.time()
            
            # 执行预测
            result = self.predictor.predict(self.image_path, self.model_name)
            
            # 计算预测时间（如果模型没有返回）
            if 'prediction_time' not in result:
                end_time = time.time()
                result['prediction_time'] = end_time - start_time
            
            # 确保设备类型信息
            if 'device_type' not in result:
                result['device_type'] = 'CPU'
            
            self.logger.info("预测完成")
            self.prediction_finished.emit(result)
        except Exception as e:
            self.logger.error(f"预测过程中发生错误: {str(e)}", exc_info=True)
            self.error_occurred.emit(str(e))


class MainWindow(QMainWindow):
    """主窗口类 - 重构后的版本"""
    
    def __init__(self):
        super().__init__()
        self.logger = logging.getLogger(__name__)
        self.predictor = UniversalPredictor()
        self.current_image_path: Optional[str] = None
        self.prediction_thread: Optional[PredictionThread] = None
        self.model_preload_thread: Optional[ModelPreloadThread] = None
        self.app_config = None
        self._closing = False
        self._model_version = ""

        # 历史存储（SQLite，独立于 Qt）
        self.history_store: Optional[HistoryStore] = None
        try:
            self.history_store = HistoryStore(HISTORY_DB)
            if not self.history_store.available:
                self.logger.warning(
                    f"历史数据库不可用: {self.history_store.init_error}")
        except Exception as exc:
            self.logger.error(f"初始化历史数据库失败: {exc}")
            self.history_store = None
        
        self.logger.info("初始化主窗口")
        # 加载配置
        self._load_config()
        
        # 设置窗口
        self._setup_window()
        
        # 创建界面
        self._create_ui()
        
        # 连接信号
        self._connect_signals()
        
        # 初始化模型选择器
        self._initialize_models()
        
        # 预加载模型
        self._preload_models()
        self.logger.info("主窗口初始化完成")
    
    def _load_config(self):
        """加载应用配置"""
        self.logger.info("加载应用配置")
        self.app_config = config_loader.get_app_config()
        if not self.app_config:
            self.logger.warning("无法加载应用配置，使用默认配置")
            self.app_config = {
                'gui': {
                    'window': {'title': '🌿 18 类中药材识别系统', 'width': 1200, 'height': 800},
                    'supported_formats': ['.jpg', '.jpeg', '.png', '.bmp', '.tiff']
                }
            }
        else:
            self.logger.info("应用配置加载成功")
    
    def _setup_window(self):
        """设置窗口属性"""
        self.logger.info("设置窗口属性")
        window_config = self.app_config.get('gui', {}).get('window', {})
        
        self.setWindowTitle(window_config.get('title', '🌿 18 类中药材识别系统'))
        self.setGeometry(100, 100, 
                        window_config.get('width', 1200), 
                        window_config.get('height', 800))
        self.setMinimumSize(800, 600)
        self.setAcceptDrops(True)
        
        # 应用样式
        self._apply_styles()
        self.logger.info("窗口属性设置完成")
    
    def _apply_styles(self):
        """应用自定义样式"""
        self.logger.debug("应用自定义样式")
        theme = self.app_config.get('gui', {}).get('theme', {})
        
        primary_color = theme.get('primary_color', '#3498db')
        secondary_color = theme.get('secondary_color', '#2980b9')
        success_color = theme.get('success_color', '#27ae60')
        error_color = theme.get('error_color', '#e74c3c')
        
        self.setStyleSheet(f"""
            QMainWindow {{
                background-color: #f5f5f5;
            }}
            
            QGroupBox {{
                font-size: 14px;
                font-weight: bold;
                color: #2c3e50;
                border: 2px solid #bdc3c7;
                border-radius: 8px;
                margin-top: 1ex;
                padding-top: 10px;
            }}
            
            QGroupBox::title {{
                subcontrol-origin: margin;
                left: 10px;
                padding: 0 5px 0 5px;
            }}
            
            QPushButton {{
                background-color: {primary_color};
                color: white;
                border: none;
                padding: 10px 20px;
                font-size: 14px;
                font-weight: bold;
                border-radius: 6px;
                min-height: 20px;
            }}
            
            QPushButton:hover {{
                background-color: {secondary_color};
            }}
            
            QPushButton:pressed {{
                background-color: #21618c;
            }}
            
            QPushButton:disabled {{
                background-color: #bdc3c7;
                color: #7f8c8d;
            }}
            
            QComboBox {{
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                padding: 8px;
                font-size: 14px;
                background-color: white;
            }}
            
            QComboBox:focus {{
                border-color: {primary_color};
            }}
            
            QLabel#imageLabel {{
                border: 2px dashed #bdc3c7;
                border-radius: 8px;
                background-color: white;
                text-align: center;
                color: #7f8c8d;
                font-size: 16px;
            }}
            
            QTextEdit {{
                border: 1px solid #bdc3c7;
                border-radius: 6px;
                padding: 8px;
                font-family: 'Consolas', 'Monaco', monospace;
                font-size: 12px;
                background-color: white;
            }}
            
            QProgressBar {{
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                text-align: center;
                font-weight: bold;
            }}
            
            QProgressBar::chunk {{
                background-color: {success_color};
                border-radius: 4px;
            }}
        """)
    
    def _create_ui(self):
        """创建用户界面"""
        self.logger.info("创建用户界面")
        # 创建中央窗口部件
        self.central_widget = QWidget()
        self.setCentralWidget(self.central_widget)
        
        # 主布局
        self.main_layout = QVBoxLayout(self.central_widget)
        self.main_layout.setSpacing(15)
        self.main_layout.setContentsMargins(20, 20, 20, 20)
        
        # 标题
        self._create_title()
        
        # 创建分割器
        self.splitter = QSplitter(Qt.Horizontal)
        self.main_layout.addWidget(self.splitter)
        
        # 左右面板
        self._create_left_panel()
        self._create_right_panel()
        
        # 状态栏
        self._create_status_bar()
        self.logger.info("用户界面创建完成")
    
    def _create_title(self):
        """创建标题"""
        self.logger.debug("创建标题")
        title_label = QLabel("🌿 18 类中药材识别系统")
        title_label.setAlignment(Qt.AlignCenter)
        title_font = QFont()
        title_font.setPointSize(22)
        title_font.setBold(True)
        title_label.setFont(title_font)
        title_label.setStyleSheet("color: #2c3e50; margin: 10px 0;")
        self.main_layout.addWidget(title_label)
    
    def _create_left_panel(self):
        """创建左侧面板"""
        self.logger.debug("创建左侧面板")
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)
        
        # 图片显示区域
        image_group = QGroupBox("📷 图片预览")
        image_layout = QVBoxLayout(image_group)
        
        # 图片显示标签
        self.image_label = QLabel()
        self.image_label.setObjectName("imageLabel")
        self.image_label.setMinimumSize(400, 400)
        self.image_label.setScaledContents(True)
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setText("点击下方按钮选择图片\n\n或直接将图片拖入窗口\n\n支持格式: JPG, PNG, BMP, TIFF")
        
        image_layout.addWidget(self.image_label)
        
        # 选择图片按钮
        self.select_button = QPushButton("📁 选择图片")
        self.select_button.setMinimumHeight(40)
        image_layout.addWidget(self.select_button)
        
        left_layout.addWidget(image_group)
        self.splitter.addWidget(left_panel)
    
    def _create_right_panel(self):
        """创建右侧面板"""
        self.logger.debug("创建右侧面板")
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)
        right_layout.setSpacing(12)
        right_layout.setContentsMargins(0, 0, 6, 0)
        
        # 模型选择区域
        self._create_model_selector(right_layout)
        
        # 预测控制区域
        self._create_prediction_control(right_layout)
        
        # 结果显示区域
        self._create_result_display(right_layout)

        # 识别历史查询区域（老师要求的"结果查询"）
        self.history_panel = HistoryPanel(self.history_store)
        self.history_panel.record_activated.connect(self.on_history_activated)
        right_layout.addWidget(self.history_panel)
        # 占满剩余空间，避免窗口变高时下方出现大片空白
        right_layout.addStretch(1)

        # 右侧整体放入滚动区：窗口高度不足时改为纵向滚动，
        # 不再压缩表格/提示文字，解决“识别记录”左下角文字重叠问题。
        self.right_scroll = QScrollArea()
        self.right_scroll.setWidgetResizable(True)
        self.right_scroll.setFrameShape(QFrame.NoFrame)
        self.right_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.right_scroll.setWidget(right_panel)

        self.splitter.addWidget(self.right_scroll)
        self.splitter.setSizes([560, 640])
        # 初始加载历史
        self.history_panel.refresh()
    
    def _create_model_selector(self, parent_layout):
        """创建模型选择器"""
        self.logger.debug("创建模型选择器")
        model_group = QGroupBox("🎯 模型选择")
        model_layout = QVBoxLayout(model_group)
        
        # 模型选择下拉框
        model_selection_layout = QHBoxLayout()
        model_selection_layout.addWidget(QLabel("选择模型:"))
        
        self.model_combo = QComboBox()
        self.model_combo.setMinimumHeight(28)  # 调整为更合适的高度
        model_selection_layout.addWidget(self.model_combo)
        
        model_layout.addLayout(model_selection_layout)
        
        # 模型信息显示
        self.model_info_label = QLabel("请选择模型")
        self.model_info_label.setStyleSheet("color: #7f8c8d; font-size: 12px; padding: 5px;")
        self.model_info_label.setWordWrap(True)
        model_layout.addWidget(self.model_info_label)
        
        parent_layout.addWidget(model_group)
    
    def _create_prediction_control(self, parent_layout):
        """创建预测控制区域"""
        self.logger.debug("创建预测控制区域")
        control_group = QGroupBox("🚀 预测控制")
        control_layout = QVBoxLayout(control_group)
        
        # 预测按钮
        self.predict_button = QPushButton("🚀 开始预测")
        self.predict_button.setMinimumHeight(50)
        self.predict_button.setEnabled(False)
        self.predict_button.setStyleSheet("""
            QPushButton {
                background-color: #e74c3c;
                font-size: 18px;
                font-weight: bold;
            }
            QPushButton:hover {
                background-color: #c0392b;
            }
            QPushButton:pressed {
                background-color: #a93226;
            }
        """)
        control_layout.addWidget(self.predict_button)
        
        # 进度条 - 始终占用固定布局空间，通过透明度来控制显示
        self.progress_bar = QProgressBar()
        self.progress_bar.setFixedHeight(25)  # 固定高度，始终占用空间
        # 初始状态：透明但占用空间
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background: transparent;
                border: none;
                color: transparent;
            }
            QProgressBar::chunk {
                background: transparent;
            }
        """)
        self.progress_bar.setTextVisible(False)
        control_layout.addWidget(self.progress_bar)
        
        # 状态标签
        self.status_label = QLabel("📝 就绪")
        self.status_label.setStyleSheet("color: #27ae60; font-size: 14px; font-weight: bold;")
        control_layout.addWidget(self.status_label)
        
        parent_layout.addWidget(control_group)
    
    def _create_result_display(self, parent_layout):
        """创建结果显示区域"""
        self.logger.debug("创建结果显示区域")
        result_group = QGroupBox("📊 预测结果")
        result_layout = QVBoxLayout(result_group)
        
        self.result_text = QTextEdit()
        self.result_text.setMaximumHeight(180)
        self.result_text.setMinimumHeight(120)
        self.result_text.setPlainText("等待预测结果...")
        
        result_layout.addWidget(self.result_text)

        # 模型评估产物查看（复用正式训练结果，不重新训练/评估）
        eval_row = QHBoxLayout()
        self.curves_btn = QPushButton("📈 训练曲线")
        self.curves_btn.clicked.connect(
            lambda: self._show_eval_image("train_curves.png", "训练曲线"))
        eval_row.addWidget(self.curves_btn)

        self.cm_btn = QPushButton("🔢 混淆矩阵")
        self.cm_btn.clicked.connect(
            lambda: self._show_eval_image("evaluation/confusion_matrix.png", "混淆矩阵"))
        eval_row.addWidget(self.cm_btn)

        eval_row.addStretch()
        self.eval_info_label = QLabel("固定测试集：Accuracy 94.84% | Macro F1 94.69% | 1,066 张")
        self.eval_info_label.setStyleSheet("color: #7f8c8d; font-size: 11px;")
        eval_row.addWidget(self.eval_info_label)

        result_layout.addLayout(eval_row)
        parent_layout.addWidget(result_group)
    
    def _show_eval_image(self, rel_path: str, title: str):
        """以独立窗口展示正式训练产物图片（只读复用，不重新生成）。"""
        path = os.path.join(PROJECT_ROOT, "artifacts", "full_training", rel_path)
        if not os.path.isfile(path):
            QMessageBox.warning(self, "图片不存在",
                                f"未找到正式训练产物：\n{path}\n\n"
                                f"请确认第五阶段训练产物未被移动或删除。")
            return

        dlg = QDialog(self)
        dlg.setWindowTitle(f"模型评估 - {title}")
        dlg.resize(1000, 780)
        layout = QVBoxLayout(dlg)

        info = QLabel(
            "以下为第五阶段在固定测试集（1,066 张）上的正式评估结果，"
            "非当前演示图片的预测结果。"
        )
        info.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        info.setWordWrap(True)
        layout.addWidget(info)

        scroll_area_label = QLabel()
        pix = QPixmap(path)
        if pix.isNull():
            scroll_area_label.setText(f"无法加载图片：{path}")
        else:
            scaled = pix.scaled(960, 680, Qt.KeepAspectRatio, Qt.SmoothTransformation)
            scroll_area_label.setPixmap(scaled)
        scroll_area_label.setAlignment(Qt.AlignCenter)
        layout.addWidget(scroll_area_label)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("关闭")
        close_btn.clicked.connect(dlg.accept)
        btn_row.addWidget(close_btn)
        layout.addLayout(btn_row)

        dlg.exec()

    def on_history_activated(self, rec: Dict[str, Any]):
        """双击历史记录：回显结果，并尝试重新显示原图。"""
        try:
            path = rec.get("image_path", "")
            if path and os.path.isfile(path):
                self.current_image_path = path
                self.display_image(path)
                self.bottom_status_label.setText(
                    f"📜 历史记录：{rec.get('predicted_class', '')} "
                    f"（{(rec.get('confidence') or 0) * 100:.2f}%）"
                )
            self.result_text.setPlainText(
                "📜 历史识别记录\n" + "=" * 46 + "\n\n"
                f"识别时间: {rec.get('created_at', '')}\n"
                f"图片名称: {rec.get('image_name', '')}\n"
                f"图片路径: {path}\n"
                f"预测类别: {rec.get('predicted_class', '')}\n"
                f"类别索引: {rec.get('class_index', '')}\n"
                f"置信度  : {(rec.get('confidence') or 0) * 100:.2f}%\n"
                f"模型    : {rec.get('model_name', '')} "
                f"({rec.get('model_version', '')})\n"
                f"状态    : {rec.get('status', '')}\n"
                f"耗时    : {rec.get('elapsed_ms', 0)} ms"
                + (f"\n错误信息: {rec.get('error_message', '')}"
                   if rec.get("error_message") else "")
            )
        except Exception as exc:
            self.logger.error(f"回显历史记录失败: {exc}", exc_info=True)
            QMessageBox.warning(self, "提示", f"显示历史记录时出错：{exc}")

    def _create_status_bar(self):
        """创建状态栏"""
        self.logger.debug("创建状态栏")
        status_frame = QFrame()
        status_layout = QHBoxLayout(status_frame)
        status_layout.setContentsMargins(0, 10, 0, 0)
        
        self.bottom_status_label = QLabel("📝 系统就绪")
        self.bottom_status_label.setStyleSheet("color: #27ae60; font-size: 12px;")
        status_layout.addWidget(self.bottom_status_label)
        
        status_layout.addStretch()
        
        # 版本信息
        version_label = QLabel("v3.0.0")
        version_label.setStyleSheet("color: #95a5a6; font-size: 10px;")
        status_layout.addWidget(version_label)
        
        self.main_layout.addWidget(status_frame)
    
    def _connect_signals(self):
        """连接信号和槽"""
        self.logger.info("连接信号和槽")
        self.select_button.clicked.connect(self.select_image)
        self.predict_button.clicked.connect(self.start_prediction)
        self.model_combo.currentTextChanged.connect(self.on_model_changed)
        self.logger.info("信号和槽连接完成")
    
    def _initialize_models(self):
        """初始化模型选择器"""
        self.logger.info("初始化模型选择器")
        try:
            available_models = self.predictor.get_available_models()
            self.logger.info(f"找到 {len(available_models)} 个可用模型")
            
            self.model_combo.clear()
            for model_info in available_models:
                display_text = f"{model_info['display_name']} ({model_info['architecture']})"
                self.model_combo.addItem(display_text, model_info['name'])
            
            if self.model_combo.count() > 0:
                # 设置默认模型
                models_config = config_loader.get_models_config()
                default_model = models_config.get('default_model', 'resnet50') if models_config else 'resnet50'
                self.logger.info(f"默认模型: {default_model}")
                
                # 查找默认模型的索引
                for i in range(self.model_combo.count()):
                    if self.model_combo.itemData(i) == default_model:
                        self.model_combo.setCurrentIndex(i)
                        break
                
                self.on_model_changed()
            else:
                self.model_info_label.setText("❌ 没有可用的模型")
                self.status_label.setText("❌ 没有可用的模型")
                self.logger.warning("没有可用的模型")
        
        except Exception as e:
            self.model_info_label.setText(f"❌ 模型初始化失败: {str(e)}")
            self.status_label.setText("❌ 模型初始化失败")
            self.logger.error(f"模型初始化失败: {str(e)}", exc_info=True)
    
    def _preload_models(self):
        """预加载所有模型"""
        self.logger.info("开始预加载所有模型")
        try:
            self.status_label.setText("🔄 正在预加载模型...")
            
            # 创建并启动模型预加载线程
            self.model_preload_thread = ModelPreloadThread(self.predictor)
            self.model_preload_thread.model_loaded.connect(self.on_model_loaded)
            self.model_preload_thread.all_models_loaded.connect(self.on_all_models_loaded)
            self.model_preload_thread.start()
        except Exception as e:
            self.status_label.setText(f"❌ 模型预加载启动失败: {str(e)}")
            self.logger.error(f"模型预加载启动失败: {str(e)}", exc_info=True)
    
    def on_model_loaded(self, model_name: str, success: bool):
        """模型加载完成的回调"""
        if success:
            self.logger.info(f"模型 {model_name} 预加载成功")
        else:
            self.logger.warning(f"模型 {model_name} 预加载失败")
    
    def on_all_models_loaded(self):
        """所有模型加载完成的回调"""
        self.status_label.setText("✅ 所有模型预加载完成")
        self.logger.info("所有模型预加载完成")
    
    def on_model_changed(self):
        """模型选择改变时的处理"""
        current_model_name = self.model_combo.currentData()
        self.logger.info(f"模型选择改变为: {current_model_name}")
        if not current_model_name:
            return
        
        try:
            # 获取模型配置
            model_config = config_loader.get_model_config(current_model_name)
            if model_config:
                n_cls = len(model_config.get('classes', []))
                info_text = f"📋 {model_config.get('description', '')}\n"
                info_text += f"🏗️ 架构: {model_config.get('architecture', '')}\n"
                info_text += f"📏 输入尺寸: {model_config.get('input_size', [224, 224])}\n"
                info_text += f"🎯 类别数: {n_cls}"
                self.model_info_label.setText(info_text)
            
            # 检查模型是否已加载
            if current_model_name in self.predictor.models and self.predictor.models[current_model_name].is_loaded:
                self.status_label.setText(f"✅ 模型已加载: {current_model_name}")
                self._model_version = getattr(
                    self.predictor.models[current_model_name], "model_version", "")
                # 如果有图片已选择，启用预测按钮
                if self.current_image_path:
                    self.predict_button.setEnabled(True)
            else:
                # 模型未加载，尝试加载（通常已在后台预加载完成）
                self.status_label.setText(f"🔄 正在加载模型: {current_model_name}")
                if self.predictor.load_model(current_model_name):
                    self.status_label.setText(f"✅ 模型已加载: {current_model_name}")
                    self._model_version = getattr(
                        self.predictor.models[current_model_name], "model_version", "")
                    if self.current_image_path:
                        self.predict_button.setEnabled(True)
                else:
                    inst = self.predictor.models.get(current_model_name)
                    reason = getattr(inst, "load_error", "") if inst else ""
                    self.status_label.setText(f"❌ 模型加载失败: {current_model_name}")
                    self.predict_button.setEnabled(False)
                    self.model_info_label.setText(
                        "❌ 模型加载失败\n" + (reason or "详情见 logs/app.log"))
                    QMessageBox.critical(
                        self, "模型加载失败",
                        f"无法加载模型「{current_model_name}」。\n\n"
                        f"原因：{reason or '未知（详见 logs/app.log）'}\n\n"
                        f"预测功能已被禁用，请检查模型文件与类别配置。")
        
        except Exception as e:
            self.status_label.setText(f"❌ 模型切换失败: {str(e)}")
            self.predict_button.setEnabled(False)
            self.logger.error(f"模型切换失败: {str(e)}", exc_info=True)
    
    def _supported_extensions(self):
        """返回当前配置支持的图片扩展名（小写）"""
        return [fmt.lower() for fmt in self.app_config.get('gui', {}).get(
            'supported_formats', ['.jpg', '.jpeg', '.png', '.bmp', '.tiff'])]

    def _handle_image_selected(self, file_path: str):
        """统一的选图后处理：显示图片、启用预测、清空旧结果"""
        self.current_image_path = file_path
        self.display_image(file_path)

        current_model_name = self.model_combo.currentData()
        if (current_model_name and self.predictor.models.get(current_model_name)
                and self.predictor.models[current_model_name].is_loaded):
            self.predict_button.setEnabled(True)
            self.bottom_status_label.setText(f"📷 已选择图片: {os.path.basename(file_path)}")
        else:
            self.bottom_status_label.setText(f"📷 已选择图片: {os.path.basename(file_path)}（模型加载中）")

        self.result_text.setPlainText("等待预测结果...")

    def dragEnterEvent(self, event):
        """拖入图片文件时接受拖放"""
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dropEvent(self, event):
        """拖放图片文件到窗口后加载显示"""
        urls = event.mimeData().urls()
        if not urls:
            return
        file_path = urls[0].toLocalFile()
        if not file_path or os.path.isdir(file_path):
            self.bottom_status_label.setText("⚠️ 拖入的不是图片文件")
            return
        ext = os.path.splitext(file_path)[1].lower()
        if ext not in self._supported_extensions():
            self.bottom_status_label.setText(f"⚠️ 不支持的图片格式: {ext or '(无扩展名)'}")
            return
        self.logger.info(f"拖放选择图片文件: {file_path}")
        self._handle_image_selected(file_path)

    def select_image(self):
        """选择图片文件"""
        self.logger.info("选择图片文件")
        supported_formats = self.app_config.get('gui', {}).get('supported_formats', ['.jpg', '.jpeg', '.png', '.bmp', '.tiff'])
        format_filter = "图片文件 ({});;所有文件 (*)".format(" ".join(f"*{fmt}" for fmt in supported_formats))
        
        file_dialog = QFileDialog()
        file_path, _ = file_dialog.getOpenFileName(
            self,
            "选择中药材图片",
            "",
            format_filter
        )
        
        if file_path:
            self.logger.info(f"选择了图片文件: {file_path}")
            self._handle_image_selected(file_path)
    
    def display_image(self, image_path: str):
        """显示选择的图片"""
        self.logger.debug(f"显示图片: {image_path}")
        try:
            pixmap = QPixmap(image_path)
            if not pixmap.isNull():
                # 缩放图片以适应标签大小
                scaled_pixmap = pixmap.scaled(
                    self.image_label.size(), 
                    Qt.KeepAspectRatio, 
                    Qt.SmoothTransformation
                )
                self.image_label.setPixmap(scaled_pixmap)
            else:
                self.image_label.setText("❌ 无法加载图片")
                self.logger.warning("无法加载图片")
        except Exception as e:
            self.image_label.setText(f"❌ 图片加载错误:\n{str(e)}")
            self.logger.error(f"图片加载错误: {str(e)}", exc_info=True)
    
    def start_prediction(self):
        """开始预测"""
        self.logger.info("开始预测")
        if not self.current_image_path:
            QMessageBox.warning(self, "警告", "请先选择图片！")
            self.logger.warning("未选择图片")
            return
        
        current_model_name = self.model_combo.currentData()
        if not current_model_name:
            QMessageBox.warning(self, "警告", "请先选择模型！")
            self.logger.warning("未选择模型")
            return
        
        # 禁用按钮，显示进度条
        self.predict_button.setEnabled(False)
        self.select_button.setEnabled(False)
        self.model_combo.setEnabled(False)
        
        # 显示进度条 - 恢复正常样式
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                border: 2px solid #bdc3c7;
                border-radius: 6px;
                text-align: center;
                font-weight: bold;
            }
            QProgressBar::chunk {
                background-color: #27ae60;
                border-radius: 4px;
            }
        """)
        self.progress_bar.setTextVisible(True)
        self.progress_bar.setRange(0, 0)  # 无限进度条
        
        self.status_label.setText("🔄 正在预测中...")
        self.result_text.setPlainText("正在预测，请稍候...")
        
        # 创建并启动预测线程
        self.prediction_thread = PredictionThread(self.predictor, self.current_image_path, current_model_name)
        self.prediction_thread.prediction_finished.connect(self.on_prediction_finished)
        self.prediction_thread.error_occurred.connect(self.on_prediction_error)
        self.prediction_thread.start()
        self.logger.info("预测线程已启动")
    
    def on_prediction_finished(self, result: Dict[str, Any]):
        """预测完成的回调"""
        self.logger.info("预测完成")
        # 恢复界面状态
        self.predict_button.setEnabled(True)
        self.select_button.setEnabled(True)
        self.model_combo.setEnabled(True)
        
        # 隐藏进度条 - 设置为透明
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background: transparent;
                border: none;
                color: transparent;
            }
            QProgressBar::chunk {
                background: transparent;
            }
        """)
        self.progress_bar.setTextVisible(False)
        
        # 显示结果
        self.display_result(result)
        self.status_label.setText("✅ 预测完成")

        # 写入识别历史（真实预测结果，不写死）
        self._save_history_success(result)

    def _save_history_success(self, result: Dict[str, Any]):
        """把真实预测结果写入 SQLite 历史库。"""
        if self.history_store is None or not self.history_store.available:
            self.history_panel.hint_label.setText(
                "⚠️ 历史数据库不可用，本次记录未保存")
            return
        try:
            rec = record_from_prediction(
                result, self.current_image_path or "", self._model_version)
            new_id = self.history_store.add(rec)
            self.logger.info(f"历史记录已保存 id={new_id}")
            self.history_panel.refresh()
        except Exception as exc:
            self.logger.error(f"保存历史记录失败: {exc}", exc_info=True)
            self.history_panel.hint_label.setText(f"⚠️ 历史保存失败：{exc}")
            QMessageBox.warning(self, "历史保存失败",
                                f"识别已完成，但历史记录保存失败：\n{exc}")

    def on_prediction_error(self, error_message: str):
        """预测错误的回调"""
        self.logger.error(f"预测错误: {error_message}")
        # 恢复界面状态
        self.predict_button.setEnabled(True)
        self.select_button.setEnabled(True)
        self.model_combo.setEnabled(True)
        
        # 隐藏进度条 - 设置为透明
        self.progress_bar.setStyleSheet("""
            QProgressBar {
                background: transparent;
                border: none;
                color: transparent;
            }
            QProgressBar::chunk {
                background: transparent;
            }
        """)
        self.progress_bar.setTextVisible(False)
        
        # 显示错误
        self.result_text.setPlainText(f"❌ 预测失败:\n{error_message}")
        self.status_label.setText("❌ 预测失败")

        # 记录失败状态（也来自真实异常）
        if self.history_store is not None and self.history_store.available:
            try:
                self.history_store.add(failed_record(
                    self.current_image_path or "", error_message,
                    "resnet50", self._model_version))
                self.history_panel.refresh()
            except Exception as exc:
                self.logger.error(f"写入失败记录时出错: {exc}")
        
        QMessageBox.critical(self, "预测错误", f"预测过程中发生错误:\n{error_message}")
    
    def display_result(self, result: Dict[str, Any]):
        """显示预测结果"""
        self.logger.info("显示预测结果")
        try:
            # 构建结果文本
            result_text = "🎯 预测结果\n"
            result_text += "=" * 50 + "\n\n"
            
            result_text += f"📋 预测类别: {result['predicted_class_zh']} ({result['predicted_class']})\n"
            result_text += f"🎯 置信度: {result['confidence']:.2%}\n"
            result_text += f"🤖 使用模型: {result.get('model_name', '未知')}\n\n"
            
            result_text += "📊 各类别概率:\n"
            result_text += "-" * 30 + "\n"
            
            # 按概率排序显示
            sorted_probs = sorted(
                result['all_probabilities'].items(), 
                key=lambda x: x[1], 
                reverse=True
            )
            
            for class_name_zh, prob in sorted_probs:
                # 添加图标表示最高概率
                icon = "🥇" if class_name_zh == result['predicted_class_zh'] else "  "
                result_text += f"{icon} {class_name_zh}: {prob:.2%}\n"
            
            result_text += "\n" + "=" * 50 + "\n"
            result_text += f"📷 图片文件: {os.path.basename(self.current_image_path)}\n"
            
            # 显示预测时间和设备信息
            if 'prediction_time' in result:
                result_text += f"⏰ 预测时间: {result['prediction_time']:.2f}秒\n"
            if 'device_type' in result:
                device_icon = "💻" if result['device_type'] == 'CPU' else "🚀"
                result_text += f"{device_icon} 计算设备: {result['device_type']}\n"
            
            # 添加完成时间
            current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            result_text += f"🕰️ 完成时间: {current_time}"
            
            self.result_text.setPlainText(result_text)
            
        except Exception as e:
            self.result_text.setPlainText(f"❌ 结果显示错误:\n{str(e)}")
            self.logger.error(f"结果显示错误: {str(e)}", exc_info=True)
    
    def closeEvent(self, event):
        """窗口关闭事件

        原实现直接用 QThread.terminate() 强杀线程，可能导致：
          - 线程仍在访问已被销毁的 Qt 对象（崩溃）；
          - 资源/显存未释放；
          - 残留 Python 进程。
        改为：先请求正常退出并等待；仅当超时仍未结束时，才记录日志后强杀。
        """
        self.logger.info("窗口关闭事件")
        self._closing = True

        # 断开信号，避免关闭过程中回调访问已销毁控件
        for th in (self.prediction_thread, self.model_preload_thread):
            if th is None:
                continue
            try:
                if th is self.prediction_thread:
                    th.prediction_finished.disconnect()
                    th.error_occurred.disconnect()
            except Exception:
                pass

        if self.model_preload_thread and self.model_preload_thread.isRunning():
            self.logger.info("等待模型预加载线程结束……")
            if not self.model_preload_thread.wait(5000):
                self.logger.warning("预加载线程 5s 未结束，强制终止")
                self.model_preload_thread.terminate()
                self.model_preload_thread.wait(2000)

        if self.prediction_thread and self.prediction_thread.isRunning():
            self.logger.info("预测进行中，等待其结束（最长 10s）……")
            if not self.prediction_thread.wait(10000):
                self.logger.warning("预测线程 10s 未结束，强制终止")
                self.prediction_thread.terminate()
                self.prediction_thread.wait(2000)

        # 释放模型显存
        try:
            self.predictor.unload_all_models()
        except Exception as exc:
            self.logger.warning(f"卸载模型时出错: {exc}")

        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

        event.accept()
        self.logger.info("窗口已关闭")


def main():
    """主函数"""
    # 设置日志记录器
    logging.basicConfig(
        level=logging.INFO,
        format='[%(asctime)s] %(levelname)s - %(name)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            logging.FileHandler('logs/app.log', encoding='utf-8'),
            logging.StreamHandler()
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info("应用程序启动")
    
    app = QApplication(sys.argv)
    
    # 设置应用程序信息
    app.setApplicationName("18 类中药材识别系统")
    app.setApplicationVersion("3.0.0")
    app.setOrganizationName("AI Assistant")
    
    # 创建主窗口
    try:
        window = MainWindow()
        window.show()
        
        # 运行应用
        logger.info("应用程序主循环开始")
        sys.exit(app.exec())
    
    except Exception as e:
        logger.error(f"应用程序启动失败: {str(e)}", exc_info=True)
        QMessageBox.critical(None, "启动错误", f"应用程序启动失败:\n{str(e)}")
        sys.exit(1)


if __name__ == "__main__":
    main()