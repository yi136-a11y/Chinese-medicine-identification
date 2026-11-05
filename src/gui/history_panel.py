# -*- coding: utf-8 -*-
"""
识别历史查询面板
================

只负责界面展示与交互，数据全部来自 HistoryStore（不依赖 Gui）。
支持：
  - 搜索框按中药材中文名 / 文件名模糊查询
  - 刷新按钮
  - 表格展示（时间 / 图片名称 / 预测类别 / 置信度 / 状态）
  - 空状态提示
  - 双击记录回显（原图不存在时明确提示，不崩溃）
"""

from __future__ import annotations

import logging
import os
from typing import Any, Dict, List, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QAbstractItemView,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from ..core.history_store import HistoryStore, HistoryStoreError

logger = logging.getLogger(__name__)

COLUMNS = ["识别时间", "图片名称", "预测类别", "置信度", "状态"]


class HistoryPanel(QGroupBox):
    """识别历史查询面板。"""

    # 双击记录时发出，携带整条记录字典
    record_activated = Signal(dict)

    def __init__(self, store: Optional[HistoryStore], parent=None):
        super().__init__("📜 识别记录", parent)
        self.store = store
        self._records: List[Dict[str, Any]] = []
        self._build_ui()
        self._set_store_state()

    # ------------------------------------------------------------------
    def _build_ui(self):
        layout = QVBoxLayout(self)
        layout.setSpacing(8)
        layout.setContentsMargins(8, 10, 8, 8)

        # 搜索行
        search_row = QHBoxLayout()
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("输入中药材名称搜索，例如：人参")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.returnPressed.connect(self.do_search)
        search_row.addWidget(self.search_edit, 1)

        self.search_btn = QPushButton("🔍 搜索")
        self.search_btn.clicked.connect(self.do_search)
        search_row.addWidget(self.search_btn)

        self.refresh_btn = QPushButton("🔄 刷新")
        self.refresh_btn.clicked.connect(self.refresh)
        search_row.addWidget(self.refresh_btn)

        layout.addLayout(search_row)

        # 表格
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setHorizontalHeaderLabels(COLUMNS)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setMinimumHeight(160)
        hh = self.table.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.Stretch)
        hh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.table.itemDoubleClicked.connect(self._on_row_double_clicked)
        layout.addWidget(self.table)

        # 状态提示
        self.hint_label = QLabel("")
        self.hint_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")
        self.hint_label.setWordWrap(True)
        layout.addWidget(self.hint_label)

    # ------------------------------------------------------------------
    def _set_store_state(self):
        """根据存储可用性调整控件状态。"""
        if self.store is None or not getattr(self.store, "available", False):
            err = getattr(self.store, "init_error", "") if self.store else "未初始化"
            self.search_btn.setEnabled(False)
            self.refresh_btn.setEnabled(False)
            self.table.setEnabled(False)
            self.hint_label.setText(f"⚠️ 历史功能不可用：{err}")
            self.hint_label.setStyleSheet("color: #c0392b; font-size: 12px;")
        else:
            self.search_btn.setEnabled(True)
            self.refresh_btn.setEnabled(True)
            self.table.setEnabled(True)
            self.hint_label.setStyleSheet("color: #7f8c8d; font-size: 12px;")

    # ------------------------------------------------------------------
    def refresh(self):
        """刷新最近记录。"""
        if not self._store_ok():
            return
        try:
            self._records = self.store.query(limit=200)
            self._fill_table(self._records)
            total = self.store.count()
            if total == 0:
                self.hint_label.setText("暂无识别记录（完成一次识别后会自动记录）")
            else:
                self.hint_label.setText(f"共 {total} 条记录，显示最近 {len(self._records)} 条")
        except HistoryStoreError as exc:
            self._show_error(str(exc))

    def do_search(self):
        """按关键字搜索。"""
        if not self._store_ok():
            return
        kw = self.search_edit.text().strip()
        try:
            self._records = self.store.search(kw, limit=200)
            self._fill_table(self._records)
            if not self._records:
                self.hint_label.setText(
                    f"未找到匹配「{kw}」的记录" if kw else "暂无识别记录"
                )
            else:
                self.hint_label.setText(f"搜索「{kw}」：命中 {len(self._records)} 条")
        except HistoryStoreError as exc:
            self._show_error(str(exc))

    # ------------------------------------------------------------------
    def _store_ok(self) -> bool:
        if self.store is None or not getattr(self.store, "available", False):
            self._show_error("历史数据库不可用，无法查询")
            return False
        return True

    def _show_error(self, msg: str):
        self.hint_label.setText(f"⚠️ {msg}")
        self.hint_label.setStyleSheet("color: #c0392b; font-size: 12px;")
        logger.error(f"历史面板错误: {msg}")

    def _fill_table(self, records: List[Dict[str, Any]]):
        self.table.setRowCount(0)
        if not records:
            self.table.setRowCount(1)
            item = QTableWidgetItem("（暂无记录）")
            item.setTextAlignment(Qt.AlignCenter)
            item.setForeground(QColor("#95a5a6"))
            self.table.setItem(0, 0, item)
            self.table.setSpan(0, 0, 1, len(COLUMNS))
            return

        self.table.setRowCount(len(records))
        for row, rec in enumerate(records):
            conf = rec.get("confidence", 0.0) or 0.0
            status = rec.get("status", "")
            values = [
                str(rec.get("created_at", "")),
                str(rec.get("image_name", "")),
                str(rec.get("predicted_class", "")),
                f"{conf * 100:.2f}%",
                "成功" if status == "success" else "失败",
            ]
            for col, val in enumerate(values):
                item = QTableWidgetItem(val)
                if col == 4 and status != "success":
                    item.setForeground(QColor("#c0392b"))
                self.table.setItem(row, col, item)

    # ------------------------------------------------------------------
    def _on_row_double_clicked(self, item: QTableWidgetItem):
        """双击记录，回显该条结果并提示原图是否可用。"""
        row = item.row()
        if row < 0 or row >= len(self._records):
            return
        rec = self._records[row]
        self.record_activated.emit(rec)

        path = rec.get("image_path", "")
        if not path:
            QMessageBox.information(self, "记录详情", "该记录没有保存图片路径。")
            return
        if not os.path.isfile(path):
            QMessageBox.warning(
                self, "原图不可用",
                f"原图已被移动或删除：\n{path}\n\n"
                f"仍可查看该次识别记录：\n"
                f"时间：{rec.get('created_at', '')}\n"
                f"类别：{rec.get('predicted_class', '')}\n"
                f"置信度：{(rec.get('confidence') or 0) * 100:.2f}%"
            )
