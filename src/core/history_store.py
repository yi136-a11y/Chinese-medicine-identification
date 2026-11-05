# -*- coding: utf-8 -*-
"""
识别历史持久化模块（SQLite）
============================

设计要点
--------
1. 只用标准库 sqlite3，零新增依赖。
2. **不依赖 PySide6**，可脱离 GUI 独立单元测试。
3. 全部使用参数化 SQL（``?`` 占位符），不做字符串拼接，防注入。
4. 只保存图片路径与预测元信息，**不保存图片副本**。
5. 任何数据库异常都向上抛出明确信息，由界面层决定如何提示，
   绝不"假装保存成功"。
6. 记录落盘（默认 artifacts/gui_runtime/history.db），进程重启后仍在。

表结构::

    prediction_history(
        id, created_at, image_path, image_name,
        predicted_class, class_index, confidence,
        model_name, model_version, status,
        error_message, elapsed_ms
    )
"""

from __future__ import annotations

import os
import sqlite3
import threading
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS prediction_history (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL,
    image_path      TEXT    NOT NULL,
    image_name      TEXT    NOT NULL,
    predicted_class TEXT    NOT NULL,
    class_index     INTEGER NOT NULL,
    confidence      REAL    NOT NULL,
    model_name      TEXT    NOT NULL,
    model_version   TEXT    NOT NULL DEFAULT '',
    status          TEXT    NOT NULL,
    error_message   TEXT    NOT NULL DEFAULT '',
    elapsed_ms      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_hist_time  ON prediction_history(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_hist_class ON prediction_history(predicted_class);
"""

FIELDS = [
    "id", "created_at", "image_path", "image_name", "predicted_class",
    "class_index", "confidence", "model_name", "model_version",
    "status", "error_message", "elapsed_ms",
]


@dataclass
class HistoryRecord:
    """一条识别记录。"""
    created_at: str
    image_path: str
    image_name: str
    predicted_class: str
    class_index: int
    confidence: float
    model_name: str
    model_version: str = ""
    status: str = "success"
    error_message: str = ""
    elapsed_ms: int = 0
    id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class HistoryStoreError(RuntimeError):
    """历史存储层异常。"""


class HistoryStore:
    """识别历史存储。

    参数
    ----
    db_path : str
        数据库文件路径。传 ``":memory:"`` 可用于单元测试。
    """

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.available = False
        self.init_error = ""
        self._lock = threading.Lock()
        self._init_db()

    # ------------------------------------------------------------------
    # 初始化
    # ------------------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        if self.db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(self.db_path)), exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        try:
            with self._connect() as conn:
                conn.executescript(SCHEMA)
                conn.commit()
            self.available = True
        except Exception as exc:  # pragma: no cover
            self.available = False
            self.init_error = f"{type(exc).__name__}: {exc}"

    def ensure_available(self) -> None:
        if not self.available:
            raise HistoryStoreError(
                f"历史数据库不可用（{self.db_path}）：{self.init_error or '未知原因'}"
            )

    # ------------------------------------------------------------------
    # 写入
    # ------------------------------------------------------------------
    def add(self, rec: HistoryRecord) -> int:
        """新增一条记录，返回自增 id。

        只接受真实预测结果。调用方不得构造虚构数据。
        """
        self.ensure_available()
        if not isinstance(rec, HistoryRecord):
            raise TypeError("add() 需要 HistoryRecord 实例")

        sql = """
        INSERT INTO prediction_history
            (created_at, image_path, image_name, predicted_class, class_index,
             confidence, model_name, model_version, status, error_message, elapsed_ms)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        params = (
            rec.created_at or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            rec.image_path,
            rec.image_name,
            rec.predicted_class,
            int(rec.class_index),
            float(rec.confidence),
            rec.model_name,
            rec.model_version or "",
            rec.status,
            rec.error_message or "",
            int(rec.elapsed_ms or 0),
        )
        try:
            with self._lock, self._connect() as conn:
                cur = conn.execute(sql, params)
                conn.commit()
                return int(cur.lastrowid)
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"写入历史记录失败: {exc}") from exc

    # ------------------------------------------------------------------
    # 查询
    # ------------------------------------------------------------------
    def _rows_to_dicts(self, rows) -> List[Dict[str, Any]]:
        out = []
        for r in rows:
            d = {k: r[k] for k in r.keys()}
            out.append(d)
        return out

    def query(self, limit: int = 100, offset: int = 0) -> List[Dict[str, Any]]:
        """按时间倒序查询最近记录。"""
        self.ensure_available()
        limit = max(1, min(int(limit), 1000))
        offset = max(0, int(offset))
        sql = """
        SELECT * FROM prediction_history
        ORDER BY datetime(created_at) DESC, id DESC
        LIMIT ? OFFSET ?
        """
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, (limit, offset)).fetchall()
            return self._rows_to_dicts(rows)
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"查询历史记录失败: {exc}") from exc

    def search(self, keyword: str, limit: int = 100) -> List[Dict[str, Any]]:
        """按中文类别模糊搜索（参数化 LIKE，转义通配符）。"""
        self.ensure_available()
        kw = (keyword or "").strip()
        if not kw:
            return self.query(limit=limit)

        limit = max(1, min(int(limit), 1000))
        # 转义 LIKE 特殊字符，避免用户输入 % _ 影响语义
        escaped = kw.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        pattern = f"%{escaped}%"
        sql = """
        SELECT * FROM prediction_history
        WHERE predicted_class LIKE ? ESCAPE '\\'
           OR image_name      LIKE ? ESCAPE '\\'
        ORDER BY datetime(created_at) DESC, id DESC
        LIMIT ?
        """
        try:
            with self._connect() as conn:
                rows = conn.execute(sql, (pattern, pattern, limit)).fetchall()
            return self._rows_to_dicts(rows)
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"搜索历史记录失败: {exc}") from exc

    def get(self, record_id: int) -> Optional[Dict[str, Any]]:
        """获取指定记录详情。"""
        self.ensure_available()
        sql = "SELECT * FROM prediction_history WHERE id = ?"
        try:
            with self._connect() as conn:
                row = conn.execute(sql, (int(record_id),)).fetchone()
            return {k: row[k] for k in row.keys()} if row else None
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"读取记录失败: {exc}") from exc

    def count(self) -> int:
        """总记录数。"""
        self.ensure_available()
        try:
            with self._connect() as conn:
                row = conn.execute("SELECT COUNT(*) AS c FROM prediction_history").fetchone()
            return int(row["c"])
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"统计记录失败: {exc}") from exc

    def distinct_classes(self) -> List[str]:
        """已出现过的类别（供搜索建议）。"""
        self.ensure_available()
        sql = "SELECT DISTINCT predicted_class FROM prediction_history ORDER BY predicted_class"
        try:
            with self._connect() as conn:
                rows = conn.execute(sql).fetchall()
            return [r["predicted_class"] for r in rows]
        except sqlite3.Error as exc:
            raise HistoryStoreError(f"读取类别失败: {exc}") from exc


# ----------------------------------------------------------------------
# 便捷构造：从预测结果字典生成记录
# ----------------------------------------------------------------------
def record_from_prediction(result: Dict[str, Any],
                           image_path: str,
                           model_version: str = "") -> HistoryRecord:
    """把 ResNet50Model.predict() 的返回值转成 HistoryRecord。

    字段全部来自真实预测结果，不做任何臆造。
    """
    predicted_zh = result.get("predicted_class_zh") or result.get("predicted_class") or ""
    elapsed_s = result.get("prediction_time", 0) or 0
    return HistoryRecord(
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        image_path=os.path.abspath(image_path),
        image_name=os.path.basename(image_path),
        predicted_class=str(predicted_zh),
        class_index=int(result.get("class_index", -1)),
        confidence=float(result.get("confidence", 0.0)),
        model_name=str(result.get("model_name", "")),
        model_version=model_version,
        status="success",
        error_message="",
        elapsed_ms=int(round(float(elapsed_s) * 1000)),
    )


def failed_record(image_path: str, error: str, model_name: str = "",
                  model_version: str = "") -> HistoryRecord:
    """构造一条失败记录。"""
    return HistoryRecord(
        created_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        image_path=os.path.abspath(image_path) if image_path else "",
        image_name=os.path.basename(image_path) if image_path else "",
        predicted_class="(识别失败)",
        class_index=-1,
        confidence=0.0,
        model_name=model_name,
        model_version=model_version,
        status="failed",
        error_message=str(error)[:1000],
        elapsed_ms=0,
    )
