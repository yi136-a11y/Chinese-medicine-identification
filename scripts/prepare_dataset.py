# -*- coding: utf-8 -*-
"""
中药材数据集治理与可复现划分脚本
=====================================

本脚本只读原始数据集，不复制、不移动、不删除、不重新编码任何原始图片。
全部产物写入 --output-dir 指定的目录（默认位于项目内部 artifacts/ 下）。

主要功能
--------
1. 扫描原始数据根目录的「直接子目录」，排除项目代码目录与输出目录。
2. 用 Pillow 读取真实格式 / 尺寸 / 颜色模式，并强制完整解码以区分坏图。
3. 计算 SHA-256，识别文件内容完全一致的重复图片。
4. 区分同类别重复与跨类别重复（标签冲突，整组排除）。
5. 按类别分层、固定种子生成 train/val/test 划分清单（只生成清单，不搬运文件）。
6. 输出 dataset_report.md / class_summary.csv / image_inventory.csv /
   duplicates.csv / split_manifest.csv / split_manifest.json / summary.json

用法示例
--------
python scripts/prepare_dataset.py \
    --data-dir "D:\\desktop\\Chinese Medicine" \
    --output-dir "artifacts\\data_audit" \
    --seed 42 --train-ratio 0.72 --val-ratio 0.08 --test-ratio 0.20
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback
import warnings
from collections import Counter, defaultdict
from datetime import datetime

try:
    from PIL import Image, ImageFile, UnidentifiedImageError
except ImportError:  # pragma: no cover
    print("[FATAL] 缺少 Pillow，请使用项目已安装的环境运行。", file=sys.stderr)
    raise

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    from near_duplicate import find_near_duplicate_clusters
except ImportError:  # pragma: no cover
    find_near_duplicate_clusters = None

# 遇到被截断的图片时不要静默补全，以便如实识别为损坏文件
ImageFile.LOAD_TRUNCATED_IMAGES = False
# 避免超大图仅因像素数触发异常而中断统计
Image.MAX_IMAGE_PIXELS = None

SCRIPT_VERSION = "1.0.0"

IMAGE_EXTENSIONS = {
    ".jpg", ".jpeg", ".jpe", ".jfif",
    ".png", ".bmp", ".webp", ".tif", ".tiff", ".gif",
}

# 第一阶段已核验的 18 个类别，仅用于「核验」，不作为类别来源
EXPECTED_CLASSES = [
    "九层塔", "人参", "冬虫夏草", "干枸杞", "当归", "无花果",
    "柿蒂", "槐花", "灵芝", "罗汉果", "艾叶", "芦荟",
    "苍耳子", "车前草", "金钱草", "金银花", "陈皮", "黄芪",
]

# 明确排除的目录名（项目代码目录、常见产物目录）
EXCLUDED_DIR_NAMES = {
    "chinese_herbal_medicine_identification",
    "artifacts",
    "__pycache__",
    ".git",
    ".idea",
    ".vscode",
    "logs",
}

SPLITS = ("train", "val", "test")

STATUS_OK = "ok"
STATUS_CORRUPT = "corrupt"          # 能打开但解码失败（多为截断）
STATUS_UNRECOGNIZED = "unrecognized"  # 无法识别为图片
STATUS_ERROR = "error"              # 其他异常


# --------------------------------------------------------------------------
# 工具函数
# --------------------------------------------------------------------------
def sha256_of_file(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            block = f.read(chunk_size)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def stable_seed(seed: int, *parts: str) -> int:
    """基于 sha256 生成稳定种子，避免 Python 内置 hash() 的随机化。"""
    payload = "|".join([str(seed)] + list(parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def to_rel(path: str, root: str) -> str:
    return os.path.relpath(path, root).replace("\\", "/")


def fmt_bytes(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024 or unit == "GB":
            return f"{n:.1f} {unit}" if unit != "B" else f"{n} B"
        n /= 1024.0
    return f"{n:.1f} GB"


def pct(a: int, b: int) -> str:
    return f"{a / b * 100:.2f}%" if b else "-"


def progress(msg: str) -> None:
    print(msg, flush=True)


# --------------------------------------------------------------------------
# 1. 目录发现与排除
# --------------------------------------------------------------------------
def discover_classes(data_root: str, output_dir: str):
    """只枚举直接子目录；返回 (类别列表, 排除项说明)。"""
    excluded = []
    classes = []
    out_abs = os.path.abspath(output_dir)
    for name in sorted(os.listdir(data_root)):
        full = os.path.join(data_root, name)
        if not os.path.isdir(full):
            continue
        full_abs = os.path.abspath(full)
        if name in EXCLUDED_DIR_NAMES:
            excluded.append((name, "命中排除名单（项目/产物目录）"))
            continue
        # 输出目录可能被指定为数据根的直接子目录
        if out_abs == full_abs or out_abs.startswith(full_abs + os.sep):
            excluded.append((name, "输出目录所在的父目录"))
            continue
        classes.append(name)
    return classes, excluded


def check_path_relationship(data_root: str, output_dir: str, classes) -> dict:
    """确认输出目录与原始数据的路径关系，防止产物被当成类别数据。"""
    out_abs = os.path.abspath(output_dir)
    root_abs = os.path.abspath(data_root)
    inside_any_class = None
    for cls in classes:
        cls_abs = os.path.abspath(os.path.join(root_abs, cls))
        if out_abs == cls_abs or out_abs.startswith(cls_abs + os.sep):
            inside_any_class = cls
            break
    return {
        "data_root": root_abs,
        "output_dir": out_abs,
        "output_inside_data_root": out_abs.startswith(root_abs + os.sep) or out_abs == root_abs,
        "output_inside_class_dir": inside_any_class,
        "output_is_direct_child_of_root": os.path.dirname(out_abs) == root_abs,
        "safe": inside_any_class is None and out_abs != root_abs,
    }


# --------------------------------------------------------------------------
# 2. 单文件探测
# --------------------------------------------------------------------------
def probe_image(path: str) -> dict:
    """读取真实格式/尺寸/模式，并尝试完整解码。"""
    rec = {
        "detected_format": "",
        "width": None,
        "height": None,
        "mode": "",
        "status": STATUS_ERROR,
        "error": "",
        "fully_decoded": False,
    }
    try:
        with Image.open(path) as im:
            rec["detected_format"] = (im.format or "").upper()
            rec["width"], rec["height"] = im.size
            rec["mode"] = im.mode
            # 强制完整解码，暴露截断/损坏
            im.load()
            rec["fully_decoded"] = True
            rec["status"] = STATUS_OK
    except UnidentifiedImageError as exc:
        rec["status"] = STATUS_UNRECOGNIZED
        rec["error"] = f"无法识别图片格式: {exc}"
    except Exception as exc:  # OSError: truncated / 解码失败 等
        # 若已成功读取到头部信息，说明是解码阶段失败 → 损坏
        if rec["detected_format"]:
            rec["status"] = STATUS_CORRUPT
            rec["error"] = f"解码失败: {type(exc).__name__}: {exc}"
        else:
            rec["status"] = STATUS_ERROR
            rec["error"] = f"{type(exc).__name__}: {exc}"
    return rec


# --------------------------------------------------------------------------
# 3. 扫描
# --------------------------------------------------------------------------
def scan_dataset(data_root: str, classes):
    inventory = []
    non_image_files = []
    per_class_files = defaultdict(int)

    total_planned = 0
    for cls in classes:
        cls_dir = os.path.join(data_root, cls)
        for name in os.listdir(cls_dir):
            fp = os.path.join(cls_dir, name)
            if os.path.isfile(fp):
                total_planned += 1

    progress(f"[扫描] 待处理文件约 {total_planned} 个，开始读取……")

    processed = 0
    started = time.time()
    for cls in classes:
        cls_dir = os.path.join(data_root, cls)
        for name in sorted(os.listdir(cls_dir)):
            fp = os.path.join(cls_dir, name)
            if not os.path.isfile(fp):
                continue
            processed += 1
            ext = os.path.splitext(name)[1].lower()
            rel = to_rel(fp, data_root)

            if ext not in IMAGE_EXTENSIONS:
                non_image_files.append({
                    "relative_path": rel,
                    "absolute_path": fp,
                    "class_name": cls,
                    "file_size_bytes": os.path.getsize(fp),
                    "reason": f"扩展名 {ext or '(无)'} 不在图片格式白名单内",
                })
                continue

            per_class_files[cls] += 1
            try:
                st = os.stat(fp)
                size_bytes = st.st_size
                digest = sha256_of_file(fp)
            except Exception as exc:
                inventory.append({
                    "relative_path": rel,
                    "absolute_path": fp,
                    "class_name": cls,
                    "file_name": name,
                    "extension": ext,
                    "file_size_bytes": 0,
                    "sha256": "",
                    "detected_format": "",
                    "width": None,
                    "height": None,
                    "mode": "",
                    "min_edge": None,
                    "status": STATUS_ERROR,
                    "error": f"读取文件失败: {type(exc).__name__}: {exc}",
                    "fully_decoded": False,
                })
                progress(f"  [警告] 读取失败: {rel}")
                continue

            probe = probe_image(fp)
            inventory.append({
                "relative_path": rel,
                "absolute_path": fp,
                "class_name": cls,
                "file_name": name,
                "extension": ext,
                "file_size_bytes": size_bytes,
                "sha256": digest,
                "detected_format": probe["detected_format"],
                "width": probe["width"],
                "height": probe["height"],
                "mode": probe["mode"],
                "min_edge": min(probe["width"], probe["height"])
                if probe["width"] and probe["height"] else None,
                "status": probe["status"],
                "error": probe["error"],
                "fully_decoded": probe["fully_decoded"],
            })

            if processed % 500 == 0:
                elapsed = time.time() - started
                progress(f"  [进度] {processed}/{total_planned} "
                         f"({processed / total_planned * 100:.1f}%) 用时 {elapsed:.1f}s")

    progress(f"[扫描] 完成，共处理 {processed} 个文件，用时 {time.time() - started:.1f}s")
    return inventory, non_image_files, per_class_files


# --------------------------------------------------------------------------
# 4. 重复检测
# --------------------------------------------------------------------------
def detect_duplicates(inventory):
    """按 SHA-256 分组，区分同类别重复与跨类别重复。"""
    by_hash = defaultdict(list)
    for rec in inventory:
        if rec["status"] == STATUS_OK and rec["sha256"]:
            by_hash[rec["sha256"]].append(rec)

    groups = []
    gid = 0
    for digest, recs in sorted(by_hash.items(), key=lambda kv: min(r["relative_path"] for r in kv[1])):
        if len(recs) < 2:
            continue
        gid += 1
        recs_sorted = sorted(recs, key=lambda r: r["relative_path"])
        class_set = sorted({r["class_name"] for r in recs_sorted})
        cross_class = len(class_set) > 1
        group_id = f"D{gid:04d}"
        for i, r in enumerate(recs_sorted):
            r["duplicate_group_id"] = group_id
            r["group_size"] = len(recs_sorted)
            r["is_cross_class"] = cross_class
            r["is_representative"] = (i == 0)
        groups.append({
            "duplicate_group_id": group_id,
            "sha256": digest,
            "group_size": len(recs_sorted),
            "redundant_copies": len(recs_sorted) - 1,
            "classes": class_set,
            "is_cross_class": cross_class,
            "representative": recs_sorted[0]["relative_path"],
            "representative_class": recs_sorted[0]["class_name"],
            "members": [
                {
                    "relative_path": r["relative_path"],
                    "absolute_path": r["absolute_path"],
                    "class_name": r["class_name"],
                    "is_representative": i == 0,
                }
                for i, r in enumerate(recs_sorted)
            ],
        })

    return groups


# --------------------------------------------------------------------------
# 5. 决定哪些图片进入划分
# --------------------------------------------------------------------------
def select_split_candidates(inventory, groups):
    """为每条记录标注 exclusion_reason 与 in_split。"""
    for rec in inventory:
        rec["exclusion_reason"] = ""
        rec["in_split"] = False

    for g in groups:
        for m in g["members"]:
            pass

    for rec in inventory:
        if rec["status"] != STATUS_OK:
            rec["exclusion_reason"] = f"图片无效（{rec['status']}）"
            continue
        if rec.get("duplicate_group_id"):
            if rec.get("is_cross_class"):
                rec["exclusion_reason"] = "跨类别重复（标签冲突），整组排除"
                continue
            if not rec.get("is_representative"):
                rec["exclusion_reason"] = "同类别重复副本（保留代表文件）"
                continue
        rec["in_split"] = True

    return inventory


# --------------------------------------------------------------------------
# 6. 分层划分
# --------------------------------------------------------------------------
def allocate_counts(n: int, ratios, min_each: bool = True):
    """最大余数法分配，尽量贴近目标比例；n>=3 时保证每份至少 1 张。"""
    ideals = [n * r for r in ratios]
    counts = [int(math.floor(x)) for x in ideals]
    remainder = n - sum(counts)
    order = sorted(range(len(ratios)), key=lambda i: (-(ideals[i] - counts[i]), i))
    for i in order[:remainder]:
        counts[i] += 1

    if min_each and n >= len(ratios):
        guard = 0
        while min(counts) == 0 and guard < 10:
            guard += 1
            empty = counts.index(0)
            donor = max(range(len(counts)), key=lambda i: (counts[i], -i))
            if counts[donor] <= 1:
                break
            counts[donor] -= 1
            counts[empty] += 1

    return counts


def stratify_split(inventory, ratios, seed, cluster_map=None):
    """按类别分层、以「近似重复簇」为最小分配单位进行划分。

    cluster_map: relative_path -> cluster_id。同簇图片必定同集合，避免泄漏。
    返回 (split_map, warnings, per_class)。
    """
    ratios = list(ratios)
    cluster_map = cluster_map or {}
    by_class = defaultdict(list)
    for rec in inventory:
        if rec["in_split"]:
            by_class[rec["class_name"]].append(rec)

    split_map = {}
    warnings_list = []
    per_class = {}

    for cls in sorted(by_class):
        recs = sorted(by_class[cls], key=lambda r: r["relative_path"])
        n = len(recs)
        if n == 0:
            continue

        if n < 3:
            warnings_list.append(
                f"类别「{cls}」去重后仅 {n} 张，无法同时满足 train/val/test，"
                f"全部归入 train 并标注 insufficient_samples。"
            )
            for r in recs:
                split_map[r["relative_path"]] = "train"
            per_class[cls] = {
                "eligible": n, "train": n, "val": 0, "test": 0,
                "insufficient": True, "units": n,
            }
            continue

        # ---- 把记录聚成「分配单位」：无簇的图片各自成单位，同簇图片合成一个单位
        units = defaultdict(list)
        for r in recs:
            key = cluster_map.get(r["relative_path"]) or f"__single__{r['relative_path']}"
            units[key].append(r)
        unit_keys = sorted(units)

        counts = allocate_counts(n, ratios)
        if 0 in counts:
            warnings_list.append(
                f"类别「{cls}」按比例分配后仍出现空集合（n={n}），已强制调整。"
            )

        rng = random.Random(stable_seed(seed, cls))
        shuffled_keys = unit_keys[:]
        rng.shuffle(shuffled_keys)

        # 按目标数量装箱：单位整体放入，尽量贴近目标；优先 train
        targets = dict(zip(SPLITS, counts))
        placed = {k: 0 for k in SPLITS}
        assigned = {}
        order = ["train", "test", "val"]  # val 最少，最后放以免装不下

        for key in shuffled_keys:
            members = units[key]
            size = len(members)
            # 选择「放置后与该集合目标差距最小」的集合
            best_split, best_score = None, None
            for sp in order:
                if placed[sp] + size > targets[sp] and placed[sp] >= targets[sp]:
                    continue
                over = max(0, (placed[sp] + size) - targets[sp])
                score = over
                if best_score is None or score < best_score:
                    best_score, best_split = score, sp
            if best_split is None:
                best_split = min(SPLITS, key=lambda s: (placed[s] - targets[s], s))
            placed[best_split] += size
            for r in members:
                assigned[r["relative_path"]] = best_split

        split_map.update(assigned)

        actual = Counter(assigned[p] for p in assigned)
        per_class[cls] = {
            "eligible": n,
            "train": actual.get("train", 0),
            "val": actual.get("val", 0),
            "test": actual.get("test", 0),
            "insufficient": False,
            "units": len(unit_keys),
            "largest_unit": max(len(v) for v in units.values()),
        }

    return split_map, warnings_list, per_class


# --------------------------------------------------------------------------
# 7. 输出
# --------------------------------------------------------------------------
def write_csv(path, fieldnames, rows, encoding="utf-8-sig"):
    with open(path, "w", newline="", encoding=encoding) as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            writer.writerow(r)


def split_fingerprint(records) -> str:
    """对 (relative_path, split) 排序后求哈希，用于跨运行一致性校验。"""
    payload = "\n".join(
        f"{r['relative_path']}|{r['split']}"
        for r in sorted(records, key=lambda x: x["relative_path"])
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="中药材数据集治理与可复现划分（只读原始数据）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--data-dir", required=True, help="原始数据集根目录（只读）")
    parser.add_argument("--output-dir", required=True, help="分析产物输出目录")
    parser.add_argument("--seed", type=int, default=42, help="随机种子，默认 42")
    parser.add_argument("--train-ratio", type=float, default=0.72)
    parser.add_argument("--val-ratio", type=float, default=0.08)
    parser.add_argument("--test-ratio", type=float, default=0.20)
    parser.add_argument("--include-unknown-classes", action="store_true",
                        help="将不在期望清单中的类别也纳入划分（默认排除并告警）")
    parser.add_argument("--near-dup-threshold", type=int, default=6,
                        help="近似重复判定的 dHash 汉明距离阈值，0 表示关闭，默认 6")
    args = parser.parse_args(argv)

    t_start = time.time()

    # ---- 参数校验 -------------------------------------------------------
    ratios = [args.train_ratio, args.val_ratio, args.test_ratio]
    if any(r < 0 for r in ratios):
        print("[FATAL] 划分比例不能为负数。", file=sys.stderr)
        return 2
    if abs(sum(ratios) - 1.0) > 1e-9:
        print(f"[FATAL] 三个比例之和必须为 1.0，当前为 {sum(ratios):.6f} "
              f"({args.train_ratio} + {args.val_ratio} + {args.test_ratio})", file=sys.stderr)
        return 2

    data_root = os.path.abspath(args.data_dir)
    if not os.path.isdir(data_root):
        print(f"[FATAL] 数据目录不存在: {data_root}", file=sys.stderr)
        return 2

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    progress("=" * 72)
    progress("中药材数据集治理与可复现划分")
    progress(f"脚本版本 : {SCRIPT_VERSION}")
    progress(f"数据根目录: {data_root}")
    progress(f"输出目录  : {output_dir}")
    progress(f"随机种子  : {args.seed}")
    progress(f"划分比例  : train={args.train_ratio} val={args.val_ratio} test={args.test_ratio}")
    progress("=" * 72)

    # ---- 目录发现 -------------------------------------------------------
    classes, excluded_dirs = discover_classes(data_root, output_dir)
    path_check = check_path_relationship(data_root, output_dir, classes)

    progress(f"\n[目录] 识别到 {len(classes)} 个类别目录：")
    progress("       " + "、".join(classes))
    if excluded_dirs:
        progress("[目录] 已排除：")
        for name, reason in excluded_dirs:
            progress(f"       - {name}（{reason}）")

    class_warnings = []
    missing = [c for c in EXPECTED_CLASSES if c not in classes]
    extra = [c for c in classes if c not in EXPECTED_CLASSES]
    if missing:
        class_warnings.append(f"期望清单中缺失 {len(missing)} 个类别：{'、'.join(missing)}")
        progress(f"[警告] 期望清单中缺失类别：{'、'.join(missing)}")
    if extra:
        class_warnings.append(f"出现 {len(extra)} 个未登记类别：{'、'.join(extra)}")
        progress(f"[警告] 出现未登记类别：{'、'.join(extra)}")

    if not path_check["safe"]:
        print("[FATAL] 输出目录与原始数据路径关系不安全，已中止。", file=sys.stderr)
        print(json.dumps(path_check, ensure_ascii=False, indent=2), file=sys.stderr)
        return 3
    progress(f"[目录] 路径关系检查通过：输出目录不在任何类别目录内。")

    if not classes:
        print("[FATAL] 未发现任何类别目录。", file=sys.stderr)
        return 2

    # ---- 扫描 -----------------------------------------------------------
    progress("\n[1/6] 扫描与解码检查……")
    inventory, non_image_files, per_class_raw = scan_dataset(data_root, classes)

    # ---- 重复检测 -------------------------------------------------------
    progress("\n[2/6] 重复图片检测（SHA-256）……")
    groups = detect_duplicates(inventory)
    inventory = select_split_candidates(inventory, groups)

    dup_groups = len(groups)
    files_in_dup_groups = sum(g["group_size"] for g in groups)
    redundant_copies = sum(g["redundant_copies"] for g in groups)
    cross_class_groups = [g for g in groups if g["is_cross_class"]]
    cross_class_files = sum(g["group_size"] for g in cross_class_groups)

    progress(f"       重复组数           : {dup_groups}")
    progress(f"       涉及文件数         : {files_in_dup_groups}")
    progress(f"       可减少的冗余副本   : {redundant_copies}")
    progress(f"       跨类别冲突组       : {len(cross_class_groups)}"
             f"（涉及 {cross_class_files} 个文件）")

    # ---- 划分 -----------------------------------------------------------
    progress("\n[3/6] 近似重复（感知哈希）检测……")
    near_clusters, near_map, near_stats = [], {}, {}
    nd_threshold = args.near_dup_threshold
    if nd_threshold > 0 and find_near_duplicate_clusters is not None:
        near_clusters, near_map, near_stats = find_near_duplicate_clusters(
            inventory, threshold=nd_threshold, progress=progress
        )
        # 把近似簇信息挂到记录上，便于清单追溯
        for rec in inventory:
            cid = near_map.get(rec["relative_path"], "")
            rec["near_dup_cluster_id"] = cid
        progress(f"       近似重复阈值     : 汉明距离 <= {nd_threshold}")
        progress(f"       近似重复簇数     : {near_stats['cluster_count']}")
        progress(f"       簇内涉及文件     : {near_stats['files_in_clusters']}")
        progress(f"       簇内冗余（不参与去重，仅约束同簇同集合）: "
                 f"{near_stats['redundant_in_clusters']}")
        if near_stats["hash_failed_count"]:
            progress(f"       [警告] {near_stats['hash_failed_count']} 张无法计算感知哈希")
    else:
        progress("       已跳过近似重复检测（阈值 <= 0 或模块缺失）")
        for rec in inventory:
            rec["near_dup_cluster_id"] = ""

    progress("\n[4/6] 分层划分（以近似重复簇为单位）……")
    split_map, split_warnings, per_class_split = stratify_split(
        inventory, ratios, args.seed, cluster_map=near_map
    )

    split_records = []
    for rec in inventory:
        if rec["relative_path"] in split_map:
            rec["split"] = split_map[rec["relative_path"]]
            split_records.append({
                "relative_path": rec["relative_path"],
                "absolute_path": rec["absolute_path"],
                "class_name": rec["class_name"],
                "split": rec["split"],
                "sha256": rec["sha256"],
                "detected_format": rec["detected_format"],
                "width": rec["width"],
                "height": rec["height"],
                "mode": rec["mode"],
                "file_size_bytes": rec["file_size_bytes"],
                "duplicate_group_id": rec.get("duplicate_group_id", ""),
                "near_dup_cluster_id": rec.get("near_dup_cluster_id", ""),
            })

    split_records.sort(key=lambda r: (r["class_name"], r["relative_path"]))
    fingerprint = split_fingerprint(split_records)

    counts = Counter(r["split"] for r in split_records)
    total_split = len(split_records)
    actual_ratio = {k: (counts.get(k, 0) / total_split if total_split else 0.0) for k in SPLITS}

    progress(f"       进入清单总数: {total_split}")
    for k in SPLITS:
        progress(f"       {k:<5}: {counts.get(k, 0):>5}  ({pct(counts.get(k, 0), total_split)})")
    progress(f"       划分指纹    : {fingerprint[:16]}…")

    for w in split_warnings:
        progress(f"  [警告] {w}")

    # ---- 输出 -----------------------------------------------------------
    progress("\n[5/6] 写出产物……")

    # image_inventory.csv
    inv_fields = [
        "relative_path", "absolute_path", "class_name", "file_name", "extension",
        "detected_format", "width", "height", "mode", "min_edge", "file_size_bytes",
        "sha256", "status", "error", "duplicate_group_id", "near_dup_cluster_id",
        "is_cross_class", "is_representative", "exclusion_reason", "in_split", "split",
    ]
    inv_rows = []
    for rec in sorted(inventory, key=lambda r: (r["class_name"], r["relative_path"])):
        inv_rows.append({
            "relative_path": rec["relative_path"],
            "absolute_path": rec["absolute_path"],
            "class_name": rec["class_name"],
            "file_name": rec["file_name"],
            "extension": rec["extension"],
            "detected_format": rec["detected_format"],
            "width": rec["width"] if rec["width"] is not None else "",
            "height": rec["height"] if rec["height"] is not None else "",
            "mode": rec["mode"],
            "min_edge": rec["min_edge"] if rec["min_edge"] is not None else "",
            "file_size_bytes": rec["file_size_bytes"],
            "sha256": rec["sha256"],
            "status": rec["status"],
            "error": rec["error"],
            "duplicate_group_id": rec.get("duplicate_group_id", ""),
            "near_dup_cluster_id": rec.get("near_dup_cluster_id", ""),
            "is_cross_class": rec.get("is_cross_class", ""),
            "is_representative": rec.get("is_representative", ""),
            "exclusion_reason": rec["exclusion_reason"],
            "in_split": rec["in_split"],
            "split": rec.get("split", ""),
        })
    write_csv(os.path.join(output_dir, "image_inventory.csv"), inv_fields, inv_rows)

    # duplicates.csv
    dup_rows = []
    for g in groups:
        for m in g["members"]:
            dup_rows.append({
                "duplicate_group_id": g["duplicate_group_id"],
                "sha256": g["sha256"],
                "group_size": g["group_size"],
                "redundant_copies": g["redundant_copies"],
                "class_name": m["class_name"],
                "relative_path": m["relative_path"],
                "absolute_path": m["absolute_path"],
                "is_representative": m["is_representative"],
                "is_cross_class": g["is_cross_class"],
                "classes_in_group": "、".join(g["classes"]),
                "representative": g["representative"],
                "action": ("整组排除（跨类别标签冲突）" if g["is_cross_class"]
                           else ("保留（代表文件，进入划分）" if m["is_representative"]
                                 else "标记为冗余副本，不进划分，不删除")),
            })
    dup_fields = [
        "duplicate_group_id", "sha256", "group_size", "redundant_copies",
        "class_name", "relative_path", "absolute_path", "is_representative",
        "is_cross_class", "classes_in_group", "representative", "action",
    ]
    write_csv(os.path.join(output_dir, "duplicates.csv"), dup_fields, dup_rows)

    # class_summary.csv
    cls_rows = []
    for cls in classes:
        recs = [r for r in inventory if r["class_name"] == cls]
        readable = [r for r in recs if r["status"] == STATUS_OK]
        corrupt = [r for r in recs if r["status"] != STATUS_OK]
        dup_redundant = [r for r in recs if "重复副本" in r["exclusion_reason"]]
        cross = [r for r in recs if "跨类别" in r["exclusion_reason"]]
        eligible = [r for r in recs if r["in_split"]]
        pc = per_class_split.get(cls, {})
        cls_rows.append({
            "class_name": cls,
            "raw_scan_count": per_class_raw.get(cls, 0),
            "readable_count": len(readable),
            "duplicate_redundant_count": len(dup_redundant),
            "cross_class_conflict_count": len(cross),
            "corrupt_count": len(corrupt),
            "unique_eligible_count": len(eligible),
            "train_count": pc.get("train", 0),
            "val_count": pc.get("val", 0),
            "test_count": pc.get("test", 0),
        })
    cls_fields = [
        "class_name", "raw_scan_count", "readable_count", "duplicate_redundant_count",
        "cross_class_conflict_count", "corrupt_count", "unique_eligible_count",
        "train_count", "val_count", "test_count",
    ]
    write_csv(os.path.join(output_dir, "class_summary.csv"), cls_fields, cls_rows)

    # split_manifest.csv
    write_csv(os.path.join(output_dir, "split_manifest.csv"),
              ["relative_path", "absolute_path", "class_name", "split", "sha256",
               "detected_format", "width", "height", "mode", "file_size_bytes",
               "duplicate_group_id", "near_dup_cluster_id"],
              [{k: ("" if v is None else v) for k, v in r.items()} for r in split_records])

    # 近似重复簇明细
    nd_rows = []
    for c in near_clusters:
        for i, p in enumerate(c["members"]):
            nd_rows.append({
                "cluster_id": c["cluster_id"],
                "cluster_size": c["size"],
                "sha_cluster_note": "感知哈希聚类，成员允许同时出现在同一集合内",
                "relative_path": p,
                "class_name": next((r["class_name"] for r in inventory
                                    if r["relative_path"] == p), ""),
                "is_representative": i == 0,
                "assigned_split": split_map.get(p, "（未进入划分）"),
            })
    write_csv(os.path.join(output_dir, "near_duplicates.csv"),
              ["cluster_id", "cluster_size", "sha_cluster_note", "relative_path",
               "class_name", "is_representative", "assigned_split"],
              nd_rows)

    # split_manifest.json
    manifest_json = {
        "metadata": {
            "script": "scripts/prepare_dataset.py",
            "script_version": SCRIPT_VERSION,
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "data_root": data_root,
            "seed": args.seed,
            "ratios_target": {"train": args.train_ratio, "val": args.val_ratio,
                              "test": args.test_ratio},
            "ratios_actual": {k: round(v, 6) for k, v in actual_ratio.items()},
            "total_records": total_split,
            "split_counts": {k: counts.get(k, 0) for k in SPLITS},
            "split_fingerprint_sha256": fingerprint,
            "sort_rule": "relative_path 升序",
            "algorithm": ("按类别分层；以 dHash 近似重复簇为最小分配单位"
                          "（同簇必同集合）；簇内与类内顺序由 sha256(seed|class) 派生随机序决定"),
            "near_duplicate": {
                "enabled": nd_threshold > 0,
                "threshold_hamming": nd_threshold,
                "cluster_count": near_stats.get("cluster_count", 0),
                "files_in_clusters": near_stats.get("files_in_clusters", 0),
            },
        },
        "records": split_records,
    }
    with open(os.path.join(output_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest_json, f, ensure_ascii=False, indent=2)

    # ---- 统计汇总 -------------------------------------------------------
    progress("\n[6/6] 汇总统计与报告……")

    total_scanned = len(inventory)
    ok_recs = [r for r in inventory if r["status"] == STATUS_OK]
    bad_recs = [r for r in inventory if r["status"] != STATUS_OK]

    fmt_counter = Counter(r["detected_format"] for r in ok_recs)
    ext_counter = Counter(r["extension"] for r in inventory)
    mode_counter = Counter(r["mode"] for r in ok_recs)
    size_counter = Counter((r["width"], r["height"]) for r in ok_recs)

    ext_format_mismatch = []
    for r in ok_recs:
        ext = r["extension"].lstrip(".").upper()
        det = r["detected_format"].upper()
        if not det:
            continue
        if ext in ("JPG", "JPEG", "JPE", "JFIF"):
            ext = "JPEG"
        if ext == "TIF":
            ext = "TIFF"
        if ext and ext != det:
            ext_format_mismatch.append(r)

    rgba = [r for r in ok_recs if r["mode"] == "RGBA"]
    grayscale = [r for r in ok_recs if r["mode"] in ("L", "1", "LA", "I;16")]
    small_imgs = [r for r in ok_recs if r["min_edge"] is not None and r["min_edge"] < 200]

    class_counts = Counter(r["class_name"] for r in inventory)
    imbalance_max = max(class_counts.values()) if class_counts else 0
    imbalance_min = min(class_counts.values()) if class_counts else 0

    # summary.json
    summary = {
        "script_version": SCRIPT_VERSION,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "elapsed_seconds": round(time.time() - t_start, 2),
        "data_root": data_root,
        "output_dir": output_dir,
        "path_check": path_check,
        "excluded_dirs": [{"name": n, "reason": r} for n, r in excluded_dirs],
        "class_count": len(classes),
        "classes": classes,
        "expected_class_count": len(EXPECTED_CLASSES),
        "missing_expected_classes": missing,
        "extra_classes": extra,
        "class_warnings": class_warnings,
        "totals": {
            "scanned_image_files": total_scanned,
            "non_image_files": len(non_image_files),
            "readable": len(ok_recs),
            "corrupt_or_unreadable": len(bad_recs),
            "distinct_sha256": len({r["sha256"] for r in ok_recs}),
        },
        "duplicates": {
            "duplicate_group_count": dup_groups,
            "files_in_duplicate_groups": files_in_dup_groups,
            "redundant_copy_count": redundant_copies,
            "cross_class_group_count": len(cross_class_groups),
            "cross_class_file_count": cross_class_files,
        },
        "near_duplicates": {
            "enabled": nd_threshold > 0,
            "threshold_hamming": nd_threshold,
            "cluster_count": near_stats.get("cluster_count", 0),
            "files_in_clusters": near_stats.get("files_in_clusters", 0),
            "redundant_in_clusters": near_stats.get("redundant_in_clusters", 0),
            "hash_failed_count": near_stats.get("hash_failed_count", 0),
            "note": "近似重复不参与删除或排除，只作为划分约束：同簇图片必须落在同一集合",
        },
        "split": {
            "seed": args.seed,
            "ratios_target": {"train": args.train_ratio, "val": args.val_ratio,
                              "test": args.test_ratio},
            "counts": {k: counts.get(k, 0) for k in SPLITS},
            "ratios_actual": {k: round(v, 6) for k, v in actual_ratio.items()},
            "total": total_split,
            "fingerprint_sha256": fingerprint,
            "per_class": per_class_split,
            "warnings": split_warnings,
        },
        "quality": {
            "format_distribution": dict(fmt_counter.most_common()),
            "extension_distribution": dict(ext_counter.most_common()),
            "mode_distribution": dict(mode_counter.most_common()),
            "distinct_dimensions": len(size_counter),
            "extension_format_mismatch_count": len(ext_format_mismatch),
            "rgba_count": len(rgba),
            "grayscale_count": len(grayscale),
            "min_edge_below_200_count": len(small_imgs),
        },
        "outputs": [
            "dataset_report.md", "class_summary.csv", "image_inventory.csv",
            "duplicates.csv", "near_duplicates.csv", "split_manifest.csv",
            "split_manifest.json", "summary.json",
        ],
    }
    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # ---- dataset_report.md ----------------------------------------------
    md = build_markdown_report(
        summary=summary, classes=classes, cls_rows=cls_rows,
        groups=groups, split_records=split_records, per_class_split=per_class_split,
        fmt_counter=fmt_counter, ext_counter=ext_counter, mode_counter=mode_counter,
        size_counter=size_counter, ext_format_mismatch=ext_format_mismatch,
        rgba=rgba, grayscale=grayscale, small_imgs=small_imgs,
        non_image_files=non_image_files, split_warnings=split_warnings,
        class_warnings=class_warnings, counts=counts, total_split=total_split,
        actual_ratio=actual_ratio, dup_groups=dup_groups,
        files_in_dup_groups=files_in_dup_groups, redundant_copies=redundant_copies,
        cross_class_groups=cross_class_groups, cross_class_files=cross_class_files,
        bad_recs=bad_recs, path_check=path_check, excluded_dirs=excluded_dirs,
        args=args, elapsed=time.time() - t_start, fingerprint=fingerprint,
        near_clusters=near_clusters, near_stats=near_stats,
    )
    with open(os.path.join(output_dir, "dataset_report.md"), "w", encoding="utf-8") as f:
        f.write(md)

    progress(f"\n[完成] 产物已写入: {output_dir}")
    progress(f"[完成] 总用时 {time.time() - t_start:.1f}s")
    progress(f"[完成] 划分指纹 {fingerprint}")
    return 0


# --------------------------------------------------------------------------
# Markdown 报告
# --------------------------------------------------------------------------
def build_markdown_report(**k) -> str:
    s = k["summary"]
    classes = k["classes"]
    cls_rows = k["cls_rows"]
    per_class_split = k["per_class_split"]
    groups = k["groups"]
    split_records = k["split_records"]
    counts = k["counts"]
    total_split = k["total_split"]
    actual_ratio = k["actual_ratio"]
    args = k["args"]

    L = []
    a = L.append

    a("# 中药材数据集治理报告")
    a("")
    a(f"> 由 `scripts/prepare_dataset.py` v{s['script_version']} 自动生成于 "
      f"{s['generated_at']}，全部数字来自本次实际扫描。")
    a("")
    a("## 1. 基本信息")
    a("")
    a("| 项目 | 值 |")
    a("|---|---|")
    a(f"| 数据根目录 | `{s['data_root']}` |")
    a(f"| 输出目录 | `{s['output_dir']}` |")
    a(f"| 随机种子 | {args.seed} |")
    a(f"| 目标比例 | train {args.train_ratio} / val {args.val_ratio} / test {args.test_ratio} |")
    a(f"| 类别数量 | **{s['class_count']}** |")
    a(f"| 扫描图片总数 | **{s['totals']['scanned_image_files']}** |")
    a(f"| 非图片文件 | {s['totals']['non_image_files']} |")
    a(f"| 运行耗时 | {s['elapsed_seconds']} s |")
    a("")

    a("### 目录排除情况")
    a("")
    if k["excluded_dirs"]:
        a("| 被排除的目录 | 原因 |")
        a("|---|---|")
        for name, reason in k["excluded_dirs"]:
            a(f"| `{name}` | {reason} |")
    else:
        a("未发现需要排除的目录。")
    a("")
    pc = k["path_check"]
    a(f"- 输出目录是否位于数据根目录内：`{pc['output_inside_data_root']}`")
    a(f"- 输出目录是否位于某个类别目录内：`{pc['output_inside_class_dir'] or '否'}`")
    a(f"- 路径关系是否安全：`{pc['safe']}`")
    a("")

    if k["class_warnings"]:
        a("### 类别核验告警")
        a("")
        for w in k["class_warnings"]:
            a(f"- ⚠️ {w}")
        a("")

    # ---- 类别分布
    a("## 2. 类别分布与不平衡情况")
    a("")
    a("| 类别 | 原始文件数 | 可读 | 重复冗余 | 跨类冲突 | 损坏 | 去重后有效 | 占比 |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    total_raw = sum(r["raw_scan_count"] for r in cls_rows)
    for r in sorted(cls_rows, key=lambda x: -x["raw_scan_count"]):
        a(f"| {r['class_name']} | {r['raw_scan_count']} | {r['readable_count']} | "
          f"{r['duplicate_redundant_count']} | {r['cross_class_conflict_count']} | "
          f"{r['corrupt_count']} | {r['unique_eligible_count']} | "
          f"{pct(r['raw_scan_count'], total_raw)} |")
    a(f"| **合计** | **{total_raw}** | "
      f"**{sum(r['readable_count'] for r in cls_rows)}** | "
      f"**{sum(r['duplicate_redundant_count'] for r in cls_rows)}** | "
      f"**{sum(r['cross_class_conflict_count'] for r in cls_rows)}** | "
      f"**{sum(r['corrupt_count'] for r in cls_rows)}** | "
      f"**{sum(r['unique_eligible_count'] for r in cls_rows)}** | 100% |")
    a("")

    counts_list = [r["raw_scan_count"] for r in cls_rows]
    if counts_list:
        mx, mn = max(counts_list), min(counts_list)
        avg = sum(counts_list) / len(counts_list)
        a("### 不平衡程度")
        a("")
        a(f"- 最大类别：**{mx}** 张；最小类别：**{mn}** 张")
        a(f"- 最大 / 最小 = **{mx / mn:.2f} : 1**")
        a(f"- 均值 {avg:.1f} 张，标准差 "
          f"{(sum((x - avg) ** 2 for x in counts_list) / len(counts_list)) ** 0.5:.1f}")
        top = sorted(cls_rows, key=lambda x: -x["raw_scan_count"])[:3]
        bottom = sorted(cls_rows, key=lambda x: x["raw_scan_count"])[:3]
        a(f"- 数量最多的三类：{'、'.join(f'{r['class_name']}({r['raw_scan_count']})' for r in top)}")
        a(f"- 数量最少的三类：{'、'.join(f'{r['class_name']}({r['raw_scan_count']})' for r in bottom)}")
        a("")
        a("> 本阶段仅如实统计与报告不平衡，**未使用**过采样 / 欠采样 / 类别权重，"
          "相关策略留待训练阶段根据真实划分结果决定。")
        a("")

    # ---- 质量统计
    a("## 3. 图片质量与格式统计")
    a("")
    a("### 3.1 真实编码格式")
    a("")
    a("| 真实格式 | 数量 | 占比 |")
    a("|---|---:|---:|")
    readable_total = sum(k["fmt_counter"].values())
    for fmt, cnt in k["fmt_counter"].most_common():
        a(f"| {fmt or '(未知)'} | {cnt} | {pct(cnt, readable_total)} |")
    a("")

    a("### 3.2 扩展名 vs 真实格式")
    a("")
    a(f"扩展名与实际编码不一致的文件共 **{len(k['ext_format_mismatch'])}** 个。")
    a("")
    if k["ext_format_mismatch"]:
        a("| 扩展名 | 真实格式 | 数量 |")
        a("|---|---|---:|")
        mm = Counter((r["extension"], r["detected_format"]) for r in k["ext_format_mismatch"])
        for (ext, det), cnt in mm.most_common():
            a(f"| `{ext}` | {det} | {cnt} |")
        a("")
        a("> Pillow 依据文件头识别真实格式，因此这些文件仍可正常读取；"
          "但若换用按扩展名过滤的工具（如部分 OpenCV 流程）需注意。")
        a("")

    a("### 3.3 颜色模式")
    a("")
    a("| 模式 | 数量 | 说明 |")
    a("|---|---:|---|")
    mode_note = {"RGB": "标准三通道", "RGBA": "含透明通道，训练前需转 RGB",
                 "L": "灰度", "P": "调色板", "CMYK": "印刷色彩"}
    for mode, cnt in k["mode_counter"].most_common():
        a(f"| {mode or '(未知)'} | {cnt} | {mode_note.get(mode, '—')} |")
    a("")

    a("### 3.4 尺寸分布")
    a("")
    a(f"- 不同尺寸组合共 **{len(k['size_counter'])}** 种")
    a("- 最常见的 8 种尺寸：")
    a("")
    a("| 宽 × 高 | 数量 |")
    a("|---|---:|")
    for (w_, h_), cnt in k["size_counter"].most_common(8):
        a(f"| {w_} × {h_} | {cnt} |")
    a("")
    if k["small_imgs"]:
        a(f"- 最小边 < 200px 的图片 **{len(k['small_imgs'])}** 张"
          f"（放大到 224 会明显模糊，建议在训练阶段评估其影响）")
    a("")

    # ---- 问题统计
    a("## 4. 坏图、重复与异常统计")
    a("")
    a("| 指标 | 数量 |")
    a("|---|---:|")
    a(f"| 扫描图片文件 | {s['totals']['scanned_image_files']} |")
    a(f"| 可完整解码 | {s['totals']['readable']} |")
    a(f"| 损坏 / 无法读取 | **{s['totals']['corrupt_or_unreadable']}** |")
    a(f"| 不同 SHA-256 数量 | {s['totals']['distinct_sha256']} |")
    a(f"| 重复组数量 | **{k['dup_groups']}** |")
    a(f"| 重复组涉及文件数 | **{k['files_in_dup_groups']}** |")
    a(f"| 冗余副本（可减少） | **{k['redundant_copies']}** |")
    a(f"| 跨类别冲突组 | **{len(k['cross_class_groups'])}** |")
    a(f"| 跨类别冲突涉及文件 | **{k['cross_class_files']}** |")
    a(f"| 非图片文件 | {s['totals']['non_image_files']} |")
    a("")

    a("> 三个重复指标含义不同，不可混用：**重复组数量**是组的个数；"
      "**涉及文件数**是这些组里一共有多少文件；**冗余副本**等于每组文件数减 1 的总和，"
      "即理论上可以精简掉的文件数量。")
    a("")

    if k["bad_recs"]:
        a("### 4.1 损坏或无法读取的文件")
        a("")
        a("| 相对路径 | 状态 | 错误 |")
        a("|---|---|---|")
        for r in k["bad_recs"][:50]:
            a(f"| `{r['relative_path']}` | {r['status']} | {r['error'][:80]} |")
        if len(k["bad_recs"]) > 50:
            a(f"| … | 共 {len(k['bad_recs'])} 条，详见 image_inventory.csv | |")
        a("")

    a("### 4.2 重复组明细")
    a("")
    if not groups:
        a("未发现完全重复的图片。")
        a("")
    else:
        a("| 组号 | 组大小 | 冗余 | 涉及类别 | 跨类冲突 | 代表文件 |")
        a("|---|---:|---:|---|---|---|")
        for g in groups:
            a(f"| {g['duplicate_group_id']} | {g['group_size']} | {g['redundant_copies']} | "
              f"{'、'.join(g['classes'])} | {'**是**' if g['is_cross_class'] else '否'} | "
              f"`{g['representative']}` |")
        a("")
        a("> 代表文件的选择规则：同组内按 `relative_path` 升序取第一个，"
          "保证确定性可复现。冗余副本一律**保留在原位**，仅在清单中标记，未删除任何文件。")
        a("")

    # ---- 近似重复
    near_stats = k.get("near_stats") or {}
    near_clusters = k.get("near_clusters") or []
    a("### 4.3 近似重复（感知哈希）检测")
    a("")
    if near_stats.get("cluster_count"):
        a("SHA-256 只能发现**字节完全一致**的文件。同一味药材的连拍、"
          "同一张图的不同压缩或缩放版本，哈希完全不同，却是几乎一样的画面，"
          "同样会造成训练集与测试集之间的信息泄漏。")
        a("")
        a(f"- 算法：64 位 dHash（差值哈希），按高 16 位分桶后比较汉明距离")
        a(f"- 判定阈值：汉明距离 ≤ **{near_stats.get('threshold')}**")
        a(f"- 参与计算：{near_stats.get('hashed_count')} 张"
          + (f"（{near_stats.get('hash_failed_count')} 张计算失败）"
             if near_stats.get("hash_failed_count") else ""))
        a(f"- **近似重复簇数**：{near_stats.get('cluster_count')}")
        a(f"- **簇内涉及文件数**：{near_stats.get('files_in_clusters')}")
        a(f"- 簇内冗余（理论上可精简）：{near_stats.get('redundant_in_clusters')}")
        a("")
        a("> **处理方式**：近似重复**不删除、不排除**，而是作为划分的硬约束——"
          "同一簇的图片必须被分配到同一个集合（train/val/test 之一），"
          "从而在保留全部训练样本的同时杜绝跨集合泄漏。簇明细见 `near_duplicates.csv`。")
        a("")
        sizes = Counter(c["size"] for c in near_clusters)
        a("| 簇大小 | 簇数量 |")
        a("|---:|---:|")
        for sz in sorted(sizes):
            a(f"| {sz} | {sizes[sz]} |")
        a("")
        biggest = sorted(near_clusters, key=lambda c: -c["size"])[:5]
        a("最大的 5 个近似重复簇：")
        a("")
        a("| 簇号 | 大小 | 代表文件 |")
        a("|---|---:|---|")
        for c in biggest:
            a(f"| {c['cluster_id']} | {c['size']} | `{c['representative']}` |")
        a("")
    else:
        a("未启用近似重复检测，或未发现近似重复图片。")
        a("")

    # ---- 划分
    a("## 5. 数据划分")
    a("")
    a("### 5.1 划分方法")
    a("")
    a("- **依据**：通过解码检查、且去重后的唯一有效图片（跨类别冲突组整体排除）。")
    a("- **分层**：以类别为单位分别划分，保证每类的 train/val/test 比例贴近目标。")
    a("- **最小分配单位**：dHash 近似重复簇。同簇图片必定落入同一集合，避免连拍图跨集合泄漏。")
    a("- **确定性**：类内顺序由 `sha256(seed|class_name)` 派生的随机数打乱；"
      "文件按 `relative_path` 升序排序。相同数据 + 相同参数 → 相同结果。")
    a("- **防泄漏**：每个 SHA-256 在划分清单中最多只有一条记录；"
      "每个近似重复簇只落在单一集合内。")
    a(f"- **种子**：{args.seed}")
    a("")
    a("### 5.2 实际划分结果")
    a("")
    a("| 集合 | 目标比例 | 实际数量 | 实际比例 | 偏差 |")
    a("|---|---:|---:|---:|---:|")
    for split_name, target in (("train", args.train_ratio), ("val", args.val_ratio),
                               ("test", args.test_ratio)):
        c = counts.get(split_name, 0)
        ar = actual_ratio[split_name]
        a(f"| {split_name} | {target * 100:.0f}% | {c} | {ar * 100:.2f}% | "
          f"{(ar - target) * 100:+.2f} pp |")
    a(f"| **合计** | 100% | **{total_split}** | 100% | — |")
    a("")
    a(f"划分指纹（SHA-256）：`{k['fingerprint']}`")
    a("")
    a("### 5.3 每类划分明细")
    a("")
    a("| 类别 | 有效 | train | val | test | train% | val% | test% |")
    a("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in sorted(cls_rows, key=lambda x: -x["unique_eligible_count"]):
        n = r["unique_eligible_count"]
        a(f"| {r['class_name']} | {n} | {r['train_count']} | {r['val_count']} | "
          f"{r['test_count']} | {pct(r['train_count'], n)} | "
          f"{pct(r['val_count'], n)} | {pct(r['test_count'], n)} |")
    a("")

    if k["split_warnings"]:
        a("### 5.4 划分告警")
        a("")
        for w in k["split_warnings"]:
            a(f"- ⚠️ {w}")
        a("")

    # ---- 总账
    a("## 6. 原始数据与有效数据的对比")
    a("")
    a("| 项目 | 数量 |")
    a("|---|---:|")
    a(f"| 原始扫描图片文件 | {s['totals']['scanned_image_files']} |")
    a(f"| 减：损坏 / 无法读取 | -{s['totals']['corrupt_or_unreadable']} |")
    a(f"| 减：同类别重复副本 | -{k['redundant_copies']} |")
    a(f"| 减：跨类别冲突文件 | -{k['cross_class_files']} |")
    a(f"| **进入划分清单** | **{total_split}** |")
    a("")
    a(f"保留率：{pct(total_split, s['totals']['scanned_image_files'])}")
    a("")

    # ---- 问题与建议
    a("## 7. 发现的问题与建议")
    a("")
    problems = []
    if s["totals"]["corrupt_or_unreadable"]:
        problems.append(("存在损坏图片",
                         f"{s['totals']['corrupt_or_unreadable']} 张无法完整解码，已在清单中排除，"
                         "建议人工确认是否需要从原始来源补齐。"))
    if k["redundant_copies"]:
        problems.append(("存在重复图片",
                         f"{k['redundant_copies']} 个冗余副本已在清单层面去重，"
                         "避免训练集与测试集出现同一张图导致准确率虚高。"))
    if k["cross_class_groups"]:
        problems.append(("存在跨类别标签冲突",
                         f"{len(k['cross_class_groups'])} 组图片同时出现在多个类别目录中，"
                         "已整体排除、未擅自判定归属，需人工确认正确类别。"))
    if near_stats.get("cluster_count"):
        problems.append(("存在近似重复图片",
                         f"感知哈希检出 {near_stats.get('cluster_count')} 个近似重复簇"
                         f"（涉及 {near_stats.get('files_in_clusters')} 张），"
                         "已通过「同簇必同集合」的约束防止跨集合泄漏；"
                         "但簇内样本高度相似，等价于训练集有效信息量低于名义数量。"))
    if k["ext_format_mismatch"]:
        problems.append(("扩展名与真实编码不符",
                         f"{len(k['ext_format_mismatch'])} 个文件的扩展名与真实格式不一致，"
                         "Pillow 可正常读取，但换用其他工具链时需注意。"))
    if k["rgba"]:
        problems.append(("存在 RGBA 图片",
                         f"{len(k['rgba'])} 张含透明通道，训练时统一 convert('RGB') 处理即可，"
                         "但透明区域合成背景色可能引入噪声。"))
    if k["small_imgs"]:
        problems.append(("存在过小图片",
                         f"{len(k['small_imgs'])} 张最小边 < 200px，"
                         "放大到 224 后细节损失明显，建议在评估中单列分析。"))
    if counts_list and max(counts_list) / max(min(counts_list), 1) > 2:
        problems.append(("类别不平衡",
                         f"最大/最小 = {max(counts_list) / max(min(counts_list), 1):.2f} : 1，"
                         "建议训练阶段采用类别权重或分层采样，并在报告中给出 per-class F1。"))
    problems.append(("尺寸高度不统一",
                     f"共 {len(k['size_counter'])} 种尺寸组合，"
                     "训练时的 Resize 策略会直接影响结果，建议对比直接拉伸与保持长宽比两种方案。"))

    a("| # | 问题 | 说明与建议 |")
    a("|---|---|---|")
    for i, (title, desc) in enumerate(problems, 1):
        a(f"| {i} | {title} | {desc} |")
    a("")

    a("## 8. 未解决的问题")
    a("")
    a("- 本阶段**只生成清单，未实际创建 train/val/test 目录，也未复制任何图片**；"
      "后续训练代码需按 `split_manifest.csv/json` 读取原始路径。")
    a("- 跨类别重复的标签冲突需人工裁定，脚本不做主观判断。")
    a("- 未执行过采样 / 欠采样 / 类别权重，相关策略留待训练阶段。")
    a("- 未评估图片内容质量（如模糊、遮挡、标注错误），仅做技术层面的可读性检查。")
    a("")

    a("## 9. 输出文件清单")
    a("")
    a("| 文件 | 内容 |")
    a("|---|---|")
    a("| `dataset_report.md` | 本报告 |")
    a("| `class_summary.csv` | 每类样本数、重复、损坏与三集合分布 |")
    a("| `image_inventory.csv` | 每张图片的完整记录与排除原因 |")
    a("| `duplicates.csv` | 重复组明细与处理动作 |")
    a("| `near_duplicates.csv` | 近似重复簇明细与所属集合 |")
    a("| `split_manifest.csv` | 划分清单（Excel 可直接打开） |")
    a("| `split_manifest.json` | 划分清单 + 元数据（训练代码读取） |")
    a("| `summary.json` | 机器可读的统计汇总 |")
    a("")

    return "\n".join(L)


if __name__ == "__main__":
    sys.exit(main())
