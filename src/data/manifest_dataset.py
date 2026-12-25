# -*- coding: utf-8 -*-
"""
基于固定划分清单（split_manifest.json）的数据集与 DataModule。

设计原则
--------
1. 只读取 `prepare_dataset.py` 生成的清单，绝不自行随机划分，保证 train / val / test 严格隔离；
2. 训练集使用随机数据增强，验证集、测试集与 GUI 推理端统一使用确定性预处理：
   Resize(int(size * 1.14)) -> CenterCrop(size) -> ToTensor -> Normalize；
3. 类别映射优先读取外部 `class_mapping.json` 或 `config/models_config.yaml`，保证
   配置、权重 checkpoint 与推理端三方顺序一致，杜绝中文标签错位。
"""

from __future__ import annotations

import json
import os
import random
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Sequence

from PIL import Image
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None

VALID_SPLITS = ("train", "val", "test")

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

PROJECT_ROOT = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)


def _normalize() -> transforms.Normalize:
    return transforms.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD))


def build_eval_transform(input_size: int = 224) -> transforms.Compose:
    """验证 / 测试 / 推理共用的确定性预处理（不含任何随机增强）。"""
    resize_to = int(input_size * 1.14)
    return transforms.Compose([
        transforms.Resize(resize_to),
        transforms.CenterCrop(int(input_size)),
        transforms.ToTensor(),
        _normalize(),
    ])


def build_train_transform(input_size: int = 224, light: bool = False) -> transforms.Compose:
    """训练集随机增强；light=True 时用于对比实验等轻量增强场景。"""
    size = int(input_size)
    if light:
        ops = [
            transforms.Resize(int(size * 1.14)),
            transforms.RandomCrop(size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
        ]
    else:
        ops = [
            transforms.RandomResizedCrop(size, scale=(0.72, 1.0), ratio=(0.85, 1.18)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.1),
        ]
    ops.extend([transforms.ToTensor(), _normalize()])
    return transforms.Compose(ops)


def _default_class_order() -> List[str]:
    """从 config/models_config.yaml 读取权威类别顺序。"""
    cfg_path = os.path.join(PROJECT_ROOT, "config", "models_config.yaml")
    if yaml is None or not os.path.isfile(cfg_path):
        return []
    try:
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        classes = cfg["models"]["resnet50"]["classes"]
        return [str(c) for c in classes]
    except Exception:
        return []


def _resolve_record_path(rec: Dict[str, Any], data_root: Optional[str]) -> str:
    rel = rec.get("relative_path")
    if rel and data_root:
        return os.path.normpath(os.path.join(data_root, rel))
    if rel and os.path.isabs(str(rel)):
        return str(rel)
    abs_p = rec.get("absolute_path")
    if abs_p:
        return str(abs_p)
    raise ValueError(f"记录缺少可解析的图片路径: {rec!r}")


class ManifestImageDataset(Dataset):
    """直接按清单记录读取原始图片的 Dataset（不复制、不移动图片）。"""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        class_to_idx: Dict[str, int],
        transform=None,
        data_root: Optional[str] = None,
        split_name: str = "dataset",
        validate_on_init: bool = True,
        target_transform=None,
    ) -> None:
        self.records: List[Dict[str, Any]] = list(records)
        self.class_to_idx: Dict[str, int] = {k: int(v) for k, v in dict(class_to_idx).items()}
        self.idx_to_class: Dict[int, str] = {
            int(v): k for k, v in sorted(self.class_to_idx.items(), key=lambda kv: int(kv[1]))
        }
        self.transform = transform
        self.target_transform = target_transform
        self.data_root = os.path.abspath(data_root) if data_root else None
        self.split_name = split_name

        for r in self.records:
            if r["class_name"] not in self.class_to_idx:
                raise KeyError(f"类别 {r['class_name']!r} 不在类别映射 class_to_idx 中")

        if validate_on_init:
            bad = []
            for r in self.records:
                p = _resolve_record_path(r, self.data_root)
                try:
                    with Image.open(p) as im:
                        im.verify()
                except Exception as exc:
                    bad.append(f"{p} ({type(exc).__name__}: {exc})")
                    if len(bad) >= 5:
                        break
            if bad:
                raise RuntimeError(
                    f"[{self.split_name}] 有图片缺失或无法解码（示例 {len(bad)} 条）: "
                    + "; ".join(bad)
                )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        rec = self.records[index]
        path = _resolve_record_path(rec, self.data_root)
        with Image.open(path) as im:
            image = im.convert("RGB")
        target = int(self.class_to_idx[rec["class_name"]])
        if self.transform is not None:
            image = self.transform(image)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return image, target

    def class_distribution(self) -> Dict[str, int]:
        """返回按类别索引排序的「类别名 -> 样本数」字典。"""
        counts = Counter(r["class_name"] for r in self.records)
        return {
            name: counts.get(name, 0)
            for name, _ in sorted(self.class_to_idx.items(), key=lambda kv: kv[1])
            if counts.get(name, 0) > 0
        }


def stratified_subset(
    dataset: ManifestImageDataset,
    per_class: int,
    seed: int = 42,
) -> ManifestImageDataset:
    """按类别分层抽样，返回同样是 ManifestImageDataset 的子集（保留 transform/records）。"""
    if per_class < 0:
        raise ValueError("per_class 必须为非负整数")
    by_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in dataset.records:
        by_class[r["class_name"]].append(r)

    selected: List[Dict[str, Any]] = []
    for cls in sorted(by_class.keys()):
        items = list(by_class[cls])
        rng = random.Random(f"{int(seed)}|{cls}")
        rng.shuffle(items)
        selected.extend(items[:per_class])

    # 固定为 (class_name, relative_path) 顺序，保证可复现
    selected.sort(key=lambda r: (r["class_name"], r.get("relative_path", "")))
    return ManifestImageDataset(
        selected,
        dataset.class_to_idx,
        transform=dataset.transform,
        data_root=dataset.data_root,
        split_name=f"{dataset.split_name}_subset",
        validate_on_init=False,
        target_transform=dataset.target_transform,
    )


class ManifestDataModule:
    """统一管理 manifest 读取、类别映射、完整性校验和 DataLoader 构建。"""

    def __init__(
        self,
        manifest_path: str,
        batch_size: int = 32,
        num_workers: int = 0,
        input_size: int = 224,
        mapping_path: Optional[str] = None,
        validate_on_init: bool = True,
        data_root: Optional[str] = None,
    ) -> None:
        self.manifest_path = os.path.abspath(manifest_path)
        self.batch_size = int(batch_size)
        self.num_workers = int(num_workers)
        self.input_size = int(input_size)
        self.validate_on_init = bool(validate_on_init)

        with open(self.manifest_path, "r", encoding="utf-8") as f:
            manifest = json.load(f)

        self.metadata: Dict[str, Any] = dict(manifest.get("metadata") or {})
        self.records: List[Dict[str, Any]] = list(manifest.get("records") or [])
        if not self.records:
            raise ValueError(f"manifest 中没有记录: {self.manifest_path}")

        root = data_root or self.metadata.get("data_root")
        self.data_root = os.path.abspath(root) if root else None

        unknown_splits = {r.get("split") for r in self.records} - set(VALID_SPLITS)
        if unknown_splits:
            raise ValueError(f"manifest 含未知划分名称: {unknown_splits}")

        self._by_split: Dict[str, List[Dict[str, Any]]] = {
            s: [r for r in self.records if r.get("split") == s] for s in VALID_SPLITS
        }

        self.mapping_path = mapping_path
        self.class_to_idx: Dict[str, int] = self._build_class_mapping(mapping_path)
        self.idx_to_class: Dict[int, str] = {
            int(v): k for k, v in sorted(self.class_to_idx.items(), key=lambda kv: int(kv[1]))
        }
        self.class_names: List[str] = [
            self.idx_to_class[i] for i in sorted(self.idx_to_class.keys())
        ]

    def _build_class_mapping(self, mapping_path: Optional[str]) -> Dict[str, int]:
        present = {r["class_name"] for r in self.records}
        if mapping_path and os.path.isfile(mapping_path):
            with open(mapping_path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            raw = obj.get("class_to_idx") if isinstance(obj, dict) and isinstance(obj.get("class_to_idx"), dict) else obj
            m = {str(k): int(v) for k, v in raw.items()}
            missing = present - set(m.keys())
            if missing:
                raise ValueError(f"外部类别映射缺少清单中的类别: {sorted(missing)}")
            # 若映射额外包含未出现的类，保持原映射顺序；否则按映射值排序
            return dict(sorted(m.items(), key=lambda kv: kv[1]))

        ordered = [c for c in _default_class_order() if c in present]
        ordered += sorted(present - set(ordered))
        return {c: i for i, c in enumerate(ordered)}

    def save_mapping(self, mapping_path: str) -> None:
        out = os.path.abspath(mapping_path)
        parent = os.path.dirname(out)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump(dict(self.class_to_idx), f, ensure_ascii=False, indent=2)

    def split_counts(self) -> Dict[str, int]:
        return {s: len(self._by_split[s]) for s in VALID_SPLITS}

    def build_datasets(self, with_test: bool = True) -> Dict[str, ManifestImageDataset]:
        datasets: Dict[str, ManifestImageDataset] = {
            "train": ManifestImageDataset(
                self._by_split["train"], self.class_to_idx,
                transform=build_train_transform(self.input_size),
                data_root=self.data_root, split_name="train",
                validate_on_init=self.validate_on_init,
            ),
            "val": ManifestImageDataset(
                self._by_split["val"], self.class_to_idx,
                transform=build_eval_transform(self.input_size),
                data_root=self.data_root, split_name="val",
                validate_on_init=self.validate_on_init,
            ),
        }
        if with_test:
            datasets["test"] = ManifestImageDataset(
                self._by_split["test"], self.class_to_idx,
                transform=build_eval_transform(self.input_size),
                data_root=self.data_root, split_name="test",
                validate_on_init=self.validate_on_init,
            )
        return datasets

    def build_loaders(
        self, with_test: bool = True, seed: int = 42
    ) -> tuple[DataLoader, DataLoader, Optional[DataLoader]]:
        ds = self.build_datasets(with_test=with_test)
        pin = torch.cuda.is_available()
        common = dict(
            batch_size=self.batch_size,
            num_workers=self.num_workers,
            pin_memory=pin,
            persistent_workers=self.num_workers > 0,
        )
        train_loader = DataLoader(
            ds["train"], shuffle=True,
            generator=torch.Generator().manual_seed(int(seed)), **common,
        )
        val_loader = DataLoader(ds["val"], shuffle=False, **common)
        test_loader = (
            DataLoader(ds["test"], shuffle=False, **common) if with_test else None
        )
        return train_loader, val_loader, test_loader

    def verify_integrity(self) -> Dict[str, Any]:
        manifest_split = {
            s: int((self.metadata.get("split_counts") or {}).get(s, len(self._by_split[s])))
            for s in VALID_SPLITS
        }
        loaded_split = self.split_counts()
        manifest_total = int(self.metadata.get("total_records", sum(manifest_split.values())))
        loaded_total = sum(loaded_split.values())

        path_owner: Dict[str, str] = {}
        cross_leaks = 0
        sha_owner: Dict[str, str] = {}
        for s in VALID_SPLITS:
            for r in self._by_split[s]:
                rp = r.get("relative_path", "")
                if rp in path_owner and path_owner[rp] != s:
                    cross_leaks += 1
                path_owner[rp] = s
                sha = r.get("sha256")
                if sha:
                    if sha in sha_owner and sha_owner[sha] != s:
                        cross_leaks += 1
                    sha_owner[sha] = s

        return {
            "manifest_total": manifest_total,
            "loaded_total": loaded_total,
            "manifest_split_counts": manifest_split,
            "loaded_split_counts": loaded_split,
            "counts_match_manifest": (
                manifest_split == loaded_split and manifest_total == loaded_total
            ),
            "cross_split_leaks": int(cross_leaks),
        }
