# -*- coding: utf-8 -*-
"""manifest_dataset 核心逻辑的单元测试（不依赖真实数据集与 GPU）。"""

from __future__ import annotations

import json
import os
import tempfile
import unittest

import torch
from PIL import Image

from src.data.manifest_dataset import (
    ManifestDataModule,
    ManifestImageDataset,
    build_eval_transform,
    build_train_transform,
    stratified_subset,
)


class ManifestDatasetTestCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        # 放在项目 artifacts/ 下，兼容限制系统 Temp 写入的沙箱环境；
        # 不使用 tempfile.mkdtemp（Python 3.14 Windows 下会带特殊权限导致子目录创建被拒）
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        cls.root = os.path.join(project_root, "artifacts", "_unit_test_tmp")
        cls._cleanup_dir(cls.root)
        os.makedirs(cls.root, exist_ok=True)
        # 构造 2 个类别、每类 train 4 / val 2 / test 2 张假图
        cls.records = []
        for cls_name in ("类甲", "类乙"):
            os.makedirs(os.path.join(cls.root, cls_name), exist_ok=True)
            for split, count in (("train", 4), ("val", 2), ("test", 2)):
                for i in range(count):
                    rel = f"{cls_name}/{split}_{i}.png"
                    with Image.new("RGB", (64 + i, 48 + i), color=(120, 80, 40)) as im:
                        im.save(os.path.join(cls.root, rel), format="PNG")
                    cls.records.append({"relative_path": rel, "class_name": cls_name, "split": split})

        cls.manifest_path = os.path.join(cls.root, "split_manifest.json")
        manifest = {
            "metadata": {
                "data_root": cls.root,
                "total_records": len(cls.records),
                "split_counts": {"train": 8, "val": 4, "test": 4},
                "split_fingerprint_sha256": "unit-test",
            },
            "records": cls.records,
        }
        with open(cls.manifest_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, ensure_ascii=False)

    @staticmethod
    def _cleanup_dir(target: str) -> None:
        if not os.path.exists(target):
            return
        for dirpath, dirnames, filenames in os.walk(target, topdown=False):
            for fn in filenames:
                try:
                    os.remove(os.path.join(dirpath, fn))
                except OSError:
                    pass
            for dn in dirnames:
                try:
                    os.rmdir(os.path.join(dirpath, dn))
                except OSError:
                    pass
        try:
            os.rmdir(target)
        except OSError:
            pass

    @classmethod
    def tearDownClass(cls) -> None:
        cls._cleanup_dir(cls.root)

    def test_transform_contract(self):
        ev = build_eval_transform(224)
        self.assertEqual(
            [type(t).__name__ for t in ev.transforms],
            ["Resize", "CenterCrop", "ToTensor", "Normalize"],
        )
        tr = build_train_transform(224)
        self.assertTrue(any("Random" in type(t).__name__ or "ColorJitter" == type(t).__name__ for t in tr.transforms))

    def test_mapping_and_item_loading(self):
        dm = ManifestDataModule(self.manifest_path, batch_size=2, num_workers=0, validate_on_init=True)
        self.assertEqual(dm.split_counts(), {"train": 8, "val": 4, "test": 4})
        self.assertEqual(len(dm.class_to_idx), 2)
        self.assertEqual(set(dm.class_to_idx.keys()), {"类甲", "类乙"})
        self.assertEqual(sorted(dm.class_to_idx.values()), [0, 1])
        self.assertEqual(set(dm.idx_to_class.keys()), {0, 1})

        ds = dm.build_datasets(with_test=True)
        x, y = ds["train"][0]
        self.assertEqual(tuple(x.shape), (3, 224, 224))
        self.assertIsInstance(y, int)
        integrity = dm.verify_integrity()
        self.assertTrue(integrity["counts_match_manifest"])
        self.assertEqual(integrity["cross_split_leaks"], 0)

    def test_stratified_subset_returns_dataset(self):
        dm = ManifestDataModule(self.manifest_path, batch_size=2, validate_on_init=False)
        ds = dm.build_datasets(with_test=False)["train"]
        sub = stratified_subset(ds, per_class=2, seed=42)
        self.assertIsInstance(sub, ManifestImageDataset)
        self.assertEqual(len(sub), 4)
        self.assertEqual(sub.class_distribution(), {"类甲": 2, "类乙": 2})
        sub2 = stratified_subset(ds, per_class=2, seed=42)
        self.assertEqual([r["relative_path"] for r in sub.records], [r["relative_path"] for r in sub2.records])

    def test_leak_detection(self):
        leaked_records = [dict(r) for r in self.records[:8]]
        # 把一条 train 记录伪装进 val
        leaked_records[-1] = dict(leaked_records[0], split="val")
        bad_path = os.path.join(self.root, "leak_manifest.json")
        with open(bad_path, "w", encoding="utf-8") as f:
            json.dump({
                "metadata": {"data_root": self.root, "total_records": len(leaked_records),
                             "split_counts": {"train": 7, "val": 1, "test": 0}},
                "records": leaked_records,
            }, f, ensure_ascii=False)
        dm = ManifestDataModule(bad_path, validate_on_init=False)
        integrity = dm.verify_integrity()
        self.assertGreaterEqual(integrity["cross_split_leaks"], 1)

    def test_mapping_roundtrip(self):
        dm = ManifestDataModule(self.manifest_path, validate_on_init=False)
        out = os.path.join(self.root, "out", "mapping.json")
        dm.save_mapping(out)
        dm2 = ManifestDataModule(self.manifest_path, mapping_path=out, validate_on_init=False)
        self.assertEqual(dm2.class_to_idx, dm.class_to_idx)


if __name__ == "__main__":
    unittest.main()
