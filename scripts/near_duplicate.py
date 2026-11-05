# -*- coding: utf-8 -*-
"""近似重复检测模块（dHash 感知哈希），供 prepare_dataset.py 调用。

思路
----
精确 SHA-256 只能发现「字节完全一致」的文件；但同一味药材的连拍、
同一张图的不同压缩/缩放版本，哈希完全不同，却会让训练集与测试集
出现近乎一样的画面，造成准确率虚高。

本模块用 64 位 dHash（差值哈希）：
  1. 转灰度 → 缩放到 9x8 → 逐行比较相邻像素大小关系 → 得到 64 bit 指纹。
  2. 两张图汉明距离 <= threshold（默认 6）即视为近似重复。
  3. 用「并查集」把相互近似的图合并成连通分量，整体作为一个簇。
  4. 同一簇内的图片只允许落在同一个划分集合里。

为保证可复现：簇内排序按 relative_path，代表文件取第一个。
"""

from __future__ import annotations

import os
from collections import defaultdict

try:
    from PIL import Image
except ImportError:  # pragma: no cover
    Image = None

HASH_BITS = 64


def dhash64(path: str, size: int = 8) -> int:
    """计算 64 位差值哈希。异常时返回 None。"""
    try:
        with Image.open(path) as im:
            im = im.convert("L").resize((size + 1, size), Image.Resampling.LANCZOS)
            px = list(im.getdata())
    except Exception:
        return None

    value = 0
    for row in range(size):
        base = row * (size + 1)
        for col in range(size):
            left = px[base + col]
            right = px[base + col + 1]
            value = (value << 1) | (1 if left > right else 0)
    return value


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


class _UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))
        self.rank = [0] * n

    def find(self, x):
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return False
        if self.rank[ra] < self.rank[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        if self.rank[ra] == self.rank[rb]:
            self.rank[ra] += 1
        return True


def find_near_duplicate_clusters(records, threshold: int = 6, progress=None):
    """对 records（需含 relative_path / absolute_path）聚类。

    返回
    ----
    clusters : list[dict]  每个近似重复簇
    index_map: dict  relative_path -> cluster_id（未命中任何簇的不在字典里）
    stats    : dict  统计信息
    """
    hashes = {}
    failed = []
    total = len(records)
    for i, rec in enumerate(records, 1):
        h = dhash64(rec["absolute_path"])
        if h is None:
            failed.append(rec["relative_path"])
        else:
            hashes[rec["relative_path"]] = h
        if progress and i % 1000 == 0:
            progress(f"  [近似重复] 已计算哈希 {i}/{total}")

    paths = sorted(hashes)
    idx = {p: i for i, p in enumerate(paths)}
    uf = _UnionFind(len(paths))

    # 分桶加速：先按高 16 位分桶，再比较同桶与相邻桶
    buckets = defaultdict(list)
    for p in paths:
        buckets[hashes[p] >> 48].append(p)

    pair_count = 0
    for key in sorted(buckets):
        items = buckets[key]
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i], items[j]
                if hamming(hashes[a], hashes[b]) <= threshold:
                    if uf.union(idx[a], idx[b]):
                        pair_count += 1
        for nkey in (key - 1, key + 1):
            if nkey not in buckets:
                continue
            for a in items:
                for b in buckets[nkey]:
                    if hamming(hashes[a], hashes[b]) <= threshold:
                        if uf.union(idx[a], idx[b]):
                            pair_count += 1

    members = defaultdict(list)
    for p in paths:
        members[uf.find(idx[p])].append(p)

    clusters = []
    index_map = {}
    cid = 0
    for root, plist in sorted(members.items(), key=lambda kv: min(kv[1])):
        if len(plist) < 2:
            continue
        cid += 1
        cluster_id = f"ND{cid:04d}"
        plist = sorted(plist)
        for p in plist:
            index_map[p] = cluster_id
        clusters.append({
            "cluster_id": cluster_id,
            "size": len(plist),
            "representative": plist[0],
            "members": plist,
        })

    stats = {
        "hash_failed_count": len(failed),
        "hashed_count": len(hashes),
        "merge_count": pair_count,
        "cluster_count": len(clusters),
        "files_in_clusters": sum(c["size"] for c in clusters),
        "redundant_in_clusters": sum(c["size"] - 1 for c in clusters),
        "threshold": threshold,
    }
    return clusters, index_map, stats
