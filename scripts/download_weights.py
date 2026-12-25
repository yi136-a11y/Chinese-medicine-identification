# -*- coding: utf-8 -*-
"""
从 GitHub Releases 下载正式训练权重与类别映射，并校验 SHA-256。

用法：
    python scripts/download_weights.py
    python scripts/download_weights.py --base-url https://github.com/yi136-a11y/Chinese-medicine-identification/releases/download/v1.0.0
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.request

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE_URL = (
    "https://github.com/yi136-a11y/Chinese-medicine-identification"
    "/releases/download/v1.0.0"
)


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: str) -> None:
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"下载 {url}\n  -> {dest}")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    # 若系统配置了 HTTP(S)_PROXY，urllib 会自动使用
    with urllib.request.urlopen(req, timeout=120) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)


def main() -> int:
    ap = argparse.ArgumentParser(description="下载正式模型权重")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "artifacts", "full_training")
    pth = os.path.join(out_dir, "best_model.pth")
    mapping = os.path.join(out_dir, "class_mapping.json")

    base = args.base_url.rstrip("/")
    _download(f"{base}/class_mapping.json", mapping)
    _download(f"{base}/best_model.pth", pth)

    local_sha = sha256_of(pth)
    print(f"best_model.pth SHA-256: {local_sha}")
    # 如果 Release 同时提供 model_sha256.txt，自动比对
    sha_file = os.path.join(out_dir, "model_sha256.txt")
    try:
        _download(f"{base}/model_sha256.txt", sha_file)
        with open(sha_file, "r", encoding="utf-8") as f:
            expected = f.read().strip().split()[0].lower()
        if expected and expected != local_sha.lower():
            raise SystemExit(f"[FATAL] 权重 SHA-256 不匹配：期望 {expected}，实际 {local_sha}")
        print("SHA-256 校验通过")
    except urllib.error.URLError:
        print("（未找到远端 model_sha256.txt，跳过远端哈希比对）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
