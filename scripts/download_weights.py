# -*- coding: utf-8 -*-
"""
从 GitHub Releases 下载正式训练权重（zip 压缩包）与类别映射，解压并校验 SHA-256。

用法：
    python scripts/download_weights.py
    python scripts/download_weights.py --base-url https://github.com/yi136-a11y/Chinese-medicine-identification/releases/download/v1.0.0
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.error
import urllib.request
import zipfile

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
    print(f"下载 {url}\n  -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    # 若环境变量中配置了 HTTP(S)_PROXY，urllib 会自动使用
    with urllib.request.urlopen(req, timeout=300) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)


def main() -> int:
    ap = argparse.ArgumentParser(description="下载并解压正式模型权重")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "artifacts", "full_training")
    os.makedirs(out_dir, exist_ok=True)
    zip_path = os.path.join(out_dir, "best_model.zip")
    pth_path = os.path.join(out_dir, "best_model.pth")
    mapping = os.path.join(out_dir, "class_mapping.json")
    sha_file = os.path.join(out_dir, "model_sha256.txt")

    base = args.base_url.rstrip("/")
    _download(f"{base}/class_mapping.json", mapping)
    _download(f"{base}/model_sha256.txt", sha_file)
    _download(f"{base}/best_model.zip", zip_path)

    with open(sha_file, "r", encoding="utf-8") as f:
        expected = f.read().strip().split()[0].lower()

    with zipfile.ZipFile(zip_path, "r") as zf:
        if "best_model.pth" not in zf.namelist():
            raise SystemExit("[FATAL] best_model.zip 内未找到 best_model.pth")
        zf.extract("best_model.pth", path=out_dir)

    local_sha = sha256_of(pth_path).lower()
    if local_sha != expected:
        raise SystemExit(f"[FATAL] 权重 SHA-256 不匹配：期望 {expected}，实际 {local_sha}")

    # 解压并校验通过后删除压缩包，节省 270MB 磁盘空间
    try:
        os.remove(zip_path)
    except OSError:
        pass

    print(f"[OK] 权重已就绪: {pth_path}")
    print(f"[OK] SHA-256 校验通过: {local_sha}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
