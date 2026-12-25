# -*- coding: utf-8 -*-
"""
从 GitHub Releases 下载正式模型权重（自动合并 5 个 <20MB zip 分片并校验 SHA-256）。

Release 附件（tag: v1.0.0）需包含：
    best_model_part1.zip ... best_model_part5.zip
    class_mapping.json

用法：
    python scripts/download_weights.py
    python scripts/download_weights.py --proxy http://127.0.0.1:7897
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import urllib.request
import zipfile

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_BASE_URL = (
    "https://github.com/yi136-a11y/Chinese-medicine-identification"
    "/releases/download/v1.0.0"
)

CONTAINER_NAMES = ['best_model_part1.zip', 'best_model_part2.zip', 'best_model_part3.zip', 'best_model_part4.zip', 'best_model_part5.zip']
CONTAINER_SHA256S = ['441073f688f00532c5bf48e93c54fe38155a8b7b44a06e89f547c42cae427566', '3e56a56a954a353e8bd5d36f406324d7eed7525a79e2aaf611f1ba8ef3474fb5', '64fd52af8ef1cb7ac5b6120286993f0e4a203149ca337099d9bb8fb83a4d0572', '397ee36180c81259390ec8cfe34daa7999ed2b0407b9e154e7dde3eaeeef805b', '4f19cde2938eeb79b38cc68303f603a82b1a468e648e005d08d3f0b9bca47818']
INNER_NAMES = ['best_model_part1.bin', 'best_model_part2.bin', 'best_model_part3.bin', 'best_model_part4.bin', 'best_model_part5.bin']
ZIP_SHA256 = "0243bcf7ac7d6acc304fc1555349747e6014de09743f4911b69c1c2eb9b5afcf"
PTH_SHA256 = "d663ec557602116cee340ec23dba545e61ae5d3bcc9c66c6997bc72d8aa18bc1"


def sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _opener(proxy: str | None):
    handlers = []
    if proxy:
        handlers.append(urllib.request.ProxyHandler({"http": proxy, "https": proxy}))
    return urllib.request.build_opener(*handlers)


def _download(opener, url: str, dest: str) -> None:
    print(f"下载 {url}\n  -> {dest}", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with opener.open(req, timeout=300) as resp, open(dest, "wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)


def main() -> int:
    ap = argparse.ArgumentParser(description="下载、合并并解压正式模型权重")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--proxy", default=None,
                    help="可选 HTTP 代理，例如 http://127.0.0.1:7897（默认读取系统/环境变量代理）")
    ap.add_argument("--force", action="store_true", help="即使本地已有权重也强制重新下载")
    args = ap.parse_args()

    out_dir = os.path.join(PROJECT_ROOT, "artifacts", "full_training")
    pth_path = os.path.join(out_dir, "best_model.pth")
    mapping = os.path.join(out_dir, "class_mapping.json")

    if not args.force and os.path.isfile(pth_path) and sha256_of(pth_path).lower() == PTH_SHA256:
        print(f"[OK] 本地权重已存在且哈希一致，无需重复下载: {pth_path}")
        return 0

    tmp_dir = os.path.join(out_dir, "_release_dl_tmp")
    if os.path.exists(tmp_dir):
        shutil.rmtree(tmp_dir, ignore_errors=True)
    os.makedirs(tmp_dir, exist_ok=True)
    os.makedirs(out_dir, exist_ok=True)

    opener = _opener(args.proxy)
    base = args.base_url.rstrip("/")
    try:
        _download(opener, f"{base}/class_mapping.json", mapping)
        zip_path = os.path.join(tmp_dir, "best_model.zip")
        with open(zip_path, "wb") as merged:
            for zname, expected_sha, inner_name in zip(CONTAINER_NAMES, CONTAINER_SHA256S, INNER_NAMES):
                zp = os.path.join(tmp_dir, zname)
                _download(opener, f"{base}/{zname}", zp)
                got_sha = sha256_of(zp)
                if got_sha != expected_sha.lower():
                    raise SystemExit(f"[FATAL] 分片 {zname} SHA-256 不匹配：期望 {expected_sha}，实际 {got_sha}")
                with zipfile.ZipFile(zp, "r") as zf:
                    merged.write(zf.read(inner_name))
        print("[OK] 所有 zip 分片校验通过，开始合并...", flush=True)

        if sha256_of(zip_path) != ZIP_SHA256.lower():
            raise SystemExit("[FATAL] 合并后的 zip 压缩包 SHA-256 不匹配")

        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extract("best_model.pth", path=out_dir)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    if sha256_of(pth_path).lower() != PTH_SHA256.lower():
        raise SystemExit("[FATAL] 解压后的 best_model.pth SHA-256 不匹配")

    print(f"[OK] 权重已就绪: {pth_path}")
    print(f"[OK] SHA-256 校验通过: {PTH_SHA256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
