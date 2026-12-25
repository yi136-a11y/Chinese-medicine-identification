# -*- coding: utf-8 -*-
"""
从 GitHub Releases 下载正式模型权重（自动合并 <20MB 分片、解压并校验 SHA-256）。

Release 附件（tag: v1.0.0）需包含：
    best_model_part1.bin ... best_model_part5.bin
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

PART_NAMES = ['best_model_part1.bin', 'best_model_part2.bin', 'best_model_part3.bin', 'best_model_part4.bin', 'best_model_part5.bin']
PART_SHA256S = ['2ef89e5ebc9914e3cf08c1f19194cd4737d79595766182db592df6f47380965b', '07b6985a17368f40a92ffeeb9a2f6fb7fed32fe4ea0354307deb157a4f8940d4', 'c266bd397d2b6c94d10aa922da9df54f4085c0bfd64be7d1de669f3059d41b81', 'd9450abac9820294dc83a85b015bfcf243f60ebc71a02295ee2adcdf87e1d81c', 'b9bed39ef4b6d7612ad41f96f8d8f74eaacac512c0179e3e1244d130c44de968']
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
        part_paths = []
        for name, expected_sha in zip(PART_NAMES, PART_SHA256S):
            p = os.path.join(tmp_dir, name)
            _download(opener, f"{base}/{name}", p)
            got_sha = sha256_of(p)
            if got_sha != expected_sha.lower():
                raise SystemExit(f"[FATAL] 分片 {name} SHA-256 不匹配：期望 {expected_sha}，实际 {got_sha}")
            part_paths.append(p)
        print("[OK] 所有分片哈希校验通过，开始合并...", flush=True)

        zip_path = os.path.join(tmp_dir, "best_model.zip")
        with open(zip_path, "wb") as out:
            for p in part_paths:
                with open(p, "rb") as f:
                    shutil.copyfileobj(f, out, length=1 << 20)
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
