"""Download lightweight public prefix-reuse trace subsets (Mooncake FAST'25 & Qwen-Bailian)."""

from __future__ import annotations

import json
import os
import sys
from typing import Any

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TRACES_DIR = os.path.join(ROOT, "traces")

TRACE_SPECS: list[dict[str, Any]] = [
    {
        "name": "mooncake_synthetic",
        "filename": "synthetic_trace.jsonl",
        "urls": [
            "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/synthetic_trace.jsonl",
        ],
        "max_lines": 5000,
        "blk_toks": 512,
    },
    {
        "name": "mooncake_conversation",
        "filename": "conversation_trace.jsonl",
        "urls": [
            "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl",
        ],
        "max_lines": 5000,
        "blk_toks": 512,
    },
    {
        "name": "mooncake_toolagent",
        "filename": "toolagent_trace.jsonl",
        "urls": [
            "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl",
        ],
        "max_lines": 5000,
        "blk_toks": 512,
    },
    {
        "name": "qwen_traceA",
        "filename": "qwen_traceA_blksz_16.jsonl",
        "urls": [
            "https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/raw/refs/heads/main/qwen_traceA_blksz_16.jsonl",
            "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_traceA_blksz_16.jsonl",
        ],
        "max_lines": 10000,
        "blk_toks": 16,
    },
    {
        "name": "qwen_traceB",
        "filename": "qwen_traceB_blksz_16.jsonl",
        "urls": [
            "https://github.com/alibaba-edu/qwen-bailian-usagetraces-anon/raw/refs/heads/main/qwen_traceB_blksz_16.jsonl",
            "https://media.githubusercontent.com/media/alibaba-edu/qwen-bailian-usagetraces-anon/main/qwen_traceB_blksz_16.jsonl",
        ],
        "max_lines": 5000,
        "blk_toks": 16,
    },
]


def _validate_jsonl(path: str) -> tuple[int, dict[str, Any]]:
    count = 0
    first_obj = None
    last_obj = None
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            if first_obj is None:
                first_obj = obj
            last_obj = obj
            count += 1
    if count == 0 or first_obj is None:
        raise ValueError(f"Empty trace file: {path}")
    for key in ("input_length", "hash_ids"):
        if key not in first_obj or key not in last_obj:
            raise ValueError(f"Trace {path} missing required key {key!r}")
    return count, first_obj


def _stream_download(url: str, dst_path: str, max_lines: int) -> int:
    print(f"  Fetching up to {max_lines} lines from {url}", flush=True)
    with requests.get(url, stream=True, timeout=60, allow_redirects=True) as resp:
        resp.raise_for_status()
        lines_written = 0
        first_line = None
        with open(dst_path, "w", encoding="utf-8", newline="\n") as out:
            for raw_line in resp.iter_lines(decode_unicode=False):
                if not raw_line:
                    continue
                line_str = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, (bytes, bytearray)) else raw_line
                if first_line is None:
                    first_line = line_str
                    if first_line.startswith("version https://git-lfs.github.com/spec/v1"):
                        raise RuntimeError("LFS_POINTER")
                out.write(line_str + "\n")
                lines_written += 1
                if lines_written >= max_lines:
                    break
    return lines_written


def download_all(force: bool = False) -> dict[str, Any]:
    os.makedirs(TRACES_DIR, exist_ok=True)
    manifest: dict[str, Any] = {}
    total_bytes = 0

    for spec in TRACE_SPECS:
        dst = os.path.join(TRACES_DIR, spec["filename"])
        if os.path.exists(dst) and not force:
            try:
                cnt, sample = _validate_jsonl(dst)
                sz = os.path.getsize(dst)
                total_bytes += sz
                print(f"[SKIP] {spec['filename']}: {cnt} lines, {sz/1e6:.2f} MB (already valid)", flush=True)
                manifest[spec["name"]] = {
                    "path": dst, "lines": cnt, "bytes": sz,
                    "blk_toks": spec["blk_toks"], "sample_keys": list(sample.keys()),
                }
                continue
            except Exception:
                print(f"[REDOWNLOAD] {spec['filename']} failed validation", flush=True)

        print(f"\n[{spec['name']}] -> {spec['filename']}", flush=True)
        last_err: Exception | None = None
        ok = False
        for url in spec["urls"]:
            try:
                _stream_download(url, dst, spec["max_lines"])
                cnt, sample = _validate_jsonl(dst)
                sz = os.path.getsize(dst)
                total_bytes += sz
                print(f"  OK: {cnt} lines, {sz/1e6:.2f} MB | keys={list(sample.keys())}", flush=True)
                manifest[spec["name"]] = {
                    "path": dst, "lines": cnt, "bytes": sz,
                    "blk_toks": spec["blk_toks"], "sample_keys": list(sample.keys()),
                    "source_url": url,
                }
                ok = True
                break
            except Exception as exc:
                last_err = exc
                print(f"  [WARN] {url} -> {exc}", flush=True)
                if os.path.exists(dst):
                    os.remove(dst)
        if not ok:
            raise RuntimeError(f"Failed to download {spec['name']}: {last_err}")

    manifest_path = os.path.join(TRACES_DIR, "manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nAll traces ready ({total_bytes/1e6:.2f} MB total). Manifest: {manifest_path}", flush=True)
    return manifest


if __name__ == "__main__":
    download_all(force="--force" in sys.argv)
