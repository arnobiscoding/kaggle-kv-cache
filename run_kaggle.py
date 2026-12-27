"""Single-entry-point Kaggle (Linux + CUDA) KV-Cache Lifecycle Benchmark runner.

Executes the complete pipeline in one script:
  1. Hardware detection & GGUF KV metadata extraction
  2. Linux cold vs. warm disk benchmark (POSIX_FADV_DONTNEED) + synced sequential write
  3. llama-bench CUDA GPU prefill calibration (p=256..4096, fitted alpha0/alpha1/alpha2 + R^2)
  4. Public trace download (Mooncake FAST'25 & Alibaba Qwen-Bailian subsets)
  5. Full 6-mode (B0-B4 + Oracle) simulation sweeps (Experiments A-D)
  6. Live 20-request llama-server slot persistence validation (with POSIX_FADV_DONTNEED)
  7. 5 PNG charts + standalone self-contained HTML report (results/report.html)
"""

from __future__ import annotations

import argparse
import base64
import csv
import html
import json
import os
import shutil
import subprocess
import sys
import time
from collections import OrderedDict
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import psutil
import requests

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from scripts.download_traces import download_all as _download_traces_base
from src.kv_models import (
    equivalent_compute_bw_mbs,
    kv_bytes_per_token,
    project_ssd_lifetime_years,
    read_gguf_kv_params,
)
from src.kv_sim import HWProfile, TierCache, VALID_MODES, filter_top_sessions, load_trace, simulate

GIB = 1024 ** 3
CHUNK_BYTES = 4 * 1024 * 1024

MODE_LABELS = {
    "recompute": "B0: Recompute",
    "ram_lru": "B1: RAM-LRU",
    "naive_ssd": "B2: Naive SSD",
    "ca_ssd": "B3: CA-SSD-LRU",
    "pgdsf_saria": "B4: PGDSF+SARIA",
    "oracle": "Oracle (Inf RAM)",
}
MODE_COLORS = {
    "recompute": "#94a3b8",
    "ram_lru": "#64748b",
    "naive_ssd": "#e11d48",
    "ca_ssd": "#d97706",
    "pgdsf_saria": "#0d9488",
    "oracle": "#2563eb",
}
TRACE_NAMES = {
    "mooncake_synthetic": "Mooncake Synthetic",
    "mooncake_conversation": "Mooncake Conversation",
    "mooncake_toolagent": "Mooncake ToolAgent",
    "qwen_traceA": "Qwen-Bailian TraceA (To-C)",
    "qwen_traceB": "Qwen-Bailian TraceB (To-B)",
    "qwen_single_user_top15": "Single-User Top-15 (TraceA)",
}


def find_llama_bin(name: str, explicit_dir: str | None = None) -> str:
    """Locate llama-bench or llama-server on PATH or common Kaggle build paths."""
    candidates = []
    if explicit_dir:
        candidates.append(os.path.join(explicit_dir, name))
    which = shutil.which(name)
    if which:
        candidates.append(which)
    for base in (
        "/kaggle/working/llama.cpp/build/bin",
        "/kaggle/working/llama.cpp/bin",
        os.path.join(os.getcwd(), "llama.cpp", "build", "bin"),
        "/usr/local/bin",
    ):
        candidates.append(os.path.join(base, name))
    for p in candidates:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    raise FileNotFoundError(f"Could not find executable {name!r}. Checked: {candidates}")


def evict_os_page_cache(filepath: str) -> None:
    """Drop file pages from Linux OS page cache (no root required)."""
    if not hasattr(os, "posix_fadvise") or not os.path.exists(filepath):
        return
    fd = os.open(filepath, os.O_RDONLY)
    try:
        os.fsync(fd)
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    finally:
        os.close(fd)


def get_system_info() -> dict[str, Any]:
    gpu_name = "CPU-only"
    gpu_mem_mib = 0
    if shutil.which("nvidia-smi"):
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            ).strip().splitlines()[0]
            parts = [x.strip() for x in out.split(",")]
            gpu_name = parts[0]
            gpu_mem_mib = int(float(parts[1]))
        except Exception:
            pass
    vm = psutil.virtual_memory()
    disk = shutil.disk_usage("/")
    return {
        "platform": sys.platform,
        "cpu_count": os.cpu_count() or 1,
        "ram_total_gb": round(vm.total / GIB, 2),
        "ram_avail_gb": round(vm.available / GIB, 2),
        "gpu_name": gpu_name,
        "gpu_mem_mib": gpu_mem_mib,
        "disk_free_gb": round(disk.free / GIB, 2),
        "disk_total_gb": round(disk.total / GIB, 2),
        "disk_fill_pct": round(100.0 * disk.used / max(disk.total, 1), 1),
    }


def _linear_fit(xs_bytes: list[int], ys_ms: list[float]) -> dict[str, float]:
    x = np.array(xs_bytes, dtype=np.float64)
    y = np.array(ys_ms, dtype=np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    y_pred = intercept + slope * x
    ss_res = float(np.sum((y - y_pred) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    bw_mbs = (1.0 / slope) / 1000.0 if slope > 0 else 0.0
    return {
        "beta0_ms": round(max(0.0, float(intercept)), 3),
        "bw_mbs": round(float(bw_mbs), 2),
        "r2": round(float(r2), 6),
    }


def bench_disk(slot_dir: str, b_tok_q8: int) -> dict[str, Any]:
    """Benchmark cold (POSIX_FADV_DONTNEED) vs warm disk read & synced sequential write."""
    print("\n=== [1/6] Disk I/O Benchmark (Cold vs. Warm) ===", flush=True)
    tmp_dir = os.path.join(slot_dir, "_disk_bench_tmp")
    os.makedirs(tmp_dir, exist_ok=True)
    src_chunk = os.urandom(CHUNK_BYTES)
    rows = []
    try:
        for n_tok in (512, 1024, 2048, 4096, 8192):
            size_b = n_tok * b_tok_q8
            fpath = os.path.join(tmp_dir, f"slot_{n_tok}.bin")
            t0 = time.perf_counter()
            rem = size_b
            with open(fpath, "wb", buffering=0) as f:
                while rem > 0:
                    n = min(rem, len(src_chunk))
                    f.write(memoryview(src_chunk)[:n])
                    rem -= n
                f.flush()
                os.fsync(f.fileno())
            wr_ms = (time.perf_counter() - t0) * 1000.0

            warm_ms_list = []
            for _ in range(3):
                t0 = time.perf_counter()
                with open(fpath, "rb", buffering=1024 * 1024) as f:
                    while f.read(CHUNK_BYTES):
                        pass
                warm_ms_list.append((time.perf_counter() - t0) * 1000.0)

            cold_ms_list = []
            for _ in range(3):
                evict_os_page_cache(fpath)
                t0 = time.perf_counter()
                with open(fpath, "rb", buffering=0) as f:
                    while f.read(CHUNK_BYTES):
                        pass
                cold_ms_list.append((time.perf_counter() - t0) * 1000.0)

            os.remove(fpath)
            size_mb = size_b / 1e6
            warm_med = float(np.median(warm_ms_list))
            cold_med = float(np.median(cold_ms_list))
            row = {
                "n_tokens": n_tok,
                "size_bytes": size_b,
                "size_mib": round(size_b / (1024 ** 2), 2),
                "write_ms": round(wr_ms, 2),
                "write_mbs": round(size_mb / (wr_ms / 1000.0), 1),
                "warm_read_ms": round(warm_med, 2),
                "warm_read_mbs": round(size_mb / (warm_med / 1000.0), 1),
                "cold_read_ms": round(cold_med, 2),
                "cold_read_mbs": round(size_mb / (cold_med / 1000.0), 1),
            }
            rows.append(row)
            print(
                f"  {n_tok:>5} tok ({row['size_mib']:>6.1f} MiB): "
                f"write={row['write_mbs']:>7.1f} MB/s | cold={row['cold_read_mbs']:>7.1f} MB/s | "
                f"warm={row['warm_read_mbs']:>7.1f} MB/s",
                flush=True,
            )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    xs = [r["size_bytes"] for r in rows]
    return {
        "method_cold": "Linux os.fsync + os.posix_fadvise(POSIX_FADV_DONTNEED)" if hasattr(os, "posix_fadvise") else "Unbuffered fallback",
        "method_warm": "Buffered Python read() immediately after write",
        "rows": rows,
        "cold_fit": _linear_fit(xs, [r["cold_read_ms"] for r in rows]),
        "warm_fit": _linear_fit(xs, [r["warm_read_ms"] for r in rows]),
        "write_fit": _linear_fit(xs, [r["write_ms"] for r in rows]),
    }


def _fit_prefill(points: list[dict[str, Any]]) -> dict[str, Any]:
    ls = np.array([float(p["n_prompt"]) for p in points], dtype=np.float64)
    ts = np.array([float(p["avg_ms"]) for p in points], dtype=np.float64)

    def r2(y_t: np.ndarray, y_p: np.ndarray) -> float:
        ss_res = float(np.sum((y_t - y_p) ** 2))
        ss_tot = float(np.sum((y_t - np.mean(y_t)) ** 2))
        return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0

    c2, c1, c0 = np.polyfit(ls, ts, 2)
    if c2 < 0.0:
        c1, c0 = np.polyfit(ls, ts, 1)
        c2 = 0.0
    if c0 < 0.0:
        if c2 > 0.0:
            X = np.column_stack([ls, ls * ls])
            coef, _, _, _ = np.linalg.lstsq(X, ts, rcond=None)
            c0, c1, c2 = 0.0, max(0.0, float(coef[0])), max(0.0, float(coef[1]))
        else:
            c0 = 0.0
            c1 = float(np.sum(ls * ts) / np.sum(ls * ls))
    y_fit = c0 + c1 * ls + c2 * ls * ls
    return {
        "alpha0_ms": float(c0),
        "alpha1_ms": float(c1),
        "alpha2_ms": float(c2),
        "r2": round(r2(ts, y_fit), 6),
    }


def calibrate_gpu(llama_bench: str, model_path: str, n_gpu_layers: int) -> dict[str, Any]:
    print(f"\n=== [2/6] llama-bench Prefill Calibration (ngl={n_gpu_layers}) ===", flush=True)
    # Warm-up
    subprocess.run(
        [llama_bench, "-m", model_path, "-p", "512", "-n", "0", "-r", "1",
         "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0", "-ngl", str(n_gpu_layers), "-o", "json"],
        capture_output=True, text=True, check=True, timeout=300,
    )
    cmd = [
        llama_bench, "-m", model_path,
        "-p", "256,512,1024,2048,4096", "-n", "0", "-r", "3",
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q8_0",
        "-ngl", str(n_gpu_layers), "-o", "json",
    ]
    print(f"  >> {' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=900)
    raw = json.loads(proc.stdout)
    points = sorted(
        [
            {
                "n_prompt": int(r["n_prompt"]),
                "avg_ms": round(float(r["avg_ns"]) / 1e6, 3),
                "stddev_ms": round(float(r.get("stddev_ns", 0.0)) / 1e6, 3),
                "avg_tok_s": round(float(r.get("avg_ts", 0.0)), 2),
            }
            for r in raw
        ],
        key=lambda x: x["n_prompt"],
    )
    for p in points:
        print(f"  p={p['n_prompt']:>4}: {p['avg_tok_s']:>7.1f} tok/s ({p['avg_ms']:>7.1f} ms ± {p['stddev_ms']:.1f})", flush=True)
    fit = _fit_prefill(points)
    pp512 = next((p["avg_tok_s"] for p in points if p["n_prompt"] == 512), points[0]["avg_tok_s"])
    print(
        f"  Fit: alpha0={fit['alpha0_ms']:.2f}ms, alpha1={fit['alpha1_ms']:.4f}ms/tok, "
        f"alpha2={fit['alpha2_ms']:.3e}ms/tok^2, R^2={fit['r2']:.5f}",
        flush=True,
    )
    return {"pp512_tok_s": pp512, "points": points, "fit": fit}


def run_simulations(profiles: dict[str, Any], manifest: dict[str, Any], max_reqs: int, ram_gib: float) -> dict[str, Any]:
    print("\n=== [4/6] Running Two-Tier KV-Cache Simulation Sweeps ===", flush=True)
    loaded = {name: (load_trace(info["path"], max_reqs=max_reqs), int(info["blk_toks"])) for name, info in manifest.items()}
    loaded["qwen_single_user_top15"] = (
        filter_top_sessions(manifest["qwen_traceA"]["path"], top_k=15, max_scan_lines=10000),
        16,
    )

    fit = profiles["gpu"]["fit"]
    cold = profiles["disk"]["cold_fit"]

    def make_hw(kv_dtype: str, r_gib: float) -> HWProfile:
        return HWProfile(
            name=f"kaggle_{kv_dtype}",
            b_tok=int(profiles["kv_bytes_per_token"][kv_dtype]),
            alpha0_ms=float(fit["alpha0_ms"]),
            alpha1_ms=float(fit["alpha1_ms"]),
            alpha2_ms=float(fit["alpha2_ms"]),
            beta0_ms=float(cold["beta0_ms"]),
            bw_ssd_mbs=float(cold["bw_mbs"]),
            ram_bytes=int(r_gib * GIB),
            ssd_bytes=16 * GIB,
        )

    hw_main = make_hw("q8_0", ram_gib)
    exp_a, exp_b, exp_c, exp_d = [], [], [], []

    for tname, (reqs, blk_toks) in loaded.items():
        b2_wr = None
        for mode in VALID_MODES:
            res = simulate(hw_main, mode, requests_iter=reqs, blk_toks=blk_toks, max_reqs=max_reqs)
            if mode == "naive_ssd":
                b2_wr = res["ssd_written_GiB"]
            wr_red = round(100.0 * (b2_wr - res["ssd_written_GiB"]) / b2_wr, 2) if (b2_wr and b2_wr > 0) else 0.0
            exp_a.append({"experiment": "A", "trace": tname, "kv_dtype": "q8_0", "ram_gib": ram_gib,
                          "write_reduction_vs_b2_%": wr_red, **res})
        print(f"  [Exp A] {tname} done", flush=True)

    # Exp B: RAM budget (laptop-tight 0.5-2.0 GiB up to Kaggle T4/host-RAM 8.0-16.0 GiB) & f16 vs q8_0
    reqs_qa, blk_qa = loaded["qwen_traceA"]
    for dt in ("q8_0", "f16"):
        for r_gib in (0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 16.0):
            hw_b = make_hw(dt, r_gib)
            b2_wr = None
            for mode in ("ram_lru", "naive_ssd", "pgdsf_saria", "oracle"):
                res = simulate(hw_b, mode, requests_iter=reqs_qa, blk_toks=blk_qa, max_reqs=max_reqs)
                if mode == "naive_ssd":
                    b2_wr = res["ssd_written_GiB"]
                wr_red = round(100.0 * (b2_wr - res["ssd_written_GiB"]) / b2_wr, 2) if (b2_wr and b2_wr > 0) else 0.0
                exp_b.append({"experiment": "B", "trace": "qwen_traceA", "kv_dtype": dt, "ram_gib": r_gib,
                              "write_reduction_vs_b2_%": wr_red, **res})
    print("  [Exp B] RAM budget sweep (0.5–16.0 GiB, q8_0 vs f16) done", flush=True)

    # Exp C: SARIA-Ghost sensitivity on mooncake_toolagent
    reqs_ta, blk_ta = loaded["mooncake_toolagent"]
    b2_ref = simulate(hw_main, "naive_ssd", requests_iter=reqs_ta, blk_toks=blk_ta, max_reqs=max_reqs)
    for te in (1, 2, 3):
        for tr in (1, 2, 3):
            res = simulate(hw_main, "pgdsf_saria", requests_iter=reqs_ta, blk_toks=blk_ta,
                           max_reqs=max_reqs, theta_e=te, theta_r=tr)
            wr_red = round(100.0 * (b2_ref["ssd_written_GiB"] - res["ssd_written_GiB"]) / max(b2_ref["ssd_written_GiB"], 1e-9), 2)
            p50_d = round(100.0 * (res["p50_ttft_ms"] - b2_ref["p50_ttft_ms"]) / max(b2_ref["p50_ttft_ms"], 1e-6), 2)
            exp_c.append({"experiment": "C", "trace": "mooncake_toolagent", "theta_e": te, "theta_r": tr,
                          "write_reduction_vs_b2_%": wr_red, "p50_delta_vs_b2_%": p50_d, **res})

    # Exp D: SSD Endurance projection (512 GB TLC, 0.3 DWPD, 5 yr, WAF_dev=1.5)
    for tname in ("mooncake_conversation", "mooncake_toolagent", "qwen_traceA"):
        for r in [x for x in exp_a if x["trace"] == tname and x["mode"] in ("naive_ssd", "pgdsf_saria")]:
            wr_per_req = r["ssd_written_GiB"] / max(r["n_reqs"], 1)
            for rpd in (100, 500, 2000):
                proj = project_ssd_lifetime_years(wr_per_req * rpd, capacity_tb=0.512, dwpd=0.3, warranty_years=5, waf_dev=1.5)
                exp_d.append({"trace": tname, "mode": r["mode"], "reqs_per_day": rpd,
                              "wr_per_req_mib": round(wr_per_req * 1024.0, 2), **proj})

    return {"exp_a": exp_a, "exp_b": exp_b, "exp_c": exp_c, "exp_d_endurance": exp_d}


def _build_document(topic: str, target_words: int = 500) -> str:
    paras = [
        f"Section {{i}} — Technical specification for {topic}. Local LLM inference coordinates compute budgets, DRAM capacity, and SSD endurance.",
        f"Note {{i}} regarding {topic}: grouped-query attention shares key and value projections across multiple query heads, reducing per-token KV cache memory.",
        f"Guideline {{i}} for {topic}: prefix caching relies on contiguous hash chaining so evicting an early block invalidates downstream suffix blocks.",
        f"Storage analysis {{i}} covering {topic}: sequential append-only KV writes keep device write amplification near unity while avoiding random overwrite stalls.",
    ]
    chunks = [f"SYSTEM DOCUMENT [{topic}]:\n"]
    words, idx = 4, 1
    while words < target_words:
        p = paras[idx % len(paras)].format(i=idx)
        chunks.append(p + "\n\n")
        words += len(p.split())
        idx += 1
    return "".join(chunks)


def run_live_validation(
    llama_server: str,
    model_path: str,
    slot_dir: str,
    profiles: dict[str, Any],
    n_gpu_layers: int,
    port: int = 8088,
) -> dict[str, Any]:
    print("\n=== [5/6] Live llama-server 20-Request Validation (Cold POSIX_FADV_DONTNEED) ===", flush=True)
    os.makedirs(slot_dir, exist_ok=True)
    base_url = f"http://127.0.0.1:{port}"
    log_path = os.path.join(os.path.dirname(slot_dir), "results", "llama_server.log")
    os.makedirs(os.path.dirname(log_path), exist_ok=True)

    fit = profiles["gpu"]["fit"]
    cold = profiles["disk"]["cold_fit"]
    hw = HWProfile(
        name="kaggle_live",
        b_tok=int(profiles["kv_bytes_per_token"]["q8_0"]),
        alpha0_ms=float(fit["alpha0_ms"]),
        alpha1_ms=float(fit["alpha1_ms"]),
        alpha2_ms=float(fit["alpha2_ms"]),
        beta0_ms=float(cold["beta0_ms"]),
        bw_ssd_mbs=float(cold["bw_mbs"]),
        ram_bytes=2 * int(profiles["kv_bytes_per_token"]["q8_0"]) * 700,
        ssd_bytes=16 * GIB,
    )

    cmd = [
        llama_server, "-m", model_path, "-c", "8192", "-np", "1",
        "-sps", "0.0", "--cache-ram", "0", "--slots",
        "--slot-save-path", slot_dir,
        "-ctk", "q8_0", "-ctv", "q8_0", "-fa", "on",
        "--port", str(port), "-ngl", str(n_gpu_layers),
    ]
    lf = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, text=True)
    ps_proc = psutil.Process(proc.pid)

    def wait_healthy() -> None:
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 120:
            if proc.poll() is not None:
                lf.flush()
                tail = open(log_path, encoding="utf-8", errors="replace").read()[-2000:]
                raise RuntimeError(f"llama-server exited early:\n{tail}")
            try:
                if requests.get(f"{base_url}/health", timeout=2).status_code == 200:
                    print(f"  llama-server healthy in {time.perf_counter()-t0:.1f}s (pid={proc.pid})", flush=True)
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
        raise TimeoutError("llama-server health timeout")

    def tokenize(text: str) -> list[int]:
        r = requests.post(f"{base_url}/tokenize", json={"content": text}, timeout=30)
        r.raise_for_status()
        return list(r.json().get("tokens", []))

    def slot_op(action: str, filename: str | None = None) -> tuple[dict[str, Any], float]:
        if action == "restore" and filename:
            evict_os_page_cache(os.path.join(slot_dir, filename))
        t0 = time.perf_counter()
        r = requests.post(
            f"{base_url}/slots/0?action={action}",
            json={"filename": filename} if filename else None,
            timeout=120,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        return r.json(), dt_ms

    def complete(prompt: str, n_predict: int = 1, cache_prompt: bool = True) -> dict[str, Any]:
        t0 = time.perf_counter()
        r = requests.post(
            f"{base_url}/completion",
            json={"prompt": prompt, "n_predict": n_predict, "cache_prompt": cache_prompt, "id_slot": 0, "temperature": 0.0},
            timeout=300,
        )
        wall_ms = (time.perf_counter() - t0) * 1000.0
        r.raise_for_status()
        body = r.json()
        t = body.get("timings", {})
        return {
            "wall_ttft_ms": wall_ms,
            "cache_n": int(t.get("cache_n", 0)),
            "prompt_n": int(t.get("prompt_n", 0)),
            "prompt_ms": float(t.get("prompt_ms", 0.0)),
            "rss_gib": ps_proc.memory_info().rss / GIB,
        }

    def cleanup_prefix(pfx: str) -> None:
        for fn in os.listdir(slot_dir):
            if fn.startswith(pfx):
                try:
                    os.remove(os.path.join(slot_dir, fn))
                except OSError:
                    pass

    all_rows, summaries, iobench = [], {}, []
    try:
        wait_healthy()
        # Slot I/O microbenchmark
        for tw in (250, 500, 1000, 1500):
            doc = _build_document(f"IOBench_{tw}", target_words=tw)
            n_tok = len(tokenize(doc))
            slot_op("erase")
            cp = complete(doc, n_predict=0, cache_prompt=True)
            fn = f"iobench_{n_tok}.bin"
            _, sv_ms = slot_op("save", fn)
            fsize = os.path.getsize(os.path.join(slot_dir, fn))
            slot_op("erase")
            _, rs_ms = slot_op("restore", fn)
            ch = complete(doc + "\nOne word:", n_predict=1, cache_prompt=True)
            os.remove(os.path.join(slot_dir, fn))
            iobench.append({
                "n_tokens": n_tok,
                "file_mib": round(fsize / (1024 ** 2), 2),
                "bytes_per_tok": round(fsize / max(n_tok, 1), 1),
                "prefill_ms": round(cp["prompt_ms"], 2),
                "save_ms": round(sv_ms, 2),
                "restore_cold_ms": round(rs_ms, 2),
                "verified_cache_n": ch["cache_n"],
                "reuse_%": round(100.0 * ch["cache_n"] / max(ch["cache_n"] + ch["prompt_n"], 1), 2),
            })
            print(f"  IOBench {n_tok:>4} tok ({fsize/(1024**2):>5.1f} MiB): prefill={cp['prompt_ms']:>7.1f}ms | save={sv_ms:>5.1f}ms | cold_restore={rs_ms:>5.1f}ms | cache_n={ch['cache_n']}", flush=True)

        # 20-request multi-session workload
        docs = {
            "P0_RAG_Systems": _build_document("Distributed KV-Cache Systems", 500),
            "P1_RAG_Flash": _build_document("Consumer NVMe Flash Endurance", 500),
            "P2_RAG_Attention": _build_document("Grouped-Query Attention Layouts", 500),
            "P3_RAG_Serving": _build_document("Local llama.cpp Serving Config", 500),
            **{f"U{i}_OneOff": _build_document(f"Unique Transient Query {i}", 500) for i in range(6)},
        }
        tok_counts = {k: len(tokenize(v)) for k, v in docs.items()}
        schedule = [
            ("P0_RAG_Systems", "List the main cache eviction trade-off concisely."),
            ("P1_RAG_Flash", "Explain write amplification in two sentences."),
            ("P0_RAG_Systems", "How does hash chaining ensure prefix soundness?"),
            ("U0_OneOff", "Give a one-sentence summary."),
            ("P2_RAG_Attention", "What is the benefit of shared KV heads?"),
            ("U1_OneOff", "Name one metric to track."),
            ("P0_RAG_Systems", "Why do tails evict before roots?"),
            ("P1_RAG_Flash", "What happens at high SSD fill?"),
            ("U2_OneOff", "Provide a brief takeaway."),
            ("P3_RAG_Serving", "Why disable slot similarity heuristics?"),
            ("P0_RAG_Systems", "Compare LRU and PGDSF briefly."),
            ("U3_OneOff", "State one latency pitfall."),
            ("P2_RAG_Attention", "Contrast f16 and q8_0 KV memory cost."),
            ("P1_RAG_Flash", "How does SARIA-Ghost filter one-hit wonders?"),
            ("U4_OneOff", "Summarize in one line."),
            ("P0_RAG_Systems", "What is an immutable prefix snapshot?"),
            ("P3_RAG_Serving", "How do we verify cache reuse via timings?"),
            ("U5_OneOff", "Give a final quick note."),
            ("P1_RAG_Flash", "Why measure cold reads separately from warm?"),
            ("P2_RAG_Attention", "When does restore beat recomputation?"),
        ]

        for mode in ("recompute", "ram_lru", "naive_ssd", "pgdsf_saria"):
            cleanup_prefix(f"live_{mode}_")
            slot_op("erase")
            pol = "pgdsf" if mode == "pgdsf_saria" else "lru"
            ram = TierCache(cap_bytes=2 if mode != "recompute" else 0, policy=pol)
            id_map, rev_map = {}, {}
            ram_files, ssd_files = {}, {}
            reuse_cnt, evict_cnt = {}, {}
            ghost: OrderedDict[str, int] = OrderedDict()
            active = None
            wr_total = rd_total = files_wr = ghost_rej = 0
            peak_rss = 0.0
            mode_rows = []

            for idx, (pkey, suf) in enumerate(schedule):
                if pkey not in id_map:
                    nid = len(id_map) + 1
                    id_map[pkey] = nid
                    rev_map[nid] = pkey
                kid = id_map[pkey]
                suf_txt = f"\nUser {idx + 1}: {suf}\nAnswer:"
                suf_tok = len(tokenize(suf_txt))
                ptok = tok_counts[pkey]
                full = docs[pkey] + suf_txt
                io_ms = wr_b = rd_b = 0
                tier = "miss"

                if mode == "recompute":
                    slot_op("erase")
                    active = None
                    sim_ms = hw.t_prefill(ptok + suf_tok, 0)
                    comp = complete(full, n_predict=1, cache_prompt=False)
                    tier = "recompute"
                else:
                    in_ram = kid in ram
                    if in_ram:
                        tier = "ram"
                        if active != pkey and pkey in ram_files:
                            _, io_ms = slot_op("restore", ram_files[pkey])
                            active = pkey
                        sim_ms = hw.t_prefill(suf_tok, ptok)
                        comp = complete(full, n_predict=1, cache_prompt=True)
                        ram.touch(kid, hw.t_prefill(ptok, 0))
                    elif pkey in ssd_files and mode in ("naive_ssd", "pgdsf_saria"):
                        tier = "ssd"
                        resp, io_ms = slot_op("restore", ssd_files[pkey])
                        rd_b = int(resp.get("n_read", os.path.getsize(os.path.join(slot_dir, ssd_files[pkey]))))
                        rd_total += rd_b
                        active = pkey
                        sim_ms = hw.t_restore(ptok) + hw.t_prefill(suf_tok, ptok)
                        comp = complete(full, n_predict=1, cache_prompt=True)
                    else:
                        slot_op("erase")
                        sim_ms = hw.t_prefill(ptok + suf_tok, 0)
                        cp = complete(docs[pkey], n_predict=0, cache_prompt=True)
                        rfn = f"live_{mode}_ram_{pkey}.bin"
                        slot_op("save", rfn)
                        ram_files[pkey] = rfn
                        cs = complete(full, n_predict=1, cache_prompt=True)
                        active = pkey
                        comp = {
                            "wall_ttft_ms": cp["wall_ttft_ms"] + cs["wall_ttft_ms"],
                            "cache_n": cs["cache_n"],
                            "prompt_n": cp["prompt_n"] + cs["prompt_n"],
                            "prompt_ms": cp["prompt_ms"] + cs["prompt_ms"],
                            "rss_gib": max(cp["rss_gib"], cs["rss_gib"]),
                        }

                    reuse_cnt[pkey] = reuse_cnt.get(pkey, 0) + 1
                    if not in_ram:
                        evicted = ram.insert(kid, 1, hw.t_prefill(ptok, 0), 0)
                        for vkid, _, vcost, _ in evicted:
                            vk = rev_map[vkid]
                            evict_cnt[vk] = evict_cnt.get(vk, 0) + 1
                            src = os.path.join(slot_dir, ram_files.get(vk, ""))
                            if mode == "ram_lru":
                                if os.path.exists(src):
                                    os.remove(src)
                            elif mode == "naive_ssd" and vk not in ssd_files and os.path.exists(src):
                                sfn = f"live_{mode}_ssd_{vk}.bin"
                                dst = os.path.join(slot_dir, sfn)
                                os.replace(src, dst)
                                wr_b = os.path.getsize(dst)
                                ssd_files[vk] = sfn
                                wr_total += wr_b
                                files_wr += 1
                            elif mode == "pgdsf_saria":
                                profitable = hw.t_restore(tok_counts[vk]) < vcost
                                seen = vk in ghost or evict_cnt[vk] >= 2 or reuse_cnt.get(vk, 0) >= 2
                                if profitable and seen and vk not in ssd_files and os.path.exists(src):
                                    sfn = f"live_{mode}_ssd_{vk}.bin"
                                    dst = os.path.join(slot_dir, sfn)
                                    os.replace(src, dst)
                                    wr_b = os.path.getsize(dst)
                                    ssd_files[vk] = sfn
                                    wr_total += wr_b
                                    files_wr += 1
                                else:
                                    ghost[vk] = evict_cnt[vk]
                                    ghost.move_to_end(vk)
                                    ghost_rej += 1
                                    if os.path.exists(src):
                                        os.remove(src)

                peak_rss = max(peak_rss, comp["rss_gib"])
                eff_ms = comp["prompt_ms"] + io_ms if tier == "ssd" else comp["prompt_ms"]
                ape = abs(sim_ms - eff_ms) / max(eff_ms, 1.0) * 100.0 if eff_ms > 0 else 0.0
                row = {
                    "mode": mode, "req_idx": idx, "prefix_key": pkey, "tier_hit": tier,
                    "effective_ttft_ms": round(eff_ms, 2), "sim_pred_ttft_ms": round(sim_ms, 2),
                    "abs_pct_err": round(ape, 2), "cache_n": comp["cache_n"], "prompt_n": comp["prompt_n"],
                    "rss_gib": round(comp["rss_gib"], 3), "ssd_written_bytes": wr_b, "ssd_read_bytes": rd_b,
                }
                mode_rows.append(row)
                all_rows.append(row)

            effs = [r["effective_ttft_ms"] for r in mode_rows]
            tot_c = sum(r["cache_n"] for r in mode_rows)
            tot_p = sum(r["prompt_n"] for r in mode_rows)
            wr_mib, rd_mib = wr_total / (1024 ** 2), rd_total / (1024 ** 2)
            summaries[mode] = {
                "mean_ttft_ms": round(float(np.mean(effs)), 2),
                "p50_ttft_ms": round(float(np.median(effs)), 2),
                "p95_ttft_ms": round(float(np.percentile(effs, 95)), 2),
                "mape_%": round(float(np.mean([r["abs_pct_err"] for r in mode_rows])), 2),
                "token_reuse_%": round(100.0 * tot_c / max(tot_c + tot_p, 1), 2),
                "peak_rss_gib": round(peak_rss, 3),
                "ssd_written_mib": round(wr_mib, 2),
                "ssd_read_mib": round(rd_mib, 2),
                "ssd_files_written": files_wr,
                "ghost_rejects": ghost_rej,
                "app_waf": round(wr_mib / rd_mib, 2) if rd_mib > 0 else 0.0,
            }
            print(f"  >> {mode:<12}: mean={summaries[mode]['mean_ttft_ms']:>7.1f}ms | wr={wr_mib:>6.1f}MiB | reuse={summaries[mode]['token_reuse_%']:>5.1f}% | mape={summaries[mode]['mape_%']:>5.1f}%", flush=True)
            cleanup_prefix(f"live_{mode}_")
    finally:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
        lf.close()

    if summaries.get("naive_ssd", {}).get("ssd_written_mib", 0) > 0:
        b2w = summaries["naive_ssd"]["ssd_written_mib"]
        summaries["pgdsf_saria"]["write_reduction_vs_b2_%"] = round(
            100.0 * (b2w - summaries["pgdsf_saria"]["ssd_written_mib"]) / b2w, 2
        )
    return {
        "n_gpu_layers": n_gpu_layers,
        "overall_mape_%": round(float(np.mean([r["abs_pct_err"] for r in all_rows])), 2),
        "slot_io_bench": iobench,
        "summaries": summaries,
        "requests": all_rows,
    }


def _style(ax: plt.Axes) -> None:
    ax.set_facecolor("#ffffff")
    ax.grid(True, color="#e2e8f0", linewidth=0.8, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#cbd5e1")
    ax.spines["bottom"].set_color("#cbd5e1")


def generate_plots_and_html(work_dir: str, profiles: dict[str, Any], sim: dict[str, Any], live: dict[str, Any] | None) -> str:
    print("\n=== [6/6] Generating Charts & Standalone HTML Report ===", flush=True)
    fig_dir = os.path.join(work_dir, "figures")
    res_dir = os.path.join(work_dir, "results")
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(res_dir, exist_ok=True)

    # 1. Calibration
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
    fit = profiles["gpu"]["fit"]
    cold = profiles["disk"]["cold_fit"]
    warm = profiles["disk"]["warm_fit"]
    b_tok = profiles["kv_bytes_per_token"]["q8_0"]
    xs = np.linspace(128, 4200, 200)
    ax1.scatter([p["n_prompt"] for p in profiles["gpu"]["points"]], [p["avg_ms"] for p in profiles["gpu"]["points"]], color="#0d9488", s=48, zorder=4, label=f"{profiles['system']['gpu_name']} (meas.)")
    ax1.plot(xs, fit["alpha0_ms"] + fit["alpha1_ms"] * xs + fit["alpha2_ms"] * xs**2, color="#0d9488", lw=2, label=f"Fit (R²={fit['r2']:.4f})")
    ax1.plot(xs, cold["beta0_ms"] + (b_tok * xs) / (cold["bw_mbs"] * 1e3), color="#e11d48", ls="--", lw=2, label=f"Cold Disk ({cold['bw_mbs']:.0f} MB/s)")
    ax1.set_title("Prefill vs. Cold Disk Restore (q8_0)", fontweight="bold")
    ax1.set_xlabel("Prompt Length (tokens)")
    ax1.set_ylabel("Latency (ms)")
    ax1.legend(fontsize=8)
    _style(ax1)

    ls_eval = np.array([256, 512, 1024, 2048, 4096, 8192])
    bws = [equivalent_compute_bw_mbs(b_tok, fit["alpha1_ms"], fit["alpha2_ms"], int(l)) for l in ls_eval]
    ax2.plot(ls_eval, bws, marker="o", color="#0d9488", lw=2.2, label="Equivalent Compute BW")
    ax2.axhline(cold["bw_mbs"], color="#e11d48", ls="--", lw=2, label=f"Cold Disk Read ({cold['bw_mbs']:.0f} MB/s)")
    ax2.axhline(warm["bw_mbs"], color="#7c3aed", ls=":", lw=1.8, label=f"Warm Page Cache ({warm['bw_mbs']:.0f} MB/s)")
    ax2.set_yscale("log")
    ax2.set_title("Equivalent Compute BW vs. Disk Bandwidth", fontweight="bold")
    ax2.set_xlabel("Context Length (tokens)")
    ax2.set_ylabel("Bandwidth (MB/s, log)")
    ax2.legend(fontsize=8)
    _style(ax2)
    fig.tight_layout()
    f1 = os.path.join(fig_dir, "01_hw_calibration.png")
    fig.savefig(f1, dpi=160)
    plt.close(fig)

    # 2. Baseline comparison (log)
    traces = ["mooncake_synthetic", "mooncake_conversation", "mooncake_toolagent", "qwen_traceA", "qwen_traceB", "qwen_single_user_top15"]
    nice = ["Mooncake\nSynth.", "Mooncake\nConv.", "Mooncake\nToolAgent", "Qwen\nTraceA", "Qwen\nTraceB", "Single-User\nTop-15"]
    modes = ["recompute", "ram_lru", "naive_ssd", "ca_ssd", "pgdsf_saria", "oracle"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.8), dpi=160)
    x, w = np.arange(len(traces)), 0.13
    for i, m in enumerate(modes):
        off = (i - 2.5) * w
        ax1.bar(x + off, [[r for r in sim["exp_a"] if r["trace"] == t and r["mode"] == m][0]["p50_ttft_ms"] / 1000.0 for t in traces], w, color=MODE_COLORS[m], label=MODE_LABELS[m], zorder=3)
        ax2.bar(x + off, [[r for r in sim["exp_a"] if r["trace"] == t and r["mode"] == m][0]["p95_ttft_ms"] / 1000.0 for t in traces], w, color=MODE_COLORS[m], label=MODE_LABELS[m], zorder=3)
    for ax, ttl in ((ax1, "P50 TTFT (log scale)"), (ax2, "P95 TTFT (log scale)")):
        ax.set_yscale("log")
        ax.set_xticks(x)
        ax.set_xticklabels(nice, fontsize=8.3)
        ax.set_ylabel("TTFT (seconds)")
        ax.set_title(ttl, fontweight="bold")
        _style(ax)
    h, l = ax1.get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=6, fontsize=8.2, bbox_to_anchor=(0.5, 1.01))
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    f2 = os.path.join(fig_dir, "02_baseline_ttft_comparison.png")
    fig.savefig(f2, dpi=160)
    plt.close(fig)

    # 3. SSD Write Volume
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=160)
    t5 = ["mooncake_synthetic", "mooncake_conversation", "mooncake_toolagent", "qwen_traceA", "qwen_traceB"]
    x, w = np.arange(len(t5)), 0.35
    b2v = [[r for r in sim["exp_a"] if r["trace"] == t and r["mode"] == "naive_ssd"][0]["ssd_written_GiB"] for t in t5]
    b4v = [[r for r in sim["exp_a"] if r["trace"] == t and r["mode"] == "pgdsf_saria"][0]["ssd_written_GiB"] for t in t5]
    ax.bar(x - w / 2, b2v, w, color="#e11d48", label="B2: Naive Always-Persist", zorder=3)
    ax.bar(x + w / 2, b4v, w, color="#0d9488", label="B4: PGDSF + SARIA-Ghost", zorder=3)
    for idx, (v2, v4) in enumerate(zip(b2v, b4v)):
        if v2 > 0:
            ax.text(x[idx] + w / 2, v4 + max(b2v) * 0.02, f"-{100*(v2-v4)/v2:.0f}%", ha="center", fontsize=8, fontweight="bold", color="#0f766e")
    ax.set_xticks(x)
    ax.set_xticklabels(["Mooncake\nSynth.", "Mooncake\nConv.", "Mooncake\nToolAgent", "Qwen\nTraceA", "Qwen\nTraceB"])
    ax.set_ylabel("Logical Disk Writes (GiB)")
    ax.set_title("SSD Write Volume: B2 vs. B4 (SARIA-Ghost)", fontweight="bold")
    ax.legend()
    _style(ax)
    fig.tight_layout()
    f3 = os.path.join(fig_dir, "03_ssd_writes.png")
    fig.savefig(f3, dpi=160)
    plt.close(fig)

    # 3b. RAM Budget Sweep (0.5 - 16.0 GiB, q8_0 vs f16 on qwen_traceA)
    budgets = sorted({r["ram_gib"] for r in sim["exp_b"]})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5), dpi=160)
    for dt, col, ls in (("q8_0", "#0d9488", "-"), ("f16", "#64748b", "--")):
        sub_b4 = [r for r in sim["exp_b"] if r["kv_dtype"] == dt and r["mode"] == "pgdsf_saria"]
        sub_b4.sort(key=lambda r: r["ram_gib"])
        ax1.plot([r["ram_gib"] for r in sub_b4], [r["ram_hit_%"] for r in sub_b4], marker="o", color=col, ls=ls, lw=2, label=f"B4 RAM Hit ({dt})")
        ax2.plot([r["ram_gib"] for r in sub_b4], [r["ssd_written_GiB"] for r in sub_b4], marker="s", color=col, ls=ls, lw=2, label=f"B4 Disk Writes ({dt})")
    ax1.set_title("RAM Hit % vs. Budget (0.5–16 GiB, TraceA)", fontweight="bold")
    ax1.set_xlabel("RAM KV Budget (GiB)")
    ax1.set_ylabel("RAM Hit Ratio (%)")
    ax1.set_xticks(budgets)
    ax1.legend(fontsize=8)
    _style(ax1)
    ax2.set_title("SSD Writes vs. RAM Budget (TraceA)", fontweight="bold")
    ax2.set_xlabel("RAM KV Budget (GiB)")
    ax2.set_ylabel("Logical Disk Writes (GiB)")
    ax2.set_xticks(budgets)
    ax2.legend(fontsize=8)
    _style(ax2)
    fig.tight_layout()
    f3b = os.path.join(fig_dir, "03b_ram_budget_sweep.png")
    fig.savefig(f3b, dpi=160)
    plt.close(fig)

    exp_b_rows = "".join(
        f"<tr{' class=\"hi\"' if (r['kv_dtype']=='q8_0' and r['mode']=='pgdsf_saria') else ''}>"
        f"<td class='num'>{r['ram_gib']:.1f} GiB</td><td>{r['kv_dtype']}</td><td>{MODE_LABELS[r['mode']]}</td>"
        f"<td class='num'>{r['p50_ttft_ms']:.1f} ms</td><td class='num'>{r['ram_hit_%']:.1f}%</td>"
        f"<td class='num'>{r['ssd_hit_%']:.1f}%</td><td class='num'>{r['ssd_written_GiB']:.2f} GiB</td></tr>"
        for r in sim["exp_b"] if r["mode"] in ("ram_lru", "pgdsf_saria")
    )

    def b64(path: str) -> str:
        return "data:image/png;base64," + base64.b64encode(open(path, "rb").read()).decode("ascii")

    f4_html = ""
    if live is not None:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=160)
        lms = ["recompute", "ram_lru", "naive_ssd", "pgdsf_saria"]
        means = [live["summaries"][m]["mean_ttft_ms"] / 1000.0 for m in lms]
        wrs = [live["summaries"][m]["ssd_written_mib"] for m in lms]
        xi = np.arange(len(lms))
        ax1.bar(xi, means, 0.55, color=[MODE_COLORS[m] for m in lms], zorder=3)
        ax1.set_xticks(xi)
        ax1.set_xticklabels([MODE_LABELS[m] for m in lms], fontsize=8.3)
        ax1.set_ylabel("Mean TTFT (s)")
        ax1.set_title("Live llama-server 20-Req Replay", fontweight="bold")
        _style(ax1)
        ax1b = ax1.twinx()
        ax1b.plot(xi, wrs, color="#e11d48", marker="D", lw=2, zorder=5)
        ax1b.set_ylabel("SSD Written (MiB)", color="#e11d48")
        for i_, wv in enumerate(wrs):
            ax1b.annotate(f"{wv:.0f} MiB", (i_, wv), xytext=(0, 9), textcoords="offset points", ha="center",
                          fontsize=7.5, color="#be123c", fontweight="bold",
                          bbox=dict(boxstyle="round,pad=0.2", facecolor="#fff", edgecolor="#fecdd3"))
        for m in lms:
            sub = [r for r in live["requests"] if r["mode"] == m]
            ax2.scatter([r["effective_ttft_ms"] / 1000.0 for r in sub], [r["sim_pred_ttft_ms"] / 1000.0 for r in sub],
                        color=MODE_COLORS[m], s=40, alpha=0.85, label=MODE_LABELS[m], zorder=4)
        mv = max(max(r["effective_ttft_ms"] for r in live["requests"]), max(r["sim_pred_ttft_ms"] for r in live["requests"])) / 1000.0 * 1.1
        ax2.plot([0, mv], [0, mv], color="#475569", ls="--", lw=1.3, label="Ideal y=x")
        ax2.set_xlabel("Measured TTFT (s)")
        ax2.set_ylabel("Predicted TTFT (s)")
        ax2.set_title(f"Simulator Fidelity (MAPE: {live['overall_mape_%']:.1f}%)", fontweight="bold")
        ax2.legend(fontsize=8)
        _style(ax2)
        fig.tight_layout()
        f4 = os.path.join(fig_dir, "04_live_validation.png")
        fig.savefig(f4, dpi=160)
        plt.close(fig)
        live_rows = "".join(
            f"<tr><td><strong>{MODE_LABELS[m]}</strong></td>"
            f"<td class='num'>{live['summaries'][m]['mean_ttft_ms']:.1f} ms</td>"
            f"<td class='num'>{live['summaries'][m]['token_reuse_%']:.1f}%</td>"
            f"<td class='num'>{live['summaries'][m]['ssd_written_mib']:.1f} MiB</td>"
            f"<td class='num'>{live['summaries'][m]['ghost_rejects']}</td>"
            f"<td class='num'>{live['summaries'][m]['peak_rss_gib']:.2f} GiB</td>"
            f"<td class='num'>{live['summaries'][m]['mape_%']:.1f}%</td></tr>"
            for m in lms
        )
        f4_html = f"""
        <section class='card'><h2>Live llama-server Validation</h2>
        <img src='{b64(f4)}' style='width:100%;border-radius:8px;'/>
        <table><thead><tr><th>Policy</th><th class='num'>Mean TTFT</th><th class='num'>Reuse</th>
        <th class='num'>Disk Written</th><th class='num'>Ghost Drops</th><th class='num'>Peak RSS</th><th class='num'>MAPE</th></tr></thead>
        <tbody>{live_rows}</tbody></table></section>"""

    exp_a_rows = "".join(
        f"<tr{' class=\"hi\"' if r['mode']=='pgdsf_saria' else ''}>"
        f"<td>{html.escape(TRACE_NAMES.get(r['trace'], r['trace']))}</td>"
        f"<td><strong>{MODE_LABELS[r['mode']]}</strong></td>"
        f"<td class='num'>{r['p50_ttft_ms']:.1f} ms</td>"
        f"<td class='num'>{r['p95_ttft_ms']:.1f} ms</td>"
        f"<td class='num'>{r['total_hit_%']:.1f}%</td>"
        f"<td class='num'>{r['ssd_written_GiB']:.2f} GiB</td>"
        f"<td class='num'>{'-'+str(r['write_reduction_vs_b2_%'])+'%' if r['mode']=='pgdsf_saria' else '—'}</td></tr>"
        for r in sim["exp_a"]
    )
    sys_i = profiles["system"]
    report = f"""<!DOCTYPE html><html lang='en'><head><meta charset='UTF-8'/>
<title>Kaggle KV-Cache Benchmark Report</title>
<style>
body{{font-family:-apple-system,Segoe UI,Inter,sans-serif;background:#f1f5f9;color:#0f172a;margin:0;padding:24px;}}
.wrap{{max-width:1120px;margin:0 auto;}}
.hero{{background:linear-gradient(135deg,#0f172a,#0f766e);color:#fff;padding:28px 32px;border-radius:14px;margin-bottom:20px;}}
.hero h1{{margin:0 0 8px;}} .hero p{{margin:0;color:#cbd5e1;}}
.card{{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:22px 24px;margin-bottom:18px;}}
table{{width:100%;border-collapse:collapse;font-size:13px;margin-top:14px;}}
th,td{{padding:8px 10px;border-bottom:1px solid #f1f5f9;text-align:left;}} th.num,td.num{{text-align:right;font-variant-numeric:tabular-nums;}}
th{{background:#f8fafc;}} tr.hi{{background:#f0fdfa;}}
</style></head><body><div class='wrap'>
<div class='hero'><h1>Kaggle KV-Cache Lifecycle Report</h1>
<p>GPU: <strong>{html.escape(sys_i['gpu_name'])}</strong> ({sys_i['gpu_mem_mib']} MiB) &middot;
RAM: {sys_i['ram_total_gb']} GB &middot; Model: {html.escape(profiles['model_meta']['name'])} &middot;
pp512: <strong>{profiles['gpu']['pp512_tok_s']:.1f} tok/s</strong> &middot;
Cold Disk Read: <strong>{cold['bw_mbs']:.0f} MB/s</strong></p></div>
<section class='card'><h2>Hardware Calibration</h2><img src='{b64(f1)}' style='width:100%;border-radius:8px;'/></section>
<section class='card'><h2>Baseline TTFT Comparison</h2><img src='{b64(f2)}' style='width:100%;border-radius:8px;'/>
<table><thead><tr><th>Trace</th><th>Policy</th><th class='num'>P50</th><th class='num'>P95</th><th class='num'>Total Hit</th><th class='num'>Disk Written</th><th class='num'>Write &Delta;</th></tr></thead>
<tbody>{exp_a_rows}</tbody></table></section>
<section class='card'><h2>SSD Write Reduction (B2 vs. B4)</h2><img src='{b64(f3)}' style='width:100%;border-radius:8px;'/></section>
<section class='card'><h2>RAM Budget Sweep (2.0 GiB Apples-to-Apples &rarr; 16.0 GiB Kaggle Scale)</h2>
<img src='{b64(f3b)}' style='width:100%;border-radius:8px;'/>
<table><thead><tr><th class='num'>RAM Budget</th><th>KV Dtype</th><th>Policy</th><th class='num'>P50</th><th class='num'>RAM Hit</th><th class='num'>SSD Hit</th><th class='num'>Disk Written</th></tr></thead>
<tbody>{exp_b_rows}</tbody></table></section>
{f4_html}
</div></body></html>"""
    out_html = os.path.join(res_dir, "report.html")
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"Report written: {out_html} ({os.path.getsize(out_html)/1024:.1f} KiB)", flush=True)
    return out_html


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-file Kaggle KV-cache benchmark runner")
    parser.add_argument("--model", required=True, help="Path to GGUF model file")
    parser.add_argument("--work-dir", default=os.path.join(REPO_ROOT, "output"), help="Directory for configs/results/figures/slot files")
    parser.add_argument("--llama-bin-dir", default=None, help="Directory containing llama-bench & llama-server")
    parser.add_argument("--max-reqs", type=int, default=5000)
    parser.add_argument("--ram-gib", type=float, default=2.0)
    parser.add_argument("--n-gpu-layers", type=int, default=-1, help="-1 auto-detects CUDA GPU (99) vs CPU (0)")
    parser.add_argument("--skip-live", action="store_true")
    args = parser.parse_args()

    work_dir = os.path.abspath(args.work_dir)
    for sub in ("configs", "results", "figures", "kv_ssd_store"):
        os.makedirs(os.path.join(work_dir, sub), exist_ok=True)

    sys_info = get_system_info()
    ngl = args.n_gpu_layers if args.n_gpu_layers >= 0 else (99 if sys_info["gpu_mem_mib"] > 0 else 0)
    print(f"System: {sys_info} | ngl={ngl}", flush=True)

    llama_bench = find_llama_bin("llama-bench", args.llama_bin_dir)
    llama_server = find_llama_bin("llama-server", args.llama_bin_dir)
    print(f"Binaries: bench={llama_bench} | server={llama_server}", flush=True)

    meta = read_gguf_kv_params(args.model)
    b_tok_f16 = kv_bytes_per_token(meta["n_layers"], meta["n_kv_heads"], meta["d_head"], "f16")
    b_tok_q8 = kv_bytes_per_token(meta["n_layers"], meta["n_kv_heads"], meta["d_head"], "q8_0")
    print(f"Model: {meta['name']} ({meta['architecture']}) | q8_0={b_tok_q8/1024:.2f} KiB/tok | f16={b_tok_f16/1024:.2f} KiB/tok", flush=True)

    disk_bench = bench_disk(os.path.join(work_dir, "kv_ssd_store"), b_tok_q8)
    gpu_cal = calibrate_gpu(llama_bench, args.model, n_gpu_layers=ngl)

    profiles = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "system": sys_info,
        "model_path": args.model,
        "model_meta": meta,
        "kv_bytes_per_token": {"f16": b_tok_f16, "q8_0": b_tok_q8},
        "disk": disk_bench,
        "gpu": gpu_cal,
    }
    with open(os.path.join(work_dir, "configs", "hw_profiles.json"), "w", encoding="utf-8") as f:
        json.dump(profiles, f, indent=2)

    print("\n=== [3/6] Downloading Public Traces ===", flush=True)
    manifest = _download_traces_base(force=False)

    sim = run_simulations(profiles, manifest, max_reqs=args.max_reqs, ram_gib=args.ram_gib)
    with open(os.path.join(work_dir, "results", "sim_sweep.json"), "w", encoding="utf-8") as f:
        json.dump(sim, f, indent=2)
    csv_rows = sim["exp_a"] + sim["exp_b"] + sim["exp_c"]
    keys = sorted({k for r in csv_rows for k in r.keys()})
    with open(os.path.join(work_dir, "results", "sim_sweep.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(csv_rows)

    live = None
    if not args.skip_live:
        live = run_live_validation(
            llama_server=llama_server,
            model_path=args.model,
            slot_dir=os.path.join(work_dir, "kv_ssd_store"),
            profiles=profiles,
            n_gpu_layers=ngl,
        )
        with open(os.path.join(work_dir, "results", "live_validation_summary.json"), "w", encoding="utf-8") as f:
            json.dump(live, f, indent=2)
        with open(os.path.join(work_dir, "results", "live_validation.csv"), "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(live["requests"][0].keys()))
            w.writeheader()
            w.writerows(live["requests"])

    out_html = generate_plots_and_html(work_dir, profiles, sim, live)
    print(f"\nALL DONE! Open {out_html}", flush=True)


if __name__ == "__main__":
    main()
