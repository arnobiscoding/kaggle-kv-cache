"""Analytical KV-cache sizing, compute-vs-I/O cost models, and SSD endurance math."""

from __future__ import annotations

import math
import struct
from typing import Any

# Effective bytes per stored KV element in llama.cpp (includes FP16 scale per 32-elem block).
KV_BYTES_PER_ELEM: dict[str, float] = {
    "f16": 2.0,
    "f8_e4m3": 1.0,
    "q8_0": 34.0 / 32.0,
    "q4_0": 18.0 / 32.0,
}

_GGUF_SCALAR_FMTS: dict[int, str] = {
    0: "<B",  # UINT8
    1: "<b",  # INT8
    2: "<H",  # UINT16
    3: "<h",  # INT16
    4: "<I",  # UINT32
    5: "<i",  # INT32
    6: "<f",  # FLOAT32
    7: "<?",  # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def read_gguf_kv_params(gguf_path: str) -> dict[str, Any]:
    """Read KV-cache architecture parameters directly from a GGUF v2/v3 file header."""
    with open(gguf_path, "rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a GGUF file: {gguf_path} (magic={magic!r})")
        version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

        def read_str() -> str:
            length = struct.unpack("<Q", f.read(8))[0]
            return f.read(length).decode("utf-8", errors="replace")

        def read_val(vtype: int) -> Any:
            if vtype in _GGUF_SCALAR_FMTS:
                fmt = _GGUF_SCALAR_FMTS[vtype]
                return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
            if vtype == 8:  # STRING
                return read_str()
            if vtype == 9:  # ARRAY
                elem_type, count = struct.unpack("<IQ", f.read(12))
                if elem_type in _GGUF_SCALAR_FMTS:
                    f.seek(count * struct.calcsize(_GGUF_SCALAR_FMTS[elem_type]), 1)
                else:
                    for _ in range(count):
                        read_val(elem_type)
                return f"<array len={count}>"
            raise ValueError(f"Unsupported GGUF metadata value type: {vtype}")

        meta: dict[str, Any] = {}
        for _ in range(n_kv):
            key = read_str()
            vtype = struct.unpack("<I", f.read(4))[0]
            val = read_val(vtype)
            meta[key] = val

    arch = str(meta.get("general.architecture", ""))
    if not arch:
        raise ValueError(f"Missing general.architecture in {gguf_path}")

    n_layers = int(meta[f"{arch}.block_count"])
    n_heads = int(meta[f"{arch}.attention.head_count"])
    n_kv_heads = int(meta.get(f"{arch}.attention.head_count_kv", n_heads))
    emb_len = int(meta[f"{arch}.embedding_length"])
    d_head = int(meta.get(f"{arch}.attention.key_length", emb_len // n_heads))
    ctx_len = int(meta.get(f"{arch}.context_length", 0))

    return {
        "gguf_version": version,
        "n_tensors": n_tensors,
        "architecture": arch,
        "name": str(meta.get("general.name", arch)),
        "n_layers": n_layers,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "d_head": d_head,
        "embedding_length": emb_len,
        "context_length": ctx_len,
    }


def kv_bytes_per_token(
    n_layers: int,
    n_kv_heads: int,
    d_head: int,
    kv_dtype: str = "q8_0",
) -> int:
    """Exact per-token KV storage footprint in bytes (K + V)."""
    if kv_dtype not in KV_BYTES_PER_ELEM:
        raise ValueError(f"Unknown kv_dtype={kv_dtype!r}; expected one of {list(KV_BYTES_PER_ELEM)}")
    w_kv = KV_BYTES_PER_ELEM[kv_dtype]
    return int(round(2 * n_layers * n_kv_heads * d_head * w_kv))


def equivalent_compute_bw_mbs(
    b_tok: int,
    alpha1_ms: float,
    alpha2_ms: float,
    length_tokens: int,
) -> float:
    """Cake's Equivalent Compute Bandwidth (decimal MB/s = 1e6 B/s)."""
    denom_ms = alpha1_ms + alpha2_ms * max(0, length_tokens)
    if denom_ms <= 0:
        return float("inf")
    return (b_tok / denom_ms) / 1000.0


def breakeven_length(
    b_tok: int,
    alpha0_ms: float,
    alpha1_ms: float,
    alpha2_ms: float,
    beta0_ms: float,
    bw_ssd_mbs: float,
) -> float | None:
    """Return smallest prefix length L >= 0 where T_restore(L) < T_recompute(L).

    Solves: alpha2 * L^2 + (alpha1 - b_tok / bw_B_per_ms) * L + (alpha0 - beta0) > 0
    Returns None if restore never beats recompute for finite L >= 0.
    """
    if bw_ssd_mbs <= 0:
        return None
    bw_b_per_ms = bw_ssd_mbs * 1e3
    b = alpha1_ms - (b_tok / bw_b_per_ms)
    c = alpha0_ms - beta0_ms

    # Already faster at L = 0
    if c > 0 and b >= 0 and alpha2_ms >= 0:
        return 0.0

    # Purely linear case
    if alpha2_ms <= 1e-18:
        if b > 0:
            return max(0.0, -c / b)
        return None

    disc = b * b - 4.0 * alpha2_ms * c
    if disc < 0:
        # Since alpha2 > 0, parabola is always positive -> restore always wins
        return 0.0
    sqrt_d = math.sqrt(disc)
    r1 = (-b - sqrt_d) / (2.0 * alpha2_ms)
    r2 = (-b + sqrt_d) / (2.0 * alpha2_ms)
    # For alpha2 > 0, quadratic is > 0 outside [r1, r2].
    if r1 > 0:
        return 0.0
    return max(0.0, r2)


def project_ssd_lifetime_years(
    written_gib_per_day: float,
    capacity_tb: float = 0.512,
    dwpd: float = 0.3,
    warranty_years: int = 5,
    waf_dev: float = 1.5,
) -> dict[str, float]:
    """Project consumer NVMe SSD endurance lifetime using PDF p. 27 formulas."""
    e_tbw = capacity_tb * dwpd * 365.0 * warranty_years
    annual_tb_host = (written_gib_per_day * 365.0) * (1024.0 ** 3) / (1e12)
    annual_tb_nand = waf_dev * annual_tb_host
    if annual_tb_nand <= 0:
        lifetime_years = float("inf")
    else:
        lifetime_years = e_tbw / annual_tb_nand
    return {
        "rated_tbw": round(e_tbw, 1),
        "capacity_tb": capacity_tb,
        "dwpd": dwpd,
        "waf_dev": waf_dev,
        "written_gib_per_day": round(written_gib_per_day, 3),
        "annual_tb_host": round(annual_tb_host, 3),
        "annual_tb_nand": round(annual_tb_nand, 3),
        "lifetime_years": round(lifetime_years, 2) if math.isfinite(lifetime_years) else -1.0,
    }
