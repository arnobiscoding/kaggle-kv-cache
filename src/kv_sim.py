"""Hardware-calibrated two-tier (RAM + SSD) KV-cache lifecycle simulator.

Implements the exact baseline matrix from Local LLM KV-Cache Management.pdf:
  - recompute    (B0): no caching, full prefill every request
  - ram_lru      (B1): bounded RAM tier with LRU, no SSD
  - naive_ssd    (B2): bounded RAM + SSD with LRU; spill all evictions; always restore
  - ca_ssd       (B3): bounded RAM + SSD with LRU; spill all evictions; restore iff faster
  - pgdsf_saria  (B4): PGDSF eviction + SARIA-Ghost admission + restore-vs-recompute gate
  - oracle             : infinite RAM tier (theoretical hit-rate & TTFT ceiling)
"""

from __future__ import annotations

import heapq
import json
from collections import OrderedDict, defaultdict
from dataclasses import asdict, dataclass
from typing import Any, Iterable


VALID_MODES = ("recompute", "ram_lru", "naive_ssd", "ca_ssd", "pgdsf_saria", "oracle")


@dataclass
class HWProfile:
    name: str
    b_tok: int              # KV bytes/token
    alpha0_ms: float        # Fixed prefill dispatch overhead (ms)
    alpha1_ms: float        # Linear prefill ms/token
    alpha2_ms: float        # Quadratic attention ms/token^2
    beta0_ms: float         # Fixed SSD restore open/deserialize overhead (ms)
    bw_ssd_mbs: float       # Effective cold SSD read bandwidth (decimal MB/s)
    ram_bytes: int          # RAM KV-cache budget (bytes)
    ssd_bytes: int          # Local SSD KV-cache budget (bytes)
    gamma_meta_bytes: int = 0  # Optional fixed metadata overhead per restore

    def t_prefill(self, n_new: int, prefix_len: int = 0) -> float:
        if n_new <= 0:
            return 0.0
        return (
            self.alpha0_ms
            + self.alpha1_ms * n_new
            + self.alpha2_ms * (2.0 * n_new * prefix_len + n_new * n_new)
        )

    def t_restore(self, n_tokens: int) -> float:
        if n_tokens <= 0:
            return 0.0
        payload_bytes = self.b_tok * n_tokens + 4 * n_tokens + self.gamma_meta_bytes
        return self.beta0_ms + payload_bytes / (self.bw_ssd_mbs * 1e3)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HWProfile":
        return cls(**data)


class TierCache:
    """Block-level KV cache supporting LRU or prefix-preserving PGDSF eviction."""

    def __init__(self, cap_bytes: int, policy: str = "lru", f_max: int = 16, epsilon: float = 0.01):
        if policy not in ("lru", "pgdsf"):
            raise ValueError(f"Unsupported policy: {policy!r}")
        self.cap = cap_bytes
        self.policy = policy
        self.f_max = f_max
        self.epsilon = epsilon
        self.used = 0
        self.clock = 0.0
        self.seq = 0
        # key -> [size, freq, cost, depth, prio, ver]
        self.entries: OrderedDict[int, list[Any]] = OrderedDict()
        # min-heap of (prio, seq, key, ver) for PGDSF
        self.heap: list[tuple[float, int, int, int]] = []

    def __contains__(self, key: int) -> bool:
        return key in self.entries

    def __len__(self) -> int:
        return len(self.entries)

    def _prio(self, size: int, freq: int, cost: float, depth: int) -> float:
        return self.clock + (freq * cost) / (max(size, 1) * (1.0 + self.epsilon * depth))

    def touch(self, key: int, cost: float) -> None:
        if self.policy == "lru":
            self.entries.move_to_end(key)
            return
        sz, freq, _, depth, _, ver = self.entries[key]
        freq = min(freq + 1, self.f_max)
        prio = self._prio(sz, freq, cost, depth)
        self.seq += 1
        new_ver = ver + 1
        self.entries[key] = [sz, freq, cost, depth, prio, new_ver]
        heapq.heappush(self.heap, (prio, self.seq, key, new_ver))

    def insert(self, key: int, size: int, cost: float, depth: int) -> list[tuple[int, int, float, int]]:
        evicted: list[tuple[int, int, float, int]] = []
        if self.cap <= 0 or size > self.cap:
            return evicted
        if key in self.entries:
            self.touch(key, cost)
            return evicted

        while self.used + size > self.cap and self.entries:
            if self.policy == "lru":
                vk, val = self.entries.popitem(last=False)
                self.used -= val[0]
                evicted.append((vk, val[0], val[2], val[3]))
            else:
                while self.heap:
                    prio, _, vk, ver = heapq.heappop(self.heap)
                    cur = self.entries.get(vk)
                    if cur is not None and cur[5] == ver:
                        self.clock = max(self.clock, prio)
                        del self.entries[vk]
                        self.used -= cur[0]
                        evicted.append((vk, cur[0], cur[2], cur[3]))
                        break

        self.seq += 1
        prio = self._prio(size, 1, cost, depth)
        self.entries[key] = [size, 1, cost, depth, prio, 0]
        self.used += size
        if self.policy == "pgdsf":
            heapq.heappush(self.heap, (prio, self.seq, key, 0))
        return evicted


def load_trace(trace_path: str, max_reqs: int | None = 5000) -> list[dict[str, Any]]:
    """Load JSONL trace requests into memory."""
    reqs: list[dict[str, Any]] = []
    with open(trace_path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if max_reqs is not None and idx >= max_reqs:
                break
            line = line.strip()
            if not line:
                continue
            reqs.append(json.loads(line))
    return reqs


def filter_top_sessions(
    trace_path: str,
    top_k: int = 15,
    max_scan_lines: int = 10000,
) -> list[dict[str, Any]]:
    """Build a single-user local workload from the top-K longest multi-turn sessions.

    Handles Qwen-Bailian schema (chat_id, parent_chat_id, timestamp).
    """
    reqs = load_trace(trace_path, max_reqs=max_scan_lines)
    if not reqs:
        return []

    by_id: dict[Any, dict[str, Any]] = {}
    children: dict[Any, list[Any]] = defaultdict(list)
    roots: list[Any] = []
    for req in reqs:
        cid = req.get("chat_id")
        pid = req.get("parent_chat_id", -1)
        if cid is None:
            continue
        by_id[cid] = req
        if pid == -1 or pid is None:
            roots.append(cid)
        else:
            children[pid].append(cid)

    # Walk each root to its connected session tree
    def collect_session(root_id: Any) -> list[dict[str, Any]]:
        session: list[dict[str, Any]] = []
        stack = [root_id]
        visited: set[Any] = set()
        while stack:
            node = stack.pop()
            if node in visited or node not in by_id:
                continue
            visited.add(node)
            session.append(by_id[node])
            stack.extend(children.get(node, []))
        return session

    sessions = [collect_session(r) for r in roots]
    sessions.sort(key=lambda s: (len(s), sum(int(r.get("input_length", 0)) for r in s)), reverse=True)
    selected = sessions[:top_k]
    merged: list[dict[str, Any]] = []
    for s in selected:
        merged.extend(s)
    merged.sort(key=lambda r: float(r.get("timestamp", 0.0)))
    return merged


def _percentile(sorted_vals: list[float], pct: float) -> float:
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = min(len(sorted_vals) - 1, max(0, int(pct * (len(sorted_vals) - 1))))
    return sorted_vals[idx]


def simulate(
    hw: HWProfile,
    mode: str,
    trace_path: str | None = None,
    requests_iter: Iterable[dict[str, Any]] | None = None,
    blk_toks: int = 512,
    max_reqs: int = 5000,
    theta_e: int = 2,
    theta_r: int = 2,
    f_max: int = 16,
    epsilon: float = 0.01,
) -> dict[str, Any]:
    """Run two-tier KV lifecycle simulation and return summary metrics."""
    if mode not in VALID_MODES:
        raise ValueError(f"Unknown mode={mode!r}; expected one of {VALID_MODES}")
    if (trace_path is None) == (requests_iter is None):
        raise ValueError("Specify exactly one of trace_path or requests_iter")

    pol = "pgdsf" if mode == "pgdsf_saria" else "lru"
    ram_cap = 0 if mode == "recompute" else (10**18 if mode == "oracle" else hw.ram_bytes)
    ssd_cap = hw.ssd_bytes if mode in ("naive_ssd", "ca_ssd", "pgdsf_saria") else 0

    ram = TierCache(ram_cap, policy=pol, f_max=f_max, epsilon=epsilon)
    ssd = TierCache(ssd_cap, policy=pol, f_max=f_max, epsilon=epsilon)

    ghost: OrderedDict[int, int] = OrderedDict()
    reuse_cnt: dict[int, int] = {}
    evict_cnt: dict[int, int] = {}
    chain_intern: dict[tuple[int, int], int] = {}
    next_chain_id = 1

    blk_bytes = hw.b_tok * blk_toks
    ghost_cap = max(1000, (hw.ram_bytes // max(1, blk_bytes)) * 2)

    ttfts: list[float] = []
    tot_in = 0
    hit_ram_t = 0
    hit_ssd_t = 0
    ssd_wr_b = 0
    ssd_rd_b = 0
    ssd_admits = 0
    ssd_rejects_ghost = 0
    ssd_rejects_cost = 0
    n_reqs = 0

    if requests_iter is not None:
        source: Iterable[dict[str, Any]] = requests_iter
    else:
        assert trace_path is not None
        source = load_trace(trace_path, max_reqs=max_reqs)

    for idx, req in enumerate(source):
        if idx >= max_reqs:
            break
        n_reqs += 1
        in_len = int(req["input_length"])
        hids = req.get("hash_ids", [])
        tot_in += in_len

        # Deterministic, collision-free chained prefix block IDs.
        keys: list[tuple[int, int]] = []
        parent = 0
        for pos_i, h in enumerate(hids):
            pair = (parent, int(h))
            ck = chain_intern.get(pair)
            if ck is None:
                ck = next_chain_id
                next_chain_id += 1
                chain_intern[pair] = ck
            keys.append((ck, pos_i))
            parent = ck

        # 1. Longest contiguous prefix across RAM -> SSD (no causal gaps).
        ram_pfx = 0
        ssd_blks = 0
        ram_after_ssd = 0
        in_ssd = False
        for ck, _ in keys:
            if ck in ram and not in_ssd:
                ram_pfx += 1
            elif ck in ssd:
                in_ssd = True
                ssd_blks += 1
            elif ck in ram and in_ssd:
                ram_after_ssd += 1
            else:
                break

        n_ram_pfx = min(in_len, ram_pfx * blk_toks)
        n_ssd_cand = min(in_len - n_ram_pfx, ssd_blks * blk_toks)
        n_tail_ram = min(in_len - n_ram_pfx - n_ssd_cand, ram_after_ssd * blk_toks)
        n_seg_cand = n_ssd_cand + n_tail_ram

        # 2. Restore-vs-Recompute latency gate for SSD-dependent segment.
        use_ssd = False
        if n_ssd_cand > 0:
            t_res = hw.t_restore(n_ssd_cand)
            t_rec = hw.t_prefill(n_seg_cand, prefix_len=n_ram_pfx)
            if mode == "naive_ssd" or t_res < t_rec:
                use_ssd = True

        n_reused_ram = n_ram_pfx + (n_tail_ram if use_ssd else 0)
        n_ssd = n_ssd_cand if use_ssd else 0
        n_miss = max(0, in_len - n_reused_ram - n_ssd)

        ttft = (hw.t_restore(n_ssd) if use_ssd else 0.0) + hw.t_prefill(
            n_miss, prefix_len=n_reused_ram + n_ssd
        )
        ttfts.append(ttft)
        hit_ram_t += n_reused_ram
        hit_ssd_t += n_ssd
        ssd_rd_b += n_ssd * hw.b_tok

        # 3. Reverse-order insertion so tails evict before shared roots.
        if mode != "recompute":
            for ck, pos_i in reversed(keys):
                reuse_cnt[ck] = reuse_cnt.get(ck, 0) + 1
                cost = hw.t_prefill(blk_toks, prefix_len=pos_i * blk_toks)
                if ck in ram:
                    ram.touch(ck, cost)
                else:
                    if ck in ssd:
                        ssd.touch(ck, cost)
                    for vk, vsz, vcost, vdep in ram.insert(ck, blk_bytes, cost, pos_i):
                        if ssd.cap == 0 or vk in ssd:
                            continue
                        evict_cnt[vk] = evict_cnt.get(vk, 0) + 1
                        admit = True
                        if mode == "pgdsf_saria":
                            profitable = hw.t_restore(blk_toks) < vcost
                            seen = (
                                vk in ghost
                                or evict_cnt[vk] >= theta_e
                                or reuse_cnt.get(vk, 0) >= theta_r
                            )
                            if not profitable:
                                admit = False
                                ssd_rejects_cost += 1
                            elif not seen:
                                admit = False
                                ssd_rejects_ghost += 1
                        if admit:
                            ssd.insert(vk, vsz, vcost, vdep)
                            ssd_wr_b += vsz
                            ssd_admits += 1
                        else:
                            ghost[vk] = evict_cnt[vk]
                            ghost.move_to_end(vk)
                            if len(ghost) > ghost_cap:
                                ghost.popitem(last=False)

    ttfts.sort()
    denom_in = max(tot_in, 1)
    return {
        "mode": mode,
        "n_reqs": n_reqs,
        "total_input_tokens": tot_in,
        "mean_ttft_ms": round(sum(ttfts) / max(len(ttfts), 1), 2),
        "p50_ttft_ms": round(_percentile(ttfts, 0.50), 2),
        "p95_ttft_ms": round(_percentile(ttfts, 0.95), 2),
        "p99_ttft_ms": round(_percentile(ttfts, 0.99), 2),
        "ram_hit_%": round(100.0 * hit_ram_t / denom_in, 2),
        "ssd_hit_%": round(100.0 * hit_ssd_t / denom_in, 2),
        "total_hit_%": round(100.0 * (hit_ram_t + hit_ssd_t) / denom_in, 2),
        "ssd_written_GiB": round(ssd_wr_b / (1024.0**3), 4),
        "ssd_read_GiB": round(ssd_rd_b / (1024.0**3), 4),
        "app_waf": round(ssd_wr_b / ssd_rd_b, 2) if ssd_rd_b > 0 else (0.0 if ssd_wr_b == 0 else float("inf")),
        "ssd_admits": ssd_admits,
        "ssd_rejects_ghost": ssd_rejects_ghost,
        "ssd_rejects_cost": ssd_rejects_cost,
    }
