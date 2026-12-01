"""Teacher–student recall@K evaluation for SoftVQ / PQ codebooks.

Protocol (v2, default):
  - Collect tokens per partition (global pool or level bands).
  - Optional cap: max_ref (default 16384) + max_query (default 4096).
  - Random shuffle with fixed seed(s), strict disjoint ref/query split.
  - L2-normalize rows; cosine similarity via dot product.
  - Teacher: unquantized (z_proj); Student: quantized (z_q).
"""
from __future__ import annotations

import math
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

DEFAULT_RECALL_K_LIST: tuple[int, ...] = (1, 10, 50)
DEFAULT_RECALL_SEEDS: tuple[int, ...] = (20260508,)
DEFAULT_MAX_REF: int = 16384
DEFAULT_MAX_QUERY: int = 4096
DEFAULT_REF_RATIO: float = 0.8


def parse_recall_seeds(raw: str | int | Sequence[int] | None) -> list[int]:
    if raw is None:
        return list(DEFAULT_RECALL_SEEDS)
    if isinstance(raw, (list, tuple)):
        return [int(x) for x in raw]
    s = str(raw).strip()
    if not s:
        return list(DEFAULT_RECALL_SEEDS)
    return [int(x.strip()) for x in s.replace(" ", ",").split(",") if x.strip()]


def l2_normalize_rows(x: torch.Tensor) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + 1e-12)


def recall_at_k_pair(
    Q_teacher: torch.Tensor,
    R_teacher: torch.Tensor,
    Q_student: torch.Tensor,
    R_student: torch.Tensor,
    k_list: Sequence[int],
) -> dict[str, float]:
    """Teacher/student symmetric recall@K (mean over queries)."""
    if Q_teacher.shape[0] == 0 or R_teacher.shape[0] == 0:
        return {f"recall@{k}": float("nan") for k in k_list}
    sim_t = Q_teacher @ R_teacher.t()
    sim_s = Q_student @ R_student.t()
    k_max = min(int(max(k_list)), int(R_teacher.shape[0]))
    _, top_t = sim_t.topk(k_max, dim=1)
    _, top_s = sim_s.topk(k_max, dim=1)
    out: dict[str, float] = {}
    for k in k_list:
        kk = min(int(k), k_max)
        t_k = top_t[:, :kk]
        s_k = top_s[:, :kk]
        inter = torch.zeros(t_k.shape[0], dtype=torch.float64)
        for i in range(t_k.shape[0]):
            inter[i] = float(len(set(t_k[i].tolist()) & set(s_k[i].tolist())) / kk)
        out[f"recall@{k}"] = float(inter.mean().item())
    return out


def split_ref_query_indices(
    n: int,
    rng: np.random.Generator,
    *,
    max_ref: int,
    max_query: int,
    ref_ratio: float = DEFAULT_REF_RATIO,
) -> tuple[np.ndarray, np.ndarray]:
    """Random disjoint ref/query index split with optional caps."""
    if n <= 0:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)

    perm = rng.permutation(n)
    if max_ref > 0 and max_query > 0 and n > max_ref + max_query:
        perm = perm[: max_ref + max_query]

    n_avail = int(perm.shape[0])
    n_ref = int(round(float(ref_ratio) * n_avail))
    if max_ref > 0:
        n_ref = min(n_ref, int(max_ref))
    n_ref = max(1, min(n_ref, n_avail - 1)) if n_avail > 1 else n_avail

    n_qry = n_avail - n_ref
    if max_query > 0:
        n_qry = min(n_qry, int(max_query))
    if max_ref > 0 and max_ref >= 4:
        n_qry = min(n_qry, int(max_ref) // 4)
    n_qry = max(0, min(n_qry, n_avail - n_ref))

    ref_idx = perm[:n_ref]
    qry_idx = perm[n_ref : n_ref + n_qry]
    return ref_idx, qry_idx


def _recall_one_split(
    unq: torch.Tensor,
    q: torch.Tensor,
    ref_idx: np.ndarray,
    qry_idx: np.ndarray,
    k_list: Sequence[int],
) -> dict[str, float]:
    if ref_idx.size == 0 or qry_idx.size == 0:
        return {f"recall@{k}": float("nan") for k in k_list}
    R_unq = l2_normalize_rows(unq[ref_idx].to(dtype=torch.float32))
    Q_unq = l2_normalize_rows(unq[qry_idx].to(dtype=torch.float32))
    R_q = l2_normalize_rows(q[ref_idx].to(dtype=torch.float32))
    Q_q = l2_normalize_rows(q[qry_idx].to(dtype=torch.float32))
    return recall_at_k_pair(Q_unq, R_unq, Q_q, R_q, k_list)


def _aggregate_partition_recalls(
    per_seed_rows: Sequence[dict],
    k_list: Sequence[int],
    n_tokens: int,
) -> dict:
    k_list = [int(k) for k in k_list]
    recall_mean = {f"recall@{k}": float("nan") for k in k_list}
    recall_std = {f"recall@{k}": float("nan") for k in k_list}
    for k in k_list:
        key = f"recall@{k}"
        vals = [float(s[key]) for s in per_seed_rows if not math.isnan(float(s[key]))]
        if vals:
            recall_mean[key] = float(np.mean(vals))
            recall_std[key] = float(np.std(vals)) if len(vals) > 1 else 0.0
    ref_pool = int(round(np.mean([int(s["ref_pool"]) for s in per_seed_rows]))) if per_seed_rows else 0
    qry_pool = int(round(np.mean([int(s["qry_pool"]) for s in per_seed_rows]))) if per_seed_rows else 0
    return {
        "recall": recall_mean,
        "recall_std": recall_std,
        "ref_pool": ref_pool,
        "qry_pool": qry_pool,
        "n_tokens": int(n_tokens),
        "per_seed": list(per_seed_rows),
    }


def evaluate_recall_from_pools(
    unq: torch.Tensor,
    q: torch.Tensor,
    *,
    seeds: Sequence[int],
    max_ref: int = DEFAULT_MAX_REF,
    max_query: int = DEFAULT_MAX_QUERY,
    ref_ratio: float = DEFAULT_REF_RATIO,
    k_list: Sequence[int] = DEFAULT_RECALL_K_LIST,
) -> dict:
    """Run recall protocol on aligned (N, D) teacher/student pools."""
    k_list = [int(k) for k in k_list]
    if unq.ndim != 2 or q.ndim != 2 or unq.shape != q.shape:
        raise ValueError(f"unq/q must be same-shape 2D; got {unq.shape} vs {q.shape}")

    n = int(unq.shape[0])
    if n == 0:
        nan = {f"recall@{k}": float("nan") for k in k_list}
        return {
            "recall": nan,
            "recall_std": {f"recall@{k}": float("nan") for k in k_list},
            "ref_pool": 0,
            "qry_pool": 0,
            "n_tokens": 0,
            "per_seed": [],
        }

    per_seed: list[dict] = []
    for seed in seeds:
        rng = np.random.default_rng(int(seed))
        ref_idx, qry_idx = split_ref_query_indices(
            n, rng, max_ref=int(max_ref), max_query=int(max_query), ref_ratio=float(ref_ratio)
        )
        rec = _recall_one_split(unq, q, ref_idx, qry_idx, k_list)
        per_seed.append(
            {
                **rec,
                "ref_pool": int(ref_idx.size),
                "qry_pool": int(qry_idx.size),
                "seed": int(seed),
            }
        )
    return _aggregate_partition_recalls(per_seed, k_list, n)


def evaluate_partitions_recall_protocol(
    pools: Sequence[tuple[torch.Tensor, torch.Tensor]],
    *,
    seeds: Sequence[int],
    max_ref: int = DEFAULT_MAX_REF,
    max_query: int = DEFAULT_MAX_QUERY,
    ref_ratio: float = DEFAULT_REF_RATIO,
    k_list: Sequence[int] = DEFAULT_RECALL_K_LIST,
) -> tuple[list[dict], dict[str, float], dict[str, float], dict[str, float], dict[str, float]]:
    """Evaluate multiple partitions; return per-partition + global micro/macro stats."""
    k_list = [int(k) for k in k_list]
    seeds = [int(s) for s in seeds]
    n_parts = len(pools)
    per_seed_part_rows: list[list[dict]] = []

    for seed in seeds:
        rng_seed = np.random.default_rng(seed)
        rows: list[dict] = []
        for unq, q in pools:
            n = int(unq.shape[0]) if unq.ndim == 2 else 0
            if n == 0 or unq.shape != q.shape:
                rec = {f"recall@{k}": float("nan") for k in k_list}
                rows.append({"recall": rec, "ref_pool": 0, "qry_pool": 0, "n_tokens": n})
                continue
            ref_idx, qry_idx = split_ref_query_indices(
                n, rng_seed, max_ref=int(max_ref), max_query=int(max_query), ref_ratio=float(ref_ratio)
            )
            rec = _recall_one_split(unq, q, ref_idx, qry_idx, k_list)
            rows.append(
                {
                    "recall": rec,
                    "ref_pool": int(ref_idx.size),
                    "qry_pool": int(qry_idx.size),
                    "n_tokens": n,
                }
            )
        per_seed_part_rows.append(rows)

    partition_results: list[dict] = []
    for pi in range(n_parts):
        seed_rows = []
        for seed_idx, seed in enumerate(seeds):
            row = per_seed_part_rows[seed_idx][pi]
            seed_rows.append(
                {
                    **row["recall"],
                    "ref_pool": row["ref_pool"],
                    "qry_pool": row["qry_pool"],
                    "seed": seed,
                }
            )
        n_tokens = int(pools[pi][0].shape[0]) if pools[pi][0].ndim == 2 else 0
        partition_results.append(_aggregate_partition_recalls(seed_rows, k_list, n_tokens))

    global_micro_vals: list[dict[str, float]] = []
    global_macro_vals: list[dict[str, float]] = []
    for seed_idx in range(len(seeds)):
        seed_parts = [
            {
                "recall": per_seed_part_rows[seed_idx][pi]["recall"],
                "ref_pool": per_seed_part_rows[seed_idx][pi]["ref_pool"],
                "qry_pool": per_seed_part_rows[seed_idx][pi]["qry_pool"],
            }
            for pi in range(n_parts)
        ]
        global_micro_vals.append(compute_global_recall_micro(seed_parts, k_list))
        global_macro_vals.append(compute_global_recall_macro(seed_parts, k_list))

    global_micro = {f"recall@{k}": _mean_nan(v.get(f"recall@{k}", float("nan")) for v in global_micro_vals) for k in k_list}
    global_macro = {f"recall@{k}": _mean_nan(v.get(f"recall@{k}", float("nan")) for v in global_macro_vals) for k in k_list}
    global_micro_std = {
        f"recall@{k}": float(np.std([v.get(f"recall@{k}", float("nan")) for v in global_micro_vals]))
        if len(global_micro_vals) > 1
        else 0.0
        for k in k_list
    }
    global_macro_std = {
        f"recall@{k}": float(np.std([v.get(f"recall@{k}", float("nan")) for v in global_macro_vals]))
        if len(global_macro_vals) > 1
        else 0.0
        for k in k_list
    }
    return partition_results, global_micro, global_micro_std, global_macro, global_macro_std


def _mean_nan(values: Iterable[float]) -> float:
    xs = [float(v) for v in values if not math.isnan(float(v))]
    return float(np.mean(xs)) if xs else float("nan")


def compute_global_recall_micro(
    partition_results: Sequence[dict],
    k_list: Sequence[int] = DEFAULT_RECALL_K_LIST,
) -> dict[str, float]:
    """Query-count weighted global recall across partitions."""
    out: dict[str, float] = {}
    for k in k_list:
        key = f"recall@{k}"
        num = 0.0
        den = 0.0
        for pr in partition_results:
            qn = int(pr.get("qry_pool", 0))
            val = float(pr.get("recall", {}).get(key, float("nan")))
            if qn > 0 and not math.isnan(val):
                num += val * qn
                den += qn
        out[key] = float(num / den) if den > 0 else float("nan")
    return out


def compute_global_recall_macro(
    partition_results: Sequence[dict],
    k_list: Sequence[int] = DEFAULT_RECALL_K_LIST,
) -> dict[str, float]:
    """Unweighted mean of partition recalls."""
    out: dict[str, float] = {}
    for k in k_list:
        key = f"recall@{k}"
        vals = [float(pr.get("recall", {}).get(key, float("nan"))) for pr in partition_results]
        out[key] = _mean_nan(vals)
    return out
