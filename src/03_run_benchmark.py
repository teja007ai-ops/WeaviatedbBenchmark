"""Run one Weaviate v1.41.3 benchmark configuration against frozen Stage 1 artifacts.

Logs all 8 mandatory metrics (space, P50/P95/P99 latency, recall-locked QPS, raw vs.
rescored quantization, FAISS Recall@K, split ingest/compress build time, filtered search)
to `results/<run_name>_benchmark.csv` plus raw per-query latencies.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
from weaviate.classes.query import Filter

# Import sibling module whose filename starts with digits (`02_weaviate_utils.py`).
_UTILS_PATH = Path(__file__).with_name("02_weaviate_utils.py")
_SPEC = importlib.util.spec_from_file_location("weaviate_utils", _UTILS_PATH)
assert _SPEC and _SPEC.loader
wutils = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(wutils)

CSV_COLUMNS = [
    "run_name",
    "config",
    "quant_mode",
    "rescore_limit",
    "rescore_factor",
    "query_scope",
    "filter_field",
    "filter_value",
    "filter_selectivity",
    "ef",
    "threads",
    "num_corpus",
    "num_queries",
    "train_limit",
    "compressed",
    "batch_insert_sec",
    "async_index_compress_sec",
    "total_build_sec",
    "peak_build_ram_mb",
    "idle_ram_mb",
    "ram_source",
    "logical_disk_mb",
    "physical_disk_mb",
    "latency_p50_ms",
    "latency_p95_ms",
    "latency_p99_ms",
    "qps",
    "qps_total_queries",
    "recall_at_10",
    "recall_at_50",
    "recall_at_100",
    "avg_returned_count",
]


def _recall_at_k(pred_ids: list[int], gt_row: np.ndarray, k: int) -> float:
    """Compute Recall@K against exact ground truth, ignoring -1 sentinel padding."""
    valid_gt = [int(x) for x in gt_row[:k] if x >= 0]
    if not valid_gt:
        return 0.0
    return len(set(pred_ids[:k]).intersection(valid_gt)) / len(valid_gt)


def _search_once(
    collection: Any,
    query_vec: list[float],
    limit: int,
    weaviate_filter: Any = None,
) -> tuple[list[int], float]:
    """Execute one gRPC near_vector query and return (row_idx_list, elapsed_ms)."""
    t0 = time.perf_counter()
    res = collection.query.near_vector(
        near_vector=query_vec,
        limit=limit,
        filters=weaviate_filter,
        return_properties=["row_idx"],
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ids = [int(obj.properties["row_idx"]) for obj in res.objects]
    return ids, elapsed_ms


def _run_warmup(
    collection: Any,
    query_lists: list[list[float]],
    n_warmup: int,
    limit: int,
    weaviate_filter: Any = None,
) -> None:
    """Run untimed warmup queries so OS page caches and Go allocator settle before timing."""
    if n_warmup <= 0:
        return
    total_q = len(query_lists)
    for i in range(n_warmup):
        _search_once(collection, query_lists[i % total_q], limit=limit, weaviate_filter=weaviate_filter)


def _measure_single_thread(
    collection: Any,
    query_lists: list[list[float]],
    gt: np.ndarray,
    limit: int,
    weaviate_filter: Any = None,
) -> tuple[dict[str, float], list[float]]:
    """Measure concurrency=1 P50/P95/P99 latency, Recall@10, and returned result counts."""
    latencies: list[float] = []
    recalls_10: list[float] = []
    counts: list[int] = []

    for i, qvec in enumerate(query_lists):
        ids, elapsed_ms = _search_once(collection, qvec, limit=limit, weaviate_filter=weaviate_filter)
        latencies.append(elapsed_ms)
        recalls_10.append(_recall_at_k(ids, gt[i], limit))
        counts.append(len(ids))

    arr = np.asarray(latencies, dtype=np.float64)
    metrics = {
        "latency_p50_ms": round(float(np.percentile(arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(arr, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(arr, 99)), 3),
        "recall_at_10": round(float(np.mean(recalls_10)), 4),
        "avg_returned_count": round(float(np.mean(counts)), 2),
    }
    return metrics, latencies


def _measure_deep_recall(
    collection: Any,
    query_lists: list[list[float]],
    gt: np.ndarray,
    ef: int,
) -> tuple[float | None, float | None]:
    """Measure Recall@50 and Recall@100 only when `ef >= k`.

    Weaviate HNSW enforces `effective_ef = max(ef, limit)`. Calling `limit=100` while
    `ef=32` or `ef=64` silently overrides `ef` to 100, producing duplicate results.
    """
    k_eff = gt.shape[1]
    want_50 = k_eff >= 50 and ef >= 50
    want_100 = k_eff >= 100 and ef >= 100
    if not want_50 and not want_100:
        return None, None
    limit = 100 if want_100 else 50
    r50, r100 = [], []
    for i, qvec in enumerate(query_lists):
        ids, _ = _search_once(collection, qvec, limit=limit)
        if want_50:
            r50.append(_recall_at_k(ids, gt[i], 50))
        if want_100:
            r100.append(_recall_at_k(ids, gt[i], 100))
    return (
        round(float(np.mean(r50)), 4) if r50 else None,
        round(float(np.mean(r100)), 4) if r100 else None,
    )


def _measure_qps(
    collection: Any,
    query_lists: list[list[float]],
    gt: np.ndarray,
    n_threads: int,
    limit: int,
    min_total_queries: int = 400,
) -> tuple[float, float, int, dict[str, float]]:
    """Measure steady throughput, Recall@10, and real concurrent P50/P95/P99 latency."""
    if n_threads <= 0:
        raise ValueError(f"n_threads must be positive (got {n_threads}).")
    if min_total_queries <= 0:
        raise ValueError(f"min_total_queries must be positive (got {min_total_queries}).")
    n_q = len(query_lists)
    reps = max(1, (min_total_queries + n_q - 1) // n_q)
    work_indices = [i % n_q for i in range(reps * n_q)]

    def _task(idx: int) -> tuple[float, float]:
        ids, elapsed_ms = _search_once(collection, query_lists[idx], limit=limit)
        return _recall_at_k(ids, gt[idx], limit), elapsed_ms

    t0 = time.perf_counter()
    if n_threads == 1:
        results = [_task(idx) for idx in work_indices]
    else:
        with ThreadPoolExecutor(max_workers=n_threads) as pool:
            results = list(pool.map(_task, work_indices))
    wall_sec = time.perf_counter() - t0
    recalls = [r[0] for r in results]
    lat_arr = np.asarray([r[1] for r in results], dtype=np.float64)
    conc_lats = {
        "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 3),
        "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 3),
        "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 3),
    }
    total = len(work_indices)
    return round(total / wall_sec, 2), round(float(np.mean(recalls)), 4), total, conc_lats


def _append_csv_rows(csv_path: Path, rows: list[dict[str, Any]]) -> None:
    """Append summary rows to the benchmark CSV, refusing duplicate (run_name, config) entries."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    if not write_header and rows:
        existing = pd.read_csv(csv_path, usecols=["run_name", "config"])
        existing_pairs = set(zip(existing["run_name"].astype(str), existing["config"].astype(str)))
        new_key = (str(rows[0]["run_name"]), str(rows[0]["config"]))
        if new_key in existing_pairs:
            raise ValueError(
                f"CSV '{csv_path}' already contains run_name='{new_key[0]}', config='{new_key[1]}'. "
                "Delete the CSV or choose a new --run-name to avoid duplicate rows."
            )
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)


def run_benchmark(args: argparse.Namespace) -> None:
    data_dir = args.data_dir
    corpus_df = pd.read_parquet(data_dir / "corpus.parquet")
    corpus_vecs = np.load(data_dir / "corpus_vectors.npy")
    query_vecs = np.load(data_dir / "query_vectors.npy")
    gt_unfiltered = np.load(data_dir / "gt_unfiltered.npy")
    audit = json.loads((data_dir / "audit_report.json").read_text(encoding="utf-8"))
    selected_filters = audit["selected_filters"]
    gt_filters = {
        b["bucket_name"]: np.load(data_dir / f"gt_filter_{b['bucket_name']}.npy")
        for b in selected_filters
    }

    query_lists = query_vecs.tolist()
    num_corpus = len(corpus_df)
    num_queries = len(query_lists)
    collection_name = f"Bench_{args.run_name}_{args.config}".replace("-", "_")
    expect_compressed = args.config != "baseline"

    client = wutils.connect_weaviate(host=args.host, http_port=args.http_port, grpc_port=args.grpc_port)
    try:
        meta = client.get_meta()
        print(f"Connected to Weaviate v{meta.get('version')} | config={args.config} | N={num_corpus:,} | Q={num_queries:,}")

        col = wutils.create_collection(
            client=client,
            name=collection_name,
            config_name=args.config,
            train_limit=args.train_limit,
            corpus_size=num_corpus,
        )

        # Keep RamMonitor alive through insert, async compression, AND idle settle so peak >= idle.
        with wutils.RamMonitor(runtime=args.runtime, unit=args.unit, pid=args.weaviate_pid) as mon:
            batch_insert_sec = wutils.ingest_corpus(col, corpus_df, corpus_vecs, batch_size=args.batch_size)
            async_compress_sec, is_compressed = wutils.wait_until_ready(
                client=client,
                collection_name=collection_name,
                expect_compressed=expect_compressed,
                expected_count=num_corpus,
                timeout_sec=args.ready_timeout_sec,
            )
            if args.idle_wait_sec > 0:
                time.sleep(args.idle_wait_sec)
            idle_ram_mb = wutils.sample_ram_mb(runtime=args.runtime, unit=args.unit, pid=args.weaviate_pid)["current_mb"]
        peak_build_ram_mb = round(max(mon.peak_mb, idle_ram_mb), 2)
        ram_source = mon.source
        total_build_sec = round(batch_insert_sec + async_compress_sec, 4)

        print(
            f"Build complete: insert={batch_insert_sec:.3f}s async_compress={async_compress_sec:.3f}s "
            f"compressed={is_compressed} peak_ram={peak_build_ram_mb:.1f} MiB ({ram_source})"
        )

        disk = wutils.measure_disk_mb(args.weaviate_data_dir)
        print(
            f"Steady-state: idle_ram={idle_ram_mb:.1f} MiB | "
            f"disk logical={disk['logical_mb']:.2f} MiB physical={disk['physical_mb']:.2f} MiB"
        )

        base_row = {
            "run_name": args.run_name,
            "config": args.config,
            "num_corpus": num_corpus,
            "num_queries": num_queries,
            "train_limit": args.train_limit if args.config in ("rq4c", "rq1c") else "",
            "compressed": is_compressed,
            "batch_insert_sec": round(batch_insert_sec, 4),
            "async_index_compress_sec": round(async_compress_sec, 4),
            "total_build_sec": total_build_sec,
            "peak_build_ram_mb": peak_build_ram_mb,
            "idle_ram_mb": idle_ram_mb,
            "ram_source": ram_source,
            "logical_disk_mb": disk["logical_mb"],
            "physical_disk_mb": disk["physical_mb"],
        }

        modes = [("none", False)] if args.config == "baseline" else [("raw", False), ("rescored", True)]
        csv_rows: list[dict[str, Any]] = []
        raw_latencies: list[dict[str, Any]] = []
        baseline_max_recall10 = 0.0

        for quant_mode, enable_rescore in modes:
            if enable_rescore:
                preset = wutils.reconfigure_rescore(col, args.config)
                rescore_limit, rescore_factor = int(preset["rescore_limit"]), float(preset["rescore_factor"])
                print(f"\n--> Mode: {quant_mode} (rescore_limit={rescore_limit}, rescore_factor={rescore_factor})")
            else:
                rescore_limit, rescore_factor = 0, 0.0
                print(f"\n--> Mode: {quant_mode} (rescore_limit={rescore_limit})")

            for ef in args.ef_values:
                wutils.reconfigure_ef(col, ef)
                _run_warmup(col, query_lists, n_warmup=args.warmup_queries, limit=args.top_k)

                st_metrics, lats = _measure_single_thread(col, query_lists, gt_unfiltered, limit=args.top_k)
                r50, r100 = _measure_deep_recall(col, query_lists, gt_unfiltered, ef=ef)
                if args.config == "baseline":
                    baseline_max_recall10 = max(baseline_max_recall10, st_metrics["recall_at_10"])

                for qi, ms in enumerate(lats):
                    raw_latencies.append(
                        {
                            "config": args.config,
                            "quant_mode": quant_mode,
                            "query_scope": "unfiltered",
                            "ef": ef,
                            "query_idx": qi,
                            "latency_ms": round(ms, 4),
                        }
                    )

                for n_threads in args.threads:
                    qps, qps_r10, total_exec, conc_lats = _measure_qps(
                        col,
                        query_lists,
                        gt_unfiltered,
                        n_threads=n_threads,
                        limit=args.top_k,
                        min_total_queries=args.min_qps_queries,
                    )
                    # threads=1 logs clean isolated c=1 latency; threads>1 logs true concurrent latency.
                    lat_fields = (
                        {
                            "latency_p50_ms": st_metrics["latency_p50_ms"],
                            "latency_p95_ms": st_metrics["latency_p95_ms"],
                            "latency_p99_ms": st_metrics["latency_p99_ms"],
                        }
                        if n_threads == 1
                        else conc_lats
                    )
                    row = {
                        **base_row,
                        "quant_mode": quant_mode,
                        "rescore_limit": rescore_limit,
                        "rescore_factor": rescore_factor,
                        "query_scope": "unfiltered",
                        "filter_field": "",
                        "filter_value": "",
                        "filter_selectivity": 1.0,
                        "ef": ef,
                        "threads": n_threads,
                        **lat_fields,
                        "avg_returned_count": st_metrics["avg_returned_count"],
                        "qps": qps,
                        "qps_total_queries": total_exec,
                        "recall_at_10": qps_r10,
                        "recall_at_50": r50 if r50 is not None else "",
                        "recall_at_100": r100 if r100 is not None else "",
                    }
                    csv_rows.append(row)
                    print(
                        f"  ef={ef:>3d} thr={n_threads} | R@10={qps_r10:.4f} | "
                        f"P50={lat_fields['latency_p50_ms']:.2f}ms P95={lat_fields['latency_p95_ms']:.2f}ms "
                        f"P99={lat_fields['latency_p99_ms']:.2f}ms | QPS={qps:.1f}"
                    )

            # Filtered metadata search evaluated at fixed mid-ef (64 when present, else first ef).
            filter_ef = 64 if 64 in args.ef_values else args.ef_values[0]
            wutils.reconfigure_ef(col, filter_ef)
            for bucket in selected_filters:
                bname = bucket["bucket_name"]
                wfilter = Filter.by_property(bucket["field"]).contains_any([bucket["value"]])
                _run_warmup(col, query_lists, n_warmup=min(50, args.warmup_queries), limit=args.top_k, weaviate_filter=wfilter)
                f_metrics, f_lats = _measure_single_thread(
                    col, query_lists, gt_filters[bname], limit=args.top_k, weaviate_filter=wfilter
                )
                for qi, ms in enumerate(f_lats):
                    raw_latencies.append(
                        {
                            "config": args.config,
                            "quant_mode": quant_mode,
                            "query_scope": bname,
                            "ef": filter_ef,
                            "query_idx": qi,
                            "latency_ms": round(ms, 4),
                        }
                    )
                csv_rows.append(
                    {
                        **base_row,
                        "quant_mode": quant_mode,
                        "rescore_limit": rescore_limit,
                        "rescore_factor": rescore_factor,
                        "query_scope": bname,
                        "filter_field": bucket["field"],
                        "filter_value": bucket["value"],
                        "filter_selectivity": bucket["actual_selectivity"],
                        "ef": filter_ef,
                        "threads": 1,
                        **f_metrics,
                        "qps": "",
                        "qps_total_queries": "",
                        "recall_at_50": "",
                        "recall_at_100": "",
                    }
                )
                print(
                    f"  FILTER {bname} ({bucket['actual_selectivity']:.1%}) | "
                    f"R@10={f_metrics['recall_at_10']:.4f} avg_ret={f_metrics['avg_returned_count']:.2f} | "
                    f"P50={f_metrics['latency_p50_ms']:.2f}ms P99={f_metrics['latency_p99_ms']:.2f}ms"
                )

        if not args.keep_collection:
            client.collections.delete(collection_name)

        csv_path = args.results_dir / f"{args.run_name}_benchmark.csv"
        lat_path = args.results_dir / f"{args.run_name}_{args.config}_latencies.csv"
        _append_csv_rows(csv_path, csv_rows)
        pd.DataFrame(raw_latencies).to_csv(lat_path, index=False)
        print(f"\nSaved {len(csv_rows)} rows -> {csv_path}")
        print(f"Saved {len(raw_latencies)} latency samples -> {lat_path}")

        # Hard sanity gate: baseline float32 HNSW must reach Recall@10 >= 0.95 or metrics are broken.
        if args.config == "baseline" and baseline_max_recall10 < 0.95:
            raise RuntimeError(
                f"HARD GATE FAILED: baseline max Recall@10={baseline_max_recall10:.4f} < 0.95. "
                "Check distance metric (COSINE vs IP) and L2 normalization."
            )
    finally:
        client.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark one Weaviate v1.41.3 config on frozen artifacts.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/tier1_1k"))
    parser.add_argument("--config", choices=wutils.VALID_CONFIGS, required=True)
    parser.add_argument("--train-limit", type=int, default=500)
    parser.add_argument("--runtime", choices=("binary", "podman"), default="binary")
    parser.add_argument("--unit", default="weaviate-bench")
    parser.add_argument("--weaviate-data-dir", type=Path, default=Path("weaviate_data"))
    parser.add_argument("--weaviate-pid", type=int, default=None)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--http-port", type=int, default=8080)
    parser.add_argument("--grpc-port", type=int, default=50051)
    parser.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    parser.add_argument("--ef-values", type=int, nargs="+", default=[32, 64, 128])
    parser.add_argument("--warmup-queries", type=int, default=200)
    parser.add_argument("--min-qps-queries", type=int, default=400)
    parser.add_argument("--idle-wait-sec", type=float, default=30.0)
    parser.add_argument("--ready-timeout-sec", type=float, default=180.0)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--run-name", default="tier1_1k")
    parser.add_argument("--results-dir", type=Path, default=Path("results"))
    parser.add_argument("--keep-collection", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run_benchmark(parse_args())
