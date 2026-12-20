"""Generate Markdown benchmark comparison tables and Scale Validity warnings from CSV results."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def _md_table(df: pd.DataFrame, cols: list[tuple[str, str]]) -> str:
    """Render a compact GitHub-flavored Markdown table from selected (column, header) pairs."""
    headers = [label for _, label in cols]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for _, row in df.iterrows():
        vals = [str(row[col]) if pd.notna(row[col]) and row[col] != "" else "-" for col, _ in cols]
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


def build_report(csv_path: Path, data_dir: Path) -> str:
    df = pd.read_csv(csv_path)
    manifest = json.loads((data_dir / "manifest.json").read_text(encoding="utf-8"))
    n_rows = int(manifest["num_rows"])
    if n_rows <= 0:
        raise ValueError(f"manifest num_rows must be positive (got {n_rows}).")
    dim = int(manifest["embedding"]["dim"])
    raw_vec_mb = (n_rows * dim * 4) / (1024.0 * 1024.0)

    parts: list[str] = [
        f"# Weaviate v1.41.3 Benchmark Report — `{csv_path.stem}`",
        "",
        f"- **Corpus:** `{n_rows:,}` rows · `{dim}`-dim L2-normalized `float32` (`{raw_vec_mb:.2f} MiB` raw vectors)",
        f"- **Queries:** `{manifest['num_queries']}` (`{manifest['query_mode']}`, seed `{manifest['seed']}`)",
        f"- **Encoder:** `{manifest['embedding']['model']}` (`{manifest['embedding']['device']}`, `{manifest['embedding']['inference_dtype']}`)",
        "",
    ]

    # 1. Build time & space (one row per config).
    build_df = (
        df.drop_duplicates(subset=["config"])
        .copy()
        .assign(
            ram_bytes_per_row=lambda d: (d["idle_ram_mb"] * 1024 * 1024 / n_rows).round(0).astype(int),
            disk_bytes_per_row=lambda d: (d["physical_disk_mb"] * 1024 * 1024 / n_rows).round(0).astype(int),
        )
    )
    parts += [
        "## 1. Ingestion, Build Time & Space",
        _md_table(
            build_df,
            [
                ("config", "Config"),
                ("compressed", "Compressed"),
                ("batch_insert_sec", "Insert (s)"),
                ("async_index_compress_sec", "Async/Compress (s)"),
                ("peak_build_ram_mb", "Peak RAM (MiB)"),
                ("idle_ram_mb", "Idle RAM (MiB)"),
                ("logical_disk_mb", "Logical Disk (MiB)"),
                ("physical_disk_mb", "Physical Disk (MiB)"),
                ("ram_bytes_per_row", "RAM B/row"),
                ("disk_bytes_per_row", "Disk B/row"),
            ],
        ),
        "",
    ]

    # 2. Unfiltered Recall vs. Latency (concurrency=1).
    unfilt_1t = df[(df["query_scope"] == "unfiltered") & (df["threads"] == 1)].copy()
    parts += [
        "## 2. Unfiltered Latency (c=1) & Recall (Raw vs. 2-Step Rescore)",
        _md_table(
            unfilt_1t,
            [
                ("config", "Config"),
                ("quant_mode", "Mode"),
                ("ef", "ef"),
                ("rescore_limit", "Rescore Limit"),
                ("rescore_factor", "Factor"),
                ("recall_at_10", "R@10"),
                ("recall_at_50", "R@50"),
                ("recall_at_100", "R@100"),
                ("latency_p50_ms", "P50 (ms)"),
                ("latency_p95_ms", "P95 (ms)"),
                ("latency_p99_ms", "P99 (ms)"),
            ],
        ),
        "",
    ]

    # 3. QPS at locked recall across thread sweep.
    unfilt_all = df[df["query_scope"] == "unfiltered"].copy()
    if "qps_total_queries" in unfilt_all.columns:
        unfilt_all["qps_total_queries"] = unfilt_all["qps_total_queries"].apply(
            lambda v: int(v) if pd.notna(v) and v != "" else ""
        )
    parts += [
        "## 3. Throughput (QPS Paired Strictly With Recall@10)",
        _md_table(
            unfilt_all,
            [
                ("config", "Config"),
                ("quant_mode", "Mode"),
                ("ef", "ef"),
                ("threads", "Threads"),
                ("recall_at_10", "R@10"),
                ("qps", "QPS"),
                ("qps_total_queries", "Queries Timed"),
            ],
        ),
        "",
    ]

    # 4. Filtered metadata search.
    filt_df = df[df["query_scope"] != "unfiltered"].copy()
    if not filt_df.empty:
        parts += [
            "## 4. Filtered Metadata Search (Real Corpus Tags)",
            _md_table(
                filt_df,
                [
                    ("config", "Config"),
                    ("quant_mode", "Mode"),
                    ("filter_field", "Field"),
                    ("filter_value", "Value"),
                    ("filter_selectivity", "Selectivity"),
                    ("ef", "ef"),
                    ("recall_at_10", "R@10"),
                    ("avg_returned_count", "Avg Returned"),
                    ("latency_p50_ms", "P50 (ms)"),
                    ("latency_p95_ms", "P95 (ms)"),
                    ("latency_p99_ms", "P99 (ms)"),
                ],
            ),
            "",
        ]

    # 5. Honest Scale Validity Warning when corpus fits inside CPU cache.
    if n_rows <= 10_000 and not unfilt_1t.empty:
        r10_vals = unfilt_1t["recall_at_10"]
        r10_min, r10_max = float(r10_vals.min()), float(r10_vals.max())
        parts += [
            "## 5. Scale Validity Warning (Why Tier 1 Cannot Pick a Production DB)",
            "",
            f"> **Warning:** This run used only **`{n_rows:,}` rows** (`{raw_vec_mb:.2f} MiB` of raw `float32` vectors).",
            "",
            f"- **CPU Cache Fit:** `{raw_vec_mb:.2f} MiB` fits completely inside a typical laptop L3 cache (`6–12 MiB`), so HNSW traversal barely touches main RAM.",
            f"- **Recall Saturation:** Across tested configs/modes, unfiltered `Recall@10` sits between **`{r10_min:.4f}` and `{r10_max:.4f}`** (spread `{r10_max - r10_min:.4f}`). Compression trade-offs only separate sharply at `100k–500k+` rows.",
            "- **Overhead-Bound Latency:** At this scale, most of P50/P95/P99 latency is Python/gRPC serialization and socket round-trips, not vector distance computation.",
            "- **Runtime-Dominated Space:** Fixed Go runtime + empty LSM overhead (~50–150 MiB) swamps the 1.5 MiB vector matrix, so linear `bytes/row` extrapolation to millions of rows from Tier 1 is invalid.",
            "- **Tier 2 Fix (Kaggle GPU):** Run the exact same `src/` scripts on **`200k–500k` OpenScholar rows** (`--targets 0.50 0.10 0.01 --min-filter-count 500 --train-limit 10000`) for true HNSW, RQ quantization, and 1% filter separation.",
            "",
        ]

    # Scale-aware linear projection (explicitly labeled as rough upper-bound / GC-sensitive estimate).
    target_n = 200_000 if n_rows < 100_000 else 57_000_000
    target_label = "200k" if target_n == 200_000 else "57M"
    caveat = (
        "Upper-Bound Only — Fixed Overhead Inflates Tier 1"
        if n_rows < 100_000
        else "Rough Single-Point RSS Projection — Sensitive to Go GC & Fixed Overhead"
    )
    proj_rows = []
    for _, r in build_df.iterrows():
        idle_mb_per_row = r["idle_ram_mb"] / n_rows
        disk_mb_per_row = r["physical_disk_mb"] / n_rows
        proj_rows.append(
            {
                "config": r["config"],
                "idle_ram_mb": r["idle_ram_mb"],
                "proj_ram_gb": round(idle_mb_per_row * target_n / 1024.0, 2),
                "proj_disk_gb": round(disk_mb_per_row * target_n / 1024.0, 2),
            }
        )
    parts += [
        f"## 6. Naive Linear Projection to {target_label} Rows ({caveat})",
        _md_table(
            pd.DataFrame(proj_rows),
            [
                ("config", "Config"),
                ("idle_ram_mb", "Measured Idle RAM (MiB)"),
                ("proj_ram_gb", f"Naive {target_label} RAM (GiB)"),
                ("proj_disk_gb", f"Naive {target_label} Disk (GiB)"),
            ],
        ),
        "",
    ]

    return "\n".join(parts)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze Weaviate benchmark CSV into Markdown tables.")
    parser.add_argument("--csv", type=Path, default=Path("results/tier1_1k_benchmark.csv"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/tier1_1k"))
    parser.add_argument("--out", type=Path, default=Path("results/tier1_1k_report.md"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    report = build_report(args.csv, args.data_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nSaved report -> {args.out}")


if __name__ == "__main__":
    main()
