# Weaviate v1.41.3 Benchmark Report — `tier1_1k_benchmark`

- **Corpus:** `1,000` rows · `384`-dim L2-normalized `float32` (`1.46 MiB` raw vectors)
- **Queries:** `200` (`title_only`, seed `42`)
- **Encoder:** `BAAI/bge-small-en-v1.5` (`cpu`, `float32`)

## 1. Ingestion, Build Time & Space
| Config | Compressed | Insert (s) | Async/Compress (s) | Peak RAM (MiB) | Idle RAM (MiB) | Logical Disk (MiB) | Physical Disk (MiB) | RAM B/row | Disk B/row |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | False | 0.4741 | 1.2953 | 96.38 | 94.92 | 15.896 | 15.896 | 99531 | 16668 |
| rq8 | True | 0.4659 | 0.7704 | 108.71 | 107.21 | 16.304 | 16.304 | 112418 | 17096 |
| rq4c | True | 0.5325 | 1.0355 | 102.71 | 102.05 | 16.115 | 16.115 | 107007 | 16898 |
| rq1c | True | 0.517 | 1.2814 | 101.08 | 99.48 | 15.971 | 15.971 | 104312 | 16747 |

## 2. Unfiltered Latency (c=1) & Recall (Raw vs. 2-Step Rescore)
| Config | Mode | ef | Rescore Limit | Factor | R@10 | R@50 | R@100 | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | none | 32 | 0 | 0.0 | 0.998 | 0.9993 | 0.9975 | 1.322 | 1.581 | 1.742 |
| baseline | none | 64 | 0 | 0.0 | 0.9995 | 0.9993 | 0.9975 | 1.317 | 1.584 | 1.67 |
| baseline | none | 128 | 0 | 0.0 | 1.0 | 0.9997 | 0.999 | 1.457 | 1.745 | 1.823 |
| rq8 | raw | 32 | 0 | 0.0 | 0.991 | 0.9928 | 0.993 | 1.323 | 1.606 | 1.948 |
| rq8 | raw | 64 | 0 | 0.0 | 0.992 | 0.9928 | 0.993 | 1.313 | 1.703 | 3.627 |
| rq8 | raw | 128 | 0 | 0.0 | 0.993 | 0.9932 | 0.9939 | 1.538 | 1.861 | 2.04 |
| rq8 | rescored | 32 | 50 | 2.0 | 0.9975 | 0.9993 | 0.993 | 1.414 | 1.706 | 1.865 |
| rq8 | rescored | 64 | 50 | 2.0 | 0.999 | 0.9993 | 0.993 | 1.552 | 1.868 | 2.01 |
| rq8 | rescored | 128 | 50 | 2.0 | 1.0 | 0.9997 | 0.9991 | 1.679 | 2.03 | 2.817 |
| rq4c | raw | 32 | 0 | 0.0 | 0.965 | 0.9725 | 0.9736 | 1.307 | 1.674 | 3.136 |
| rq4c | raw | 64 | 0 | 0.0 | 0.965 | 0.9725 | 0.9736 | 1.305 | 1.546 | 1.751 |
| rq4c | raw | 128 | 0 | 0.0 | 0.965 | 0.9727 | 0.9746 | 1.488 | 1.789 | 3.59 |
| rq4c | rescored | 32 | 50 | 4.0 | 0.9995 | 0.9992 | 0.9736 | 1.372 | 1.775 | 3.552 |
| rq4c | rescored | 64 | 50 | 4.0 | 1.0 | 0.9992 | 0.9736 | 1.596 | 1.903 | 2.037 |
| rq4c | rescored | 128 | 50 | 4.0 | 1.0 | 0.9997 | 0.999 | 1.63 | 1.967 | 2.924 |
| rq1c | raw | 32 | 0 | 0.0 | 0.761 | 0.8018 | 0.8202 | 1.378 | 1.645 | 1.785 |
| rq1c | raw | 64 | 0 | 0.0 | 0.7595 | 0.8018 | 0.8202 | 1.35 | 1.618 | 1.808 |
| rq1c | raw | 128 | 0 | 0.0 | 0.7595 | 0.8015 | 0.8201 | 1.385 | 1.731 | 1.857 |
| rq1c | rescored | 32 | 100 | 10.0 | 0.982 | 0.9772 | 0.8202 | 1.378 | 1.799 | 4.054 |
| rq1c | rescored | 64 | 100 | 10.0 | 0.999 | 0.9772 | 0.8202 | 1.669 | 1.995 | 3.341 |
| rq1c | rescored | 128 | 100 | 10.0 | 1.0 | 0.9941 | 0.9124 | 1.859 | 2.376 | 3.61 |

## 3. Throughput (QPS Paired Strictly With Recall@10)
| Config | Mode | ef | Threads | R@10 | QPS | Queries Timed |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | none | 32 | 1 | 0.998 | 719.25 | 400.0 |
| baseline | none | 32 | 2 | 0.998 | 999.92 | 400.0 |
| baseline | none | 32 | 4 | 0.998 | 1096.1 | 400.0 |
| baseline | none | 64 | 1 | 0.9995 | 695.21 | 400.0 |
| baseline | none | 64 | 2 | 0.9995 | 915.67 | 400.0 |
| baseline | none | 64 | 4 | 0.9995 | 1085.25 | 400.0 |
| baseline | none | 128 | 1 | 1.0 | 632.05 | 400.0 |
| baseline | none | 128 | 2 | 1.0 | 863.51 | 400.0 |
| baseline | none | 128 | 4 | 1.0 | 984.26 | 400.0 |
| rq8 | raw | 32 | 1 | 0.991 | 719.69 | 400.0 |
| rq8 | raw | 32 | 2 | 0.991 | 981.06 | 400.0 |
| rq8 | raw | 32 | 4 | 0.991 | 1067.29 | 400.0 |
| rq8 | raw | 64 | 1 | 0.992 | 690.55 | 400.0 |
| rq8 | raw | 64 | 2 | 0.992 | 937.88 | 400.0 |
| rq8 | raw | 64 | 4 | 0.992 | 1025.07 | 400.0 |
| rq8 | raw | 128 | 1 | 0.993 | 622.75 | 400.0 |
| rq8 | raw | 128 | 2 | 0.993 | 842.37 | 400.0 |
| rq8 | raw | 128 | 4 | 0.993 | 964.98 | 400.0 |
| rq8 | rescored | 32 | 1 | 0.9975 | 682.21 | 400.0 |
| rq8 | rescored | 32 | 2 | 0.9975 | 771.97 | 400.0 |
| rq8 | rescored | 32 | 4 | 0.9975 | 1011.67 | 400.0 |
| rq8 | rescored | 64 | 1 | 0.999 | 610.16 | 400.0 |
| rq8 | rescored | 64 | 2 | 0.999 | 840.4 | 400.0 |
| rq8 | rescored | 64 | 4 | 0.999 | 986.66 | 400.0 |
| rq8 | rescored | 128 | 1 | 1.0 | 580.77 | 400.0 |
| rq8 | rescored | 128 | 2 | 1.0 | 794.17 | 400.0 |
| rq8 | rescored | 128 | 4 | 1.0 | 910.5 | 400.0 |
| rq4c | raw | 32 | 1 | 0.965 | 748.93 | 400.0 |
| rq4c | raw | 32 | 2 | 0.965 | 991.46 | 400.0 |
| rq4c | raw | 32 | 4 | 0.965 | 1137.5 | 400.0 |
| rq4c | raw | 64 | 1 | 0.965 | 696.38 | 400.0 |
| rq4c | raw | 64 | 2 | 0.965 | 936.61 | 400.0 |
| rq4c | raw | 64 | 4 | 0.965 | 1059.31 | 400.0 |
| rq4c | raw | 128 | 1 | 0.965 | 647.61 | 400.0 |
| rq4c | raw | 128 | 2 | 0.965 | 911.59 | 400.0 |
| rq4c | raw | 128 | 4 | 0.965 | 1004.77 | 400.0 |
| rq4c | rescored | 32 | 1 | 0.9995 | 673.66 | 400.0 |
| rq4c | rescored | 32 | 2 | 0.9995 | 816.69 | 400.0 |
| rq4c | rescored | 32 | 4 | 0.9995 | 1010.48 | 400.0 |
| rq4c | rescored | 64 | 1 | 1.0 | 583.96 | 400.0 |
| rq4c | rescored | 64 | 2 | 1.0 | 845.46 | 400.0 |
| rq4c | rescored | 64 | 4 | 1.0 | 965.29 | 400.0 |
| rq4c | rescored | 128 | 1 | 1.0 | 591.09 | 400.0 |
| rq4c | rescored | 128 | 2 | 1.0 | 817.08 | 400.0 |
| rq4c | rescored | 128 | 4 | 1.0 | 964.3 | 400.0 |
| rq1c | raw | 32 | 1 | 0.761 | 735.95 | 400.0 |
| rq1c | raw | 32 | 2 | 0.761 | 1018.1 | 400.0 |
| rq1c | raw | 32 | 4 | 0.761 | 1099.16 | 400.0 |
| rq1c | raw | 64 | 1 | 0.7595 | 709.38 | 400.0 |
| rq1c | raw | 64 | 2 | 0.7595 | 961.05 | 400.0 |
| rq1c | raw | 64 | 4 | 0.7595 | 1194.96 | 400.0 |
| rq1c | raw | 128 | 1 | 0.7595 | 670.23 | 400.0 |
| rq1c | raw | 128 | 2 | 0.7595 | 914.62 | 400.0 |
| rq1c | raw | 128 | 4 | 0.7595 | 1041.76 | 400.0 |
| rq1c | rescored | 32 | 1 | 0.982 | 656.51 | 400.0 |
| rq1c | rescored | 32 | 2 | 0.982 | 828.5 | 400.0 |
| rq1c | rescored | 32 | 4 | 0.982 | 1073.79 | 400.0 |
| rq1c | rescored | 64 | 1 | 0.999 | 585.07 | 400.0 |
| rq1c | rescored | 64 | 2 | 0.999 | 822.64 | 400.0 |
| rq1c | rescored | 64 | 4 | 0.999 | 980.81 | 400.0 |
| rq1c | rescored | 128 | 1 | 1.0 | 529.01 | 400.0 |
| rq1c | rescored | 128 | 2 | 1.0 | 751.71 | 400.0 |
| rq1c | rescored | 128 | 4 | 1.0 | 898.39 | 400.0 |

## 4. Filtered Metadata Search (Real Corpus Tags)
| Config | Mode | Field | Value | Selectivity | ef | R@10 | Avg Returned | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | none | sources | Unpaywall | 0.64 | 64 | 1.0 | 10.0 | 1.503 | 1.965 | 2.746 |
| baseline | none | sources | ScienceParsePlus | 0.273 | 64 | 1.0 | 10.0 | 1.405 | 1.795 | 1.933 |
| baseline | none | s2fieldsofstudy | Business | 0.052 | 64 | 1.0 | 10.0 | 1.26 | 1.633 | 3.914 |
| rq8 | raw | sources | Unpaywall | 0.64 | 64 | 0.9895 | 10.0 | 1.541 | 2.102 | 2.234 |
| rq8 | raw | sources | ScienceParsePlus | 0.273 | 64 | 0.995 | 10.0 | 1.445 | 1.834 | 2.854 |
| rq8 | raw | s2fieldsofstudy | Business | 0.052 | 64 | 0.996 | 10.0 | 1.381 | 1.756 | 2.003 |
| rq8 | rescored | sources | Unpaywall | 0.64 | 64 | 1.0 | 10.0 | 1.69 | 2.112 | 3.215 |
| rq8 | rescored | sources | ScienceParsePlus | 0.273 | 64 | 1.0 | 10.0 | 1.625 | 2.049 | 2.785 |
| rq8 | rescored | s2fieldsofstudy | Business | 0.052 | 64 | 1.0 | 10.0 | 1.487 | 1.763 | 1.934 |
| rq4c | raw | sources | Unpaywall | 0.64 | 64 | 0.964 | 10.0 | 1.379 | 1.745 | 3.201 |
| rq4c | raw | sources | ScienceParsePlus | 0.273 | 64 | 0.969 | 10.0 | 1.245 | 1.498 | 1.72 |
| rq4c | raw | s2fieldsofstudy | Business | 0.052 | 64 | 0.9705 | 10.0 | 1.226 | 1.581 | 2.58 |
| rq4c | rescored | sources | Unpaywall | 0.64 | 64 | 1.0 | 10.0 | 1.667 | 2.052 | 2.184 |
| rq4c | rescored | sources | ScienceParsePlus | 0.273 | 64 | 1.0 | 10.0 | 1.585 | 1.979 | 3.035 |
| rq4c | rescored | s2fieldsofstudy | Business | 0.052 | 64 | 1.0 | 10.0 | 1.465 | 1.847 | 2.812 |
| rq1c | raw | sources | Unpaywall | 0.64 | 64 | 0.7675 | 10.0 | 1.407 | 1.683 | 1.782 |
| rq1c | raw | sources | ScienceParsePlus | 0.273 | 64 | 0.7595 | 10.0 | 1.339 | 1.668 | 1.815 |
| rq1c | raw | s2fieldsofstudy | Business | 0.052 | 64 | 0.824 | 10.0 | 1.213 | 1.488 | 1.569 |
| rq1c | rescored | sources | Unpaywall | 0.64 | 64 | 0.999 | 10.0 | 1.688 | 2.019 | 2.143 |
| rq1c | rescored | sources | ScienceParsePlus | 0.273 | 64 | 1.0 | 10.0 | 1.624 | 2.014 | 3.8 |
| rq1c | rescored | s2fieldsofstudy | Business | 0.052 | 64 | 1.0 | 10.0 | 1.519 | 1.871 | 2.749 |

## 5. Scale Validity Warning (Why Tier 1 Cannot Pick a Production DB)

> **Warning:** This run used only **`1,000` rows** (`1.46 MiB` of raw `float32` vectors).

- **CPU Cache Fit:** `1.46 MiB` fits completely inside a typical laptop L3 cache (`6–12 MiB`), so HNSW traversal barely touches main RAM.
- **Recall Saturation:** Across tested configs/modes, unfiltered `Recall@10` sits between **`0.7595` and `1.0000`** (spread `0.2405`). Compression trade-offs only separate sharply at `100k–500k+` rows.
- **Overhead-Bound Latency:** At this scale, most of P50/P95/P99 latency is Python/gRPC serialization and socket round-trips, not vector distance computation.
- **Runtime-Dominated Space:** Fixed Go runtime + empty LSM overhead (~50–150 MiB) swamps the 1.5 MiB vector matrix, so linear `bytes/row` extrapolation to millions of rows from Tier 1 is invalid.
- **Tier 2 Fix (Kaggle GPU):** Run the exact same `src/` scripts on **`200k–500k` OpenScholar rows** (`--targets 0.50 0.10 0.01 --min-filter-count 500 --train-limit 10000`) for true HNSW, RQ quantization, and 1% filter separation.

## 6. Naive Linear Projection to 200k Rows (Upper-Bound Only — Fixed Overhead Inflates Tier 1)
| Config | Measured Idle RAM (MiB) | Naive 200k RAM (GiB) | Naive 200k Disk (GiB) |
| --- | --- | --- | --- |
| baseline | 94.92 | 18.54 | 3.1 |
| rq8 | 107.21 | 20.94 | 3.18 |
| rq4c | 102.05 | 19.93 | 3.15 |
| rq1c | 99.48 | 19.43 | 3.12 |
