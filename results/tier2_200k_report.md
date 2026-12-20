# Weaviate v1.41.3 Benchmark Report — `tier2_200k_benchmark`

- **Corpus:** `200,000` rows · `384`-dim L2-normalized `float32` (`292.97 MiB` raw vectors)
- **Queries:** `1000` (`held_out`, seed `42`)
- **Encoder:** `BAAI/bge-small-en-v1.5` (`cuda`, `float16`)

## 1. Ingestion, Build Time & Space
| Config | Compressed | Insert (s) | Async/Compress (s) | Peak RAM (MiB) | Idle RAM (MiB) | Logical Disk (MiB) | Physical Disk (MiB) | RAM B/row | Disk B/row |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | False | 180.8271 | 1.2004 | 1882.37 | 1938.29 | 1349.241 | 1349.241 | 10162 | 7074 |
| rq8 | True | 170.3022 | 2.1096 | 1690.48 | 1012.6 | 1451.085 | 1451.085 | 5309 | 7608 |
| rq4c | True | 173.9103 | 1.6304 | 1564.91 | 826.21 | 1467.934 | 1467.934 | 4332 | 7696 |
| rq1c | True | 171.2601 | 2.0395 | 1586.45 | 816.18 | 1386.29 | 1386.29 | 4279 | 7268 |

## 2. Unfiltered Latency (c=1) & Recall (Raw vs. 2-Step Rescore)
| Config | Mode | ef | Rescore Limit | Factor | R@10 | R@50 | R@100 | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | none | 32 | 0 | 0.0 | 0.9637 | 0.977 | 0.9554 | 1.793 | 2.077 | 2.204 |
| baseline | none | 64 | 0 | 0.0 | 0.984 | 0.977 | 0.9554 | 2.055 | 2.471 | 2.663 |
| baseline | none | 128 | 0 | 0.0 | 0.991 | 0.9836 | 0.9702 | 2.55 | 3.243 | 3.493 |
| rq8 | raw | 32 | 0 | 0.0 | 0.9553 | 0.9723 | 0.9534 | 1.713 | 2.085 | 2.359 |
| rq8 | raw | 64 | 0 | 0.0 | 0.9759 | 0.9723 | 0.9534 | 1.863 | 2.318 | 2.877 |
| rq8 | raw | 128 | 0 | 0.0 | 0.982 | 0.9783 | 0.9673 | 2.205 | 2.759 | 3.029 |
| rq8 | rescored | 32 | 50 | 2.0 | 0.9621 | 0.9767 | 0.9534 | 1.97 | 2.36 | 2.567 |
| rq8 | rescored | 64 | 50 | 2.0 | 0.9843 | 0.9767 | 0.9534 | 2.148 | 2.553 | 2.766 |
| rq8 | rescored | 128 | 50 | 2.0 | 0.9913 | 0.9834 | 0.9704 | 2.525 | 3.171 | 3.656 |
| rq4c | raw | 32 | 0 | 0.0 | 0.9259 | 0.9433 | 0.932 | 1.695 | 1.976 | 2.128 |
| rq4c | raw | 64 | 0 | 0.0 | 0.9404 | 0.9433 | 0.932 | 1.838 | 2.216 | 2.365 |
| rq4c | raw | 128 | 0 | 0.0 | 0.9451 | 0.9474 | 0.9414 | 2.206 | 2.985 | 4.363 |
| rq4c | rescored | 32 | 50 | 4.0 | 0.963 | 0.9769 | 0.932 | 1.939 | 2.281 | 2.497 |
| rq4c | rescored | 64 | 50 | 4.0 | 0.9835 | 0.9769 | 0.932 | 2.134 | 2.532 | 2.776 |
| rq4c | rescored | 128 | 50 | 4.0 | 0.9912 | 0.9832 | 0.97 | 2.447 | 3.037 | 3.376 |
| rq1c | raw | 32 | 0 | 0.0 | 0.6321 | 0.6685 | 0.6781 | 1.689 | 2.018 | 2.318 |
| rq1c | raw | 64 | 0 | 0.0 | 0.6348 | 0.6685 | 0.6781 | 1.888 | 2.335 | 2.549 |
| rq1c | raw | 128 | 0 | 0.0 | 0.6368 | 0.6695 | 0.6803 | 2.152 | 2.768 | 3.075 |
| rq1c | rescored | 32 | 100 | 10.0 | 0.8899 | 0.8615 | 0.6781 | 1.932 | 2.296 | 2.731 |
| rq1c | rescored | 64 | 100 | 10.0 | 0.9591 | 0.8615 | 0.6781 | 2.158 | 2.584 | 2.94 |
| rq1c | rescored | 128 | 100 | 10.0 | 0.9817 | 0.9084 | 0.7599 | 2.618 | 3.235 | 3.557 |

## 3. Throughput (QPS Paired Strictly With Recall@10)
| Config | Mode | ef | Threads | R@10 | QPS | Queries Timed |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | none | 32 | 1 | 0.9637 | 555.05 | 1000 |
| baseline | none | 32 | 2 | 0.9637 | 952.1 | 1000 |
| baseline | none | 32 | 4 | 0.9637 | 937.43 | 1000 |
| baseline | none | 64 | 1 | 0.984 | 466.3 | 1000 |
| baseline | none | 64 | 2 | 0.984 | 798.42 | 1000 |
| baseline | none | 64 | 4 | 0.984 | 966.51 | 1000 |
| baseline | none | 128 | 1 | 0.991 | 378.0 | 1000 |
| baseline | none | 128 | 2 | 0.991 | 639.84 | 1000 |
| baseline | none | 128 | 4 | 0.991 | 875.11 | 1000 |
| rq8 | raw | 32 | 1 | 0.9553 | 599.51 | 1000 |
| rq8 | raw | 32 | 2 | 0.9553 | 943.02 | 1000 |
| rq8 | raw | 32 | 4 | 0.9553 | 1059.65 | 1000 |
| rq8 | raw | 64 | 1 | 0.9759 | 511.04 | 1000 |
| rq8 | raw | 64 | 2 | 0.9759 | 920.54 | 1000 |
| rq8 | raw | 64 | 4 | 0.9759 | 949.04 | 1000 |
| rq8 | raw | 128 | 1 | 0.982 | 436.04 | 1000 |
| rq8 | raw | 128 | 2 | 0.982 | 782.53 | 1000 |
| rq8 | raw | 128 | 4 | 0.982 | 899.94 | 1000 |
| rq8 | rescored | 32 | 1 | 0.9621 | 500.71 | 1000 |
| rq8 | rescored | 32 | 2 | 0.9621 | 803.99 | 1000 |
| rq8 | rescored | 32 | 4 | 0.9621 | 928.17 | 1000 |
| rq8 | rescored | 64 | 1 | 0.9843 | 447.57 | 1000 |
| rq8 | rescored | 64 | 2 | 0.9843 | 748.13 | 1000 |
| rq8 | rescored | 64 | 4 | 0.9843 | 901.01 | 1000 |
| rq8 | rescored | 128 | 1 | 0.9913 | 389.84 | 1000 |
| rq8 | rescored | 128 | 2 | 0.9913 | 666.26 | 1000 |
| rq8 | rescored | 128 | 4 | 0.9913 | 743.76 | 1000 |
| rq4c | raw | 32 | 1 | 0.9259 | 578.16 | 1000 |
| rq4c | raw | 32 | 2 | 0.9259 | 931.8 | 1000 |
| rq4c | raw | 32 | 4 | 0.9259 | 977.58 | 1000 |
| rq4c | raw | 64 | 1 | 0.9404 | 504.6 | 1000 |
| rq4c | raw | 64 | 2 | 0.9404 | 778.09 | 1000 |
| rq4c | raw | 64 | 4 | 0.9404 | 941.55 | 1000 |
| rq4c | raw | 128 | 1 | 0.9451 | 432.86 | 1000 |
| rq4c | raw | 128 | 2 | 0.9451 | 785.83 | 1000 |
| rq4c | raw | 128 | 4 | 0.9451 | 953.14 | 1000 |
| rq4c | rescored | 32 | 1 | 0.963 | 500.18 | 1000 |
| rq4c | rescored | 32 | 2 | 0.963 | 818.79 | 1000 |
| rq4c | rescored | 32 | 4 | 0.963 | 909.13 | 1000 |
| rq4c | rescored | 64 | 1 | 0.9835 | 443.57 | 1000 |
| rq4c | rescored | 64 | 2 | 0.9835 | 751.88 | 1000 |
| rq4c | rescored | 64 | 4 | 0.9835 | 808.48 | 1000 |
| rq4c | rescored | 128 | 1 | 0.9912 | 380.97 | 1000 |
| rq4c | rescored | 128 | 2 | 0.9912 | 653.65 | 1000 |
| rq4c | rescored | 128 | 4 | 0.9912 | 829.11 | 1000 |
| rq1c | raw | 32 | 1 | 0.6321 | 572.12 | 1000 |
| rq1c | raw | 32 | 2 | 0.6321 | 982.7 | 1000 |
| rq1c | raw | 32 | 4 | 0.6321 | 1012.27 | 1000 |
| rq1c | raw | 64 | 1 | 0.6348 | 515.05 | 1000 |
| rq1c | raw | 64 | 2 | 0.6348 | 893.98 | 1000 |
| rq1c | raw | 64 | 4 | 0.6348 | 1021.0 | 1000 |
| rq1c | raw | 128 | 1 | 0.6368 | 454.75 | 1000 |
| rq1c | raw | 128 | 2 | 0.6368 | 707.87 | 1000 |
| rq1c | raw | 128 | 4 | 0.6368 | 954.14 | 1000 |
| rq1c | rescored | 32 | 1 | 0.8899 | 496.92 | 1000 |
| rq1c | rescored | 32 | 2 | 0.8899 | 838.21 | 1000 |
| rq1c | rescored | 32 | 4 | 0.8899 | 928.33 | 1000 |
| rq1c | rescored | 64 | 1 | 0.9591 | 439.54 | 1000 |
| rq1c | rescored | 64 | 2 | 0.9591 | 726.08 | 1000 |
| rq1c | rescored | 64 | 4 | 0.9591 | 813.89 | 1000 |
| rq1c | rescored | 128 | 1 | 0.9817 | 370.99 | 1000 |
| rq1c | rescored | 128 | 2 | 0.9817 | 615.71 | 1000 |
| rq1c | rescored | 128 | 4 | 0.9817 | 755.78 | 1000 |

## 4. Filtered Metadata Search (Real Corpus Tags)
| Config | Mode | Field | Value | Selectivity | ef | R@10 | Avg Returned | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | none | sources | PubMedCentral | 0.4931 | 64 | 0.9885 | 10.0 | 2.612 | 5.905 | 8.338 |
| baseline | none | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9925 | 10.0 | 10.931 | 12.915 | 16.506 |
| baseline | none | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9956 | 10.0 | 2.311 | 2.929 | 3.207 |
| rq8 | raw | sources | PubMedCentral | 0.4931 | 64 | 0.9807 | 10.0 | 2.317 | 4.998 | 6.764 |
| rq8 | raw | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9857 | 10.0 | 7.369 | 9.193 | 10.421 |
| rq8 | raw | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9889 | 10.0 | 2.294 | 2.847 | 3.067 |
| rq8 | rescored | sources | PubMedCentral | 0.4931 | 64 | 0.9886 | 10.0 | 2.555 | 5.165 | 7.026 |
| rq8 | rescored | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9925 | 10.0 | 7.778 | 9.723 | 11.062 |
| rq8 | rescored | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9956 | 10.0 | 2.659 | 3.243 | 3.443 |
| rq4c | raw | sources | PubMedCentral | 0.4931 | 64 | 0.9396 | 10.0 | 2.236 | 4.799 | 6.654 |
| rq4c | raw | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9418 | 10.0 | 6.827 | 8.068 | 9.706 |
| rq4c | raw | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9507 | 10.0 | 2.244 | 2.788 | 2.998 |
| rq4c | rescored | sources | PubMedCentral | 0.4931 | 64 | 0.9877 | 10.0 | 2.636 | 4.904 | 6.924 |
| rq4c | rescored | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9925 | 10.0 | 7.383 | 9.53 | 10.573 |
| rq4c | rescored | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9956 | 10.0 | 2.701 | 3.292 | 3.597 |
| rq1c | raw | sources | PubMedCentral | 0.4931 | 64 | 0.6415 | 10.0 | 2.332 | 4.84 | 6.863 |
| rq1c | raw | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.6319 | 10.0 | 6.745 | 9.564 | 11.752 |
| rq1c | raw | sources | TaylorAndFrancis | 0.0103 | 64 | 0.7088 | 10.0 | 2.246 | 2.786 | 2.935 |
| rq1c | rescored | sources | PubMedCentral | 0.4931 | 64 | 0.9698 | 10.0 | 2.597 | 5.152 | 6.877 |
| rq1c | rescored | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9769 | 10.0 | 7.141 | 9.341 | 10.911 |
| rq1c | rescored | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9936 | 10.0 | 2.673 | 3.275 | 3.524 |

## 6. Naive Linear Projection to 200k Rows (Upper-Bound Only — Fixed Overhead Inflates Tier 1)
| Config | Measured Idle RAM (MiB) | Naive 200k RAM (GiB) | Naive 200k Disk (GiB) |
| --- | --- | --- | --- |
| baseline | 1938.29 | 1.89 | 1.32 |
| rq8 | 1012.6 | 0.99 | 1.42 |
| rq4c | 826.21 | 0.81 | 1.43 |
| rq1c | 816.18 | 0.8 | 1.35 |
