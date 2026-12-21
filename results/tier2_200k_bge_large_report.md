# Weaviate v1.41.3 Benchmark Report — `tier2_200k_bge_large_benchmark`

- **Corpus:** `200,000` rows · `1024`-dim L2-normalized `float32` (`781.25 MiB` raw vectors)
- **Queries:** `1000` (`held_out`, seed `42`)
- **Encoder:** `BAAI/bge-large-en-v1.5` (`cuda`, `float16`)

## 1. Ingestion, Build Time & Space
| Config | Compressed | Insert (s) | Async/Compress (s) | Peak RAM (MiB) | Idle RAM (MiB) | Logical Disk (MiB) | Physical Disk (MiB) | RAM B/row | Disk B/row |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | False | 232.7355 | 2.6361 | 2678.82 | 2986.13 | 1837.857 | 1837.857 | 15656 | 9636 |
| rq8 | True | 218.8788 | 1.5613 | 1651.34 | 1264.84 | 2104.71 | 2104.71 | 6631 | 11035 |
| rq4c | True | 222.1088 | 0.2658 | 1634.15 | 1191.2 | 1927.256 | 1927.256 | 6245 | 10104 |
| rq1c | True | 214.2732 | 0.5531 | 1478.42 | 1007.41 | 1930.664 | 1930.664 | 5282 | 10122 |

## 2. Unfiltered Latency (c=1) & Recall (Raw vs. 2-Step Rescore)
| Config | Mode | ef | Rescore Limit | Factor | R@10 | R@50 | R@100 | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | none | 32 | 0 | 0.0 | 0.9602 | 0.9787 | 0.9579 | 1.982 | 2.414 | 2.671 |
| baseline | none | 64 | 0 | 0.0 | 0.9846 | 0.9787 | 0.9579 | 2.413 | 2.973 | 3.267 |
| baseline | none | 128 | 0 | 0.0 | 0.9924 | 0.9851 | 0.9715 | 2.958 | 3.861 | 4.095 |
| rq8 | raw | 32 | 0 | 0.0 | 0.9603 | 0.9763 | 0.9571 | 1.957 | 2.267 | 2.431 |
| rq8 | raw | 64 | 0 | 0.0 | 0.9803 | 0.9763 | 0.9571 | 2.237 | 2.66 | 2.842 |
| rq8 | raw | 128 | 0 | 0.0 | 0.9875 | 0.9825 | 0.9702 | 2.679 | 3.441 | 3.886 |
| rq8 | rescored | 32 | 50 | 2.0 | 0.9631 | 0.9787 | 0.9571 | 2.186 | 2.53 | 2.773 |
| rq8 | rescored | 64 | 50 | 2.0 | 0.9844 | 0.9787 | 0.9571 | 2.537 | 2.976 | 3.202 |
| rq8 | rescored | 128 | 50 | 2.0 | 0.9922 | 0.9851 | 0.9717 | 3.088 | 3.85 | 4.269 |
| rq4c | raw | 32 | 0 | 0.0 | 0.9365 | 0.9569 | 0.9449 | 1.931 | 2.43 | 3.036 |
| rq4c | raw | 64 | 0 | 0.0 | 0.9563 | 0.9569 | 0.9449 | 2.157 | 2.67 | 2.938 |
| rq4c | raw | 128 | 0 | 0.0 | 0.9608 | 0.9611 | 0.9547 | 2.567 | 3.289 | 3.57 |
| rq4c | rescored | 32 | 50 | 4.0 | 0.9608 | 0.9793 | 0.9449 | 2.181 | 2.496 | 2.718 |
| rq4c | rescored | 64 | 50 | 4.0 | 0.985 | 0.9793 | 0.9449 | 2.516 | 2.987 | 3.42 |
| rq4c | rescored | 128 | 50 | 4.0 | 0.9919 | 0.9852 | 0.9719 | 2.89 | 3.636 | 3.95 |
| rq1c | raw | 32 | 0 | 0.0 | 0.755 | 0.7864 | 0.7867 | 1.954 | 2.287 | 2.51 |
| rq1c | raw | 64 | 0 | 0.0 | 0.7644 | 0.7864 | 0.7867 | 2.193 | 2.612 | 2.76 |
| rq1c | raw | 128 | 0 | 0.0 | 0.7682 | 0.7878 | 0.7899 | 2.559 | 3.282 | 3.754 |
| rq1c | rescored | 32 | 100 | 10.0 | 0.9427 | 0.9493 | 0.7867 | 2.213 | 2.578 | 2.971 |
| rq1c | rescored | 64 | 100 | 10.0 | 0.9789 | 0.9493 | 0.7867 | 2.511 | 2.998 | 3.274 |
| rq1c | rescored | 128 | 100 | 10.0 | 0.9909 | 0.9709 | 0.8725 | 3.019 | 3.898 | 4.439 |

## 3. Throughput (QPS Paired Strictly With Recall@10)
| Config | Mode | ef | Threads | R@10 | QPS | Queries Timed |
| --- | --- | --- | --- | --- | --- | --- |
| baseline | none | 32 | 1 | 0.9602 | 490.85 | 1000 |
| baseline | none | 32 | 2 | 0.9602 | 828.24 | 1000 |
| baseline | none | 32 | 4 | 0.9602 | 951.38 | 1000 |
| baseline | none | 64 | 1 | 0.9846 | 416.0 | 1000 |
| baseline | none | 64 | 2 | 0.9846 | 716.82 | 1000 |
| baseline | none | 64 | 4 | 0.9846 | 852.89 | 1000 |
| baseline | none | 128 | 1 | 0.9924 | 321.47 | 1000 |
| baseline | none | 128 | 2 | 0.9924 | 591.53 | 1000 |
| baseline | none | 128 | 4 | 0.9924 | 779.55 | 1000 |
| rq8 | raw | 32 | 1 | 0.9603 | 497.15 | 1000 |
| rq8 | raw | 32 | 2 | 0.9603 | 827.56 | 1000 |
| rq8 | raw | 32 | 4 | 0.9603 | 918.04 | 1000 |
| rq8 | raw | 64 | 1 | 0.9803 | 437.09 | 1000 |
| rq8 | raw | 64 | 2 | 0.9803 | 746.29 | 1000 |
| rq8 | raw | 64 | 4 | 0.9803 | 891.32 | 1000 |
| rq8 | raw | 128 | 1 | 0.9875 | 351.2 | 1000 |
| rq8 | raw | 128 | 2 | 0.9875 | 639.25 | 1000 |
| rq8 | raw | 128 | 4 | 0.9875 | 839.58 | 1000 |
| rq8 | rescored | 32 | 1 | 0.9631 | 436.46 | 1000 |
| rq8 | rescored | 32 | 2 | 0.9631 | 734.69 | 1000 |
| rq8 | rescored | 32 | 4 | 0.9631 | 813.4 | 1000 |
| rq8 | rescored | 64 | 1 | 0.9844 | 381.28 | 1000 |
| rq8 | rescored | 64 | 2 | 0.9844 | 640.69 | 1000 |
| rq8 | rescored | 64 | 4 | 0.9844 | 776.08 | 1000 |
| rq8 | rescored | 128 | 1 | 0.9922 | 311.42 | 1000 |
| rq8 | rescored | 128 | 2 | 0.9922 | 563.54 | 1000 |
| rq8 | rescored | 128 | 4 | 0.9922 | 705.26 | 1000 |
| rq4c | raw | 32 | 1 | 0.9365 | 492.92 | 1000 |
| rq4c | raw | 32 | 2 | 0.9365 | 868.16 | 1000 |
| rq4c | raw | 32 | 4 | 0.9365 | 899.36 | 1000 |
| rq4c | raw | 64 | 1 | 0.9563 | 467.22 | 1000 |
| rq4c | raw | 64 | 2 | 0.9563 | 829.82 | 1000 |
| rq4c | raw | 64 | 4 | 0.9563 | 884.84 | 1000 |
| rq4c | raw | 128 | 1 | 0.9608 | 378.79 | 1000 |
| rq4c | raw | 128 | 2 | 0.9608 | 688.03 | 1000 |
| rq4c | raw | 128 | 4 | 0.9608 | 854.9 | 1000 |
| rq4c | rescored | 32 | 1 | 0.9608 | 449.0 | 1000 |
| rq4c | rescored | 32 | 2 | 0.9608 | 724.75 | 1000 |
| rq4c | rescored | 32 | 4 | 0.9608 | 839.86 | 1000 |
| rq4c | rescored | 64 | 1 | 0.985 | 387.97 | 1000 |
| rq4c | rescored | 64 | 2 | 0.985 | 626.24 | 1000 |
| rq4c | rescored | 64 | 4 | 0.985 | 770.74 | 1000 |
| rq4c | rescored | 128 | 1 | 0.9919 | 333.75 | 1000 |
| rq4c | rescored | 128 | 2 | 0.9919 | 577.27 | 1000 |
| rq4c | rescored | 128 | 4 | 0.9919 | 725.92 | 1000 |
| rq1c | raw | 32 | 1 | 0.755 | 491.26 | 1000 |
| rq1c | raw | 32 | 2 | 0.755 | 873.6 | 1000 |
| rq1c | raw | 32 | 4 | 0.755 | 885.6 | 1000 |
| rq1c | raw | 64 | 1 | 0.7644 | 446.95 | 1000 |
| rq1c | raw | 64 | 2 | 0.7644 | 707.03 | 1000 |
| rq1c | raw | 64 | 4 | 0.7644 | 891.93 | 1000 |
| rq1c | raw | 128 | 1 | 0.7682 | 355.94 | 1000 |
| rq1c | raw | 128 | 2 | 0.7682 | 685.52 | 1000 |
| rq1c | raw | 128 | 4 | 0.7682 | 761.28 | 1000 |
| rq1c | rescored | 32 | 1 | 0.9427 | 442.87 | 1000 |
| rq1c | rescored | 32 | 2 | 0.9427 | 727.62 | 1000 |
| rq1c | rescored | 32 | 4 | 0.9427 | 853.6 | 1000 |
| rq1c | rescored | 64 | 1 | 0.9789 | 388.56 | 1000 |
| rq1c | rescored | 64 | 2 | 0.9789 | 638.52 | 1000 |
| rq1c | rescored | 64 | 4 | 0.9789 | 757.02 | 1000 |
| rq1c | rescored | 128 | 1 | 0.9909 | 318.42 | 1000 |
| rq1c | rescored | 128 | 2 | 0.9909 | 529.95 | 1000 |
| rq1c | rescored | 128 | 4 | 0.9909 | 683.23 | 1000 |

## 4. Filtered Metadata Search (Real Corpus Tags)
| Config | Mode | Field | Value | Selectivity | ef | R@10 | Avg Returned | P50 (ms) | P95 (ms) | P99 (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | none | sources | PubMedCentral | 0.4931 | 64 | 0.99 | 10.0 | 2.932 | 7.434 | 9.655 |
| baseline | none | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9965 | 10.0 | 14.91 | 17.768 | 20.375 |
| baseline | none | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9972 | 10.0 | 2.52 | 3.033 | 3.148 |
| rq8 | raw | sources | PubMedCentral | 0.4931 | 64 | 0.9837 | 10.0 | 2.647 | 6.198 | 8.141 |
| rq8 | raw | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9918 | 10.0 | 12.895 | 14.851 | 16.244 |
| rq8 | raw | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9933 | 10.0 | 2.584 | 3.162 | 3.425 |
| rq8 | rescored | sources | PubMedCentral | 0.4931 | 64 | 0.9893 | 10.0 | 2.969 | 6.648 | 8.346 |
| rq8 | rescored | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9965 | 10.0 | 13.542 | 15.946 | 18.324 |
| rq8 | rescored | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9972 | 10.0 | 2.971 | 3.647 | 3.882 |
| rq4c | raw | sources | PubMedCentral | 0.4931 | 64 | 0.9557 | 10.0 | 2.571 | 5.818 | 8.074 |
| rq4c | raw | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9611 | 10.0 | 9.74 | 12.609 | 15.688 |
| rq4c | raw | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9666 | 10.0 | 2.575 | 3.139 | 3.437 |
| rq4c | rescored | sources | PubMedCentral | 0.4931 | 64 | 0.9895 | 10.0 | 2.968 | 6.019 | 8.149 |
| rq4c | rescored | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9965 | 10.0 | 10.175 | 12.366 | 14.943 |
| rq4c | rescored | sources | TaylorAndFrancis | 0.0103 | 64 | 0.9972 | 10.0 | 2.884 | 3.469 | 3.619 |
| rq1c | raw | sources | PubMedCentral | 0.4931 | 64 | 0.7663 | 10.0 | 2.688 | 6.061 | 8.48 |
| rq1c | raw | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.7513 | 10.0 | 9.359 | 14.609 | 18.812 |
| rq1c | raw | sources | TaylorAndFrancis | 0.0103 | 64 | 0.8 | 10.0 | 2.699 | 3.375 | 3.98 |
| rq1c | rescored | sources | PubMedCentral | 0.4931 | 64 | 0.9866 | 10.0 | 2.901 | 6.25 | 8.059 |
| rq1c | rescored | s2fieldsofstudy | Engineering | 0.1055 | 64 | 0.9959 | 10.0 | 9.486 | 11.341 | 13.005 |
| rq1c | rescored | sources | TaylorAndFrancis | 0.0103 | 64 | 0.997 | 10.0 | 3.001 | 3.749 | 4.34 |

## 6. Naive Linear Projection to 57M Rows (Rough Single-Point RSS Projection — Sensitive to Go GC & Fixed Overhead)
| Config | Measured Idle RAM (MiB) | Naive 57M RAM (GiB) | Naive 57M Disk (GiB) |
| --- | --- | --- | --- |
| baseline | 2986.13 | 831.1 | 511.51 |
| rq8 | 1264.84 | 352.03 | 585.78 |
| rq4c | 1191.2 | 331.54 | 536.39 |
| rq1c | 1007.41 | 280.38 | 537.34 |
