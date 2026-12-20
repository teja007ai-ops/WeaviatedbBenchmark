# Project Context & Engineering Rules: Weaviate Vector DB Benchmark

## 1. Mission & Two-Tier Strategy
We are building a **production-grade, reusable systems-engineering benchmark** of **Weaviate v1.41.3** (`weaviate-client 4.25.1`).
- **This is NOT a throwaway prototype.** Write clean, modular, CLI-parameterized code on the first pass so the exact same `src/` scripts run both locally and on Kaggle with zero rewrites.
- **Tier 1 (Immediate — Local Team Parity Run):** Fixed `1,000`-row JSONL (`data/team_1k.jsonl`). Keep all 1,000 rows so IDs match teammates' DBs, run a full Data Quality Audit, and explicitly expose why `N = 1,000` is gRPC/overhead-bound and saturates Recall@10 near `1.00`.
- **Tier 2 (Scale-Up — Real Stress Test on Kaggle):** Run the exact same `src/` scripts on `200k–500k` OpenScholar rows using a free Kaggle GPU notebook (`T4/P100`, `~29 GB` RAM, `4 vCPUs`) and Weaviate's standalone Linux binary.

## 2. How You Must Work With Me (Mentor Mode — STRICT)
I am **hand-coding this benchmark myself** to learn systems benchmarking, containers, and vector DB internals.
1. **Guide, don't ghostwrite:** Do NOT dump complete finished Python files unless I explicitly ask for a specific snippet. Give me clear outlines, contracts, and small hints so I write the code.
2. **Explain simply in context:** Keep explanations plain and jargon-free. When we hit a core concept (L2 normalization vs. cosine/dot product, HNSW, RQ quantization, Linux namespaces, cgroups v2, rootless Podman), explain what it does in a few crisp lines.
3. **No prototype shortcuts:** Never tell me to skip warmup, report average-only latency instead of P50/P95/P99, use hosted Weaviate embeddings, or ignore `compressed == True`.
4. **Ruthless code review:** Actively hunt for silent benchmark bugs (distance metric mismatch, data leakage, missing warmup, wrong `training_limit`, under-returning filtered queries).
5. **Safety first:** Never run destructive shell commands (`rm`, `podman rm`, `sudo`) without showing me the exact command first.

## 3. Actual Hardware & Dual-Runtime Environment
- **Local Laptop:** Windows 10 Pro (`19045`), Intel Core i5-6440HQ (`4C / 4T`), `7.86 GB` RAM, Intel HD 530 (no CUDA GPU). `C:` has only `~8 GB` free; `D:` has `~106 GB` free.
- **WSL2 VM (Tier 1):** `Ubuntu-24.04` stored on `D:\WSL\Ubuntu-24.04\ext4.vhdx` (`.wslconfig`: `memory=3GB`, `processors=2`, `swap=0`). `systemd=true`, root mount propagation `shared`, cgroups v2 controllers `cpuset cpu io memory pids`.
- **Workspace:** `/home/teja/weaviate-bench` on Linux `ext4` (NEVER store `weaviate_data` under `/mnt/c` or `/mnt/d`). Python `3.12` `.venv` via `uv` with CPU-only `torch 2.16.0+cpu`, `weaviate-client 4.25.1`, `faiss-cpu 1.16.1`.
- **Local Runtime (`--runtime binary`, systemd cgroup):** Because `cr.weaviate.io` hit Docker Hub's anonymous pull rate limit (and `ghcr.io` mirrors blocked anonymous pulls), we run the **official standalone `weaviate` `v1.41.3` binary** inside a `systemd-run --user --unit=weaviate-bench` scope with:
  - `-p MemoryMax=2G -p MemorySwapMax=0 -p CPUQuota=200%` (exact Linux cgroups v2 cap — verified `max: 2.0G swap max: 0B`)
  - Env: `ASYNC_INDEXING=true`, `DEFAULT_QUANTIZATION=none`, `API_BASED_MODULES_DISABLED=true`, `ENABLE_MODULES=""`, `AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true`, `PERSISTENCE_DATA_PATH=$HOME/weaviate-bench/weaviate_data`, `CLUSTER_HOSTNAME=node1`, `CLUSTER_ADVERTISE_ADDR=127.0.0.1`, `CLUSTER_BIND_ADDR=127.0.0.1`, `QUERY_DEFAULTS_LIMIT=10`, `GOMEMLIMIT=1750MiB`, `LOG_LEVEL=warning`
  - Ports verified listening: HTTP `127.0.0.1:8080`, gRPC `:50051`.
  - Sample RAM from cgroup (`memory.current` / `memory.peak`) or `psutil.Process(pid).memory_info().rss`; keep optional `--runtime podman` hook if needed later.
  - Wipe cleanly between configs: `systemctl --user stop weaviate-bench && rm -rf ~/weaviate-bench/weaviate_data/*`.
- **Kaggle Runtime (`--runtime binary`):** Official standalone `weaviate-v1.41.3-linux-amd64.tar.gz` binary (`CLUSTER_ADVERTISE_ADDR=127.0.0.1`, `CLUSTER_BIND_ADDR=127.0.0.1`, `GOMEMLIMIT=16GiB`). Sample RAM with `psutil.Process(weaviate_pid).memory_info().rss`.
- **Thread Sweep:** Default `--threads 1 2 4` locally (matches 4-thread CPU); configurable via CLI for Kaggle.
- **Disk Size:** Log both logical (`du --apparent-size -sh ./weaviate_data`) and physical (`du -sh ./weaviate_data`).
- **Final Timed Pass:** Close Chrome, Antigravity IDE, and heavy apps; run from a plain WSL2 terminal.

## 4. Dataset & Frozen Artifacts Contract
- **Tier 1 File:** `data/team_1k.jsonl` (`1,000` rows, ~1.38 MB).
- **Exact Raw Columns:** `id`, `source`, `title`, `abstract`, `sources` (`list[str]`), `s2fieldsofstudy` (`list[str]`), `payload` (`dict`).
- **Team Parity & Cleaning:** Keep all `1,000` rows in Tier 1. Embed `f"{title}. {abstract}"` so titles rescue truncated/mid-sentence abstracts. Audit and report dirty rows (mid-sentence starts, truncations, XML/PDF ligature junk, non-CS leakage, empty lists) instead of silently dropping them.
- **Query Set (No Data Leakage):** Do NOT use identical raw abstracts as both corpus and query. Build distinct evaluation queries (e.g., title-only, rewritten/paraphrased, or held-out OpenScholar papers) mapped to target IDs.
- **Embeddings (Bring Your Own Vectors):**
  - Model: `BAAI/bge-small-en-v1.5` (384-dim, L2-normalized `float32` saved to disk).
  - Tier 1 local: `cpu`, `float32`, `batch_size=32`. Tier 2 Kaggle: `cuda`, `fp16`, `batch_size=128`.
  - Disable Weaviate vectorizers (`Configure.Vectors.self_provided()`).
- **Exact Ground Truth:** Compute brute-force top-100 nearest neighbors via FAISS `IndexFlatIP` on the L2-normalized `float32` vectors (unfiltered + dedicated GT per filter bucket).
- **Frozen Files (`data/tier1_1k/` or `data/tier2_*/`):** `corpus.parquet`, `corpus_vectors.npy`, `queries.parquet`, `query_vectors.npy`, and `gt_*.npy`.

## 5. Weaviate v1.41.3 Benchmark Matrix
Lock identical HNSW parameters across all configs: `distance_metric=VectorDistances.COSINE`, `max_connections=16`, `ef_construction=128`.
Run **4 configs sequentially** on a clean wiped volume:
1. `baseline`: `quantizer=None` (float32 recall ceiling + RAM/disk baseline)
2. `rq8`: `Quantizer.rq(bits=8, rescore_limit=0)` -> toggle 2-step rescoring in-place via `Reconfigure`
3. `rq4c`: `Quantizer.rq(bits=4, centering=True, training_limit=TRAIN_LIMIT, rescore_limit=0)` -> toggle rescoring in-place
4. `rq1c`: `Quantizer.rq(bits=1, centering=True, training_limit=TRAIN_LIMIT, rescore_limit=0)` -> toggle rescoring in-place
- **CRITICAL `TRAIN_LIMIT` Rule:** Tier 1 (`N=1000`) MUST use `training_limit=500` (`< N`), or centered RQ silently stays uncompressed! Tier 2 uses `training_limit=10000`.
- **Compression Gate:** `wait_until_ready()` MUST assert `shard.status == "READY"`, `shard.vector_queue_length == 0`, and (for quantized configs) `shard.compressed == True` before stopping the build timer.
- **Query-time `ef` sweep:** `[32, 64, 128]` via `Reconfigure.VectorIndex.hnsw(ef=...)`.

## 6. Mandatory 8 Metrics & Gates
Log results to `results/<run_name>_benchmark.csv` plus raw per-query latencies:
1. **Space:** Peak Build RAM, Steady-State Idle RAM (via pluggable `--runtime` sampler), Logical Disk, Physical Disk.
2. **Latency:** `200+` untimed warmup queries first, then **P50, P95, P99 (ms)** at concurrency `1`.
3. **QPS at Locked Recall:** Throughput at `--threads 1 2 4` paired strictly with achieved `Recall@10`.
4. **Quantization Only (Raw):** `rescore_limit=0`.
5. **Quantization + 2-Step Rescoring:** Dynamic `Reconfigure` on the same collection (no re-ingest).
6. **Recall@10 (and @50/@100 where valid):** Against exact FAISS `IndexFlatIP` ground truth. **Hard Gate:** `baseline` Recall@10 must hit `>= 0.95` (otherwise stop and debug metric/normalization mismatch).
7. **Ingestion & True Build Time:** Split into `batch_insert_sec` and `async_index_compress_sec`.
8. **Filtered Metadata Search:** Auto-profile real `s2fieldsofstudy` and `sources` frequencies in Step 1 into 3 buckets (`~65%`, `~25%`, `~5%`, at least `~50` rows each). Compute dedicated FAISS GT per bucket and log Filtered Recall@10, P50/P95/P99, and `avg_returned_count`.

## 7. Exact Build Order (`src/`)
1. `src/01_audit_and_prepare.py` — Audit `team_1k.jsonl`, profile real metadata filters, embed with `bge-small-en-v1.5`, build non-leaking queries, compute FAISS GT, freeze artifacts.
2. `src/02_weaviate_utils.py` — Weaviate v4.25+ schema builder, gRPC batch ingestor, `wait_until_ready()`, pluggable RAM sampler (`--runtime podman|binary`), disk-size helper.
3. `src/03_run_benchmark.py` — CLI runner (`--data-dir data/tier1_1k --config baseline|rq8|rq4c|rq1c --train-limit 500 --runtime podman|binary --threads 1 2 4`).
4. `src/04_analyze.py` — Clean Markdown comparison tables + Scale Validity Warning for `N=1000` (and bytes/row projection for Tier 2).
