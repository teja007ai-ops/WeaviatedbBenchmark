# Tier 2 Stress Test on Kaggle GPU (200k–500k Rows)

Run the **exact same `src/` scripts** on a free Kaggle GPU notebook (**Accelerator: GPU T4 x2 or P100**, **Internet: ON**, ~29 GB System RAM, 4 vCPUs).

---

## Cell 1 — Clone Repo & Install Dependencies
```bash
!git clone <YOUR_GITHUB_REPO_URL> /kaggle/working/weaviate-bench
%cd /kaggle/working/weaviate-bench
!pip install -q "weaviate-client>=4.25.0" faiss-cpu sentence-transformers datasets pyarrow pandas numpy psutil tqdm
```

## Cell 2 — Download Standalone Weaviate `v1.41.3` Binary
```bash
!curl -sL https://github.com/weaviate/weaviate/releases/download/v1.41.3/weaviate-v1.41.3-linux-amd64.tar.gz -o /tmp/weaviate.tar.gz
!tar -xzf /tmp/weaviate.tar.gz -C /kaggle/working/weaviate-bench weaviate
!chmod +x /kaggle/working/weaviate-bench/weaviate
!mkdir -p /kaggle/working/weaviate_data
!python -c "import torch, weaviate, faiss; print('CUDA:', torch.cuda.is_available(), 'weaviate:', weaviate.__version__)"
```

## Cell 3 — Stream `200,000` Real Rows + `1,000` Disjoint Held-Out Queries
*(Uses `common-pile/peS2o_filtered`: real titles, abstracts, `s2fieldsofstudy`, `pdf_src`, `oa_status`, `oa_license` — zero API keys.)*
```bash
!python src/00_fetch_tier2.py \
  --dataset pes2o_filtered \
  --num-rows 200000 \
  --heldout-queries 1000 \
  --require-fos \
  --out data/tier2_200k.jsonl \
  --queries-out data/tier2_queries.jsonl
```

## Cell 4 — Embed on GPU (`fp16`, `batch_size=128`) & Freeze Exact FAISS GT
```bash
!python src/01_audit_and_prepare.py \
  --input data/tier2_200k.jsonl \
  --queries-input data/tier2_queries.jsonl \
  --out-dir data/tier2_200k \
  --num-queries 1000 \
  --targets 0.50 0.10 0.01 \
  --min-filter-count 500 \
  --device cuda \
  --batch-size 128
```

## Cell 5 — Run All 4 Weaviate Configs Cleanly (Wipe Between Configs)
```bash
%%bash
set -euo pipefail
cd /kaggle/working/weaviate-bench
rm -f results/tier2_200k_benchmark.csv results/tier2_200k_*_latencies.csv

for cfg in baseline rq8 rq4c rq1c; do
  rm -rf /kaggle/working/weaviate_data/*

  ASYNC_INDEXING=true \
  DEFAULT_QUANTIZATION=none \
  API_BASED_MODULES_DISABLED=true \
  ENABLE_MODULES="" \
  AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED=true \
  PERSISTENCE_DATA_PATH=/kaggle/working/weaviate_data \
  CLUSTER_HOSTNAME=node1 \
  CLUSTER_ADVERTISE_ADDR=127.0.0.1 \
  CLUSTER_BIND_ADDR=127.0.0.1 \
  QUERY_DEFAULTS_LIMIT=10 \
  GOMEMLIMIT=16GiB \
  LOG_LEVEL=warning \
  nohup ./weaviate --host 127.0.0.1 --port 8080 --scheme http > /tmp/weaviate_${cfg}.log 2>&1 &
  WPID=$!

  until curl -sf http://127.0.0.1:8080/v1/.well-known/ready >/dev/null; do sleep 1; done

  python src/03_run_benchmark.py \
    --data-dir data/tier2_200k \
    --config "$cfg" \
    --train-limit 10000 \
    --runtime binary \
    --weaviate-pid "$WPID" \
    --weaviate-data-dir /kaggle/working/weaviate_data \
    --threads 1 2 4 \
    --ef-values 32 64 128 \
    --warmup-queries 300 \
    --min-qps-queries 1000 \
    --ready-timeout-sec 900 \
    --run-name tier2_200k

  kill "$WPID" 2>/dev/null || true
  wait "$WPID" 2>/dev/null || true
  sleep 2
done

python src/04_analyze.py \
  --csv results/tier2_200k_benchmark.csv \
  --data-dir data/tier2_200k \
  --out results/tier2_200k_report.md
```

Download `results/tier2_200k_benchmark.csv` and `results/tier2_200k_report.md` from Kaggle's Output panel to compare against your local Tier 1 report!
