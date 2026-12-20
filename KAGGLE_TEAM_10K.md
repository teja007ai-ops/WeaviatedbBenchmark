# Team Parity Tier (`10,500` Rows) on Kaggle GPU

Benchmarks the updated **`cs_pes2o_10500.parquet`** dataset (`N = 10,500 > 10,000` default Weaviate `training_limit`) using a **free, open-weight mid-to-high embedding model**:

- **Primary (Nemotron 1B, `2048`-dim — fits Kaggle T4 in `fp16`):** `nvidia/llama-nemotron-embed-1b-v2`
  *(Requires accepting the license on Hugging Face + setting `HF_TOKEN` in Kaggle Secrets if gated, and `--trust-remote-code`.)*
- **Zero-login ungated fallback (`1024`-dim, strong retrieval):** `BAAI/bge-large-en-v1.5` (no `HF_TOKEN`, no `--trust-remote-code`).

---

## Cell 1 — Pull Latest Repo & Install Dependencies
```bash
!git clone https://github.com/teja007ai-ops/WeaviatedbBenchmark.git /kaggle/working/weaviate-bench
%cd /kaggle/working/weaviate-bench
!pip install -q "weaviate-client>=4.25.0" faiss-cpu sentence-transformers pyarrow pandas numpy psutil tqdm
```

## Cell 2 — Download Standalone Weaviate `v1.41.3` Binary
```bash
!curl -sL https://github.com/weaviate/weaviate/releases/download/v1.41.3/weaviate-v1.41.3-linux-amd64.tar.gz -o /tmp/weaviate.tar.gz
!tar -xzf /tmp/weaviate.tar.gz -C /kaggle/working/weaviate-bench weaviate
!chmod +x /kaggle/working/weaviate-bench/weaviate
!mkdir -p /kaggle/working/weaviate_data
!python -c "import torch, weaviate, faiss; print('CUDA:', torch.cuda.is_available(), 'weaviate:', weaviate.__version__)"
```

## Cell 3 — Embed `cs_pes2o_10500.parquet` on GPU & Freeze FAISS GT
*(Option A: Nemotron 1B `2048`-dim — uncomment `login(...)` if gated on HF.)*
```python
# Optional if HF repo is gated:
# from huggingface_hub import login
# from kaggle_secrets import UserSecretsClient
# login(token=UserSecretsClient().get_secret("HF_TOKEN"))
```
```bash
!python -u src/01_audit_and_prepare.py \
  --input cs_pes2o_10500.parquet \
  --out-dir data/team_10k_nemotron \
  --model nvidia/llama-nemotron-embed-1b-v2 \
  --trust-remote-code \
  --max-seq-length 512 \
  --num-queries 500 \
  --targets 0.50 0.10 0.01 \
  --min-filter-count 50 \
  --device cuda \
  --batch-size 16
```
*(Option B — ungated fallback if Nemotron requires a token you haven't added:)*
```bash
!python -u src/01_audit_and_prepare.py \
  --input cs_pes2o_10500.parquet \
  --out-dir data/team_10k_bge_large \
  --model BAAI/bge-large-en-v1.5 \
  --max-seq-length 512 \
  --num-queries 500 \
  --targets 0.50 0.10 0.01 \
  --min-filter-count 50 \
  --device cuda \
  --batch-size 64
```

## Cell 4 — Run All 4 Weaviate Configs Cleanly (Live Unbuffered Output!)
*(Set `DATA_DIR` / `RUN_NAME` to match whichever option you ran in Cell 3.)*
```bash
%%bash
set -euo pipefail
cd /kaggle/working/weaviate-bench

DATA_DIR="data/team_10k_nemotron"     # or "data/team_10k_bge_large"
RUN_NAME="team_10k_nemotron"          # or "team_10k_bge_large"

rm -f "results/${RUN_NAME}_benchmark.csv" "results/${RUN_NAME}_"*"_latencies.csv"

for cfg in baseline rq8 rq4c rq1c; do
  echo "=== Starting ${cfg} ==="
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
  nohup ./weaviate --host 127.0.0.1 --port 8080 --scheme http > "/tmp/weaviate_${cfg}.log" 2>&1 &
  WPID=$!

  for i in $(seq 1 60); do
    curl -sf http://127.0.0.1:8080/v1/.well-known/ready >/dev/null && break
    sleep 1
    if [ "$i" -eq 60 ]; then
      echo "READY TIMEOUT for ${cfg}:"
      tail -n 30 "/tmp/weaviate_${cfg}.log"
      exit 1
    fi
  done
  echo "=== ${cfg} ready (PID=${WPID}) ==="

  python -u src/03_run_benchmark.py \
    --data-dir "$DATA_DIR" \
    --config "$cfg" \
    --train-limit 10000 \
    --runtime binary \
    --weaviate-pid "$WPID" \
    --weaviate-data-dir /kaggle/working/weaviate_data \
    --threads 1 2 4 \
    --ef-values 32 64 128 \
    --warmup-queries 300 \
    --min-qps-queries 500 \
    --ready-timeout-sec 300 \
    --run-name "$RUN_NAME"

  kill "$WPID" 2>/dev/null || true
  wait "$WPID" 2>/dev/null || true
  sleep 2
done

python -u src/04_analyze.py \
  --csv "results/${RUN_NAME}_benchmark.csv" \
  --data-dir "$DATA_DIR" \
  --out "results/${RUN_NAME}_report.md"
```
*(Estimated runtime: **~2–4 minutes total** on Kaggle for all 4 configs!)*
