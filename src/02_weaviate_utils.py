"""Weaviate v1.41.3 harness helpers: schema setup, gRPC ingestion, compression gating, RAM/disk probes."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import threading
import time
from typing import Any

import numpy as np
import pandas as pd
import psutil
import weaviate
from weaviate.classes.config import (
    Configure,
    DataType,
    Property,
    Reconfigure,
    Tokenization,
    VectorDistances,
)
from weaviate.classes.init import AdditionalConfig, Timeout
from weaviate.util import generate_uuid5

# Locked HNSW graph parameters shared across every config for fair apples-to-apples comparison.
HNSW_MAX_CONNECTIONS = 16
HNSW_EF_CONSTRUCTION = 128
HNSW_DEFAULT_EF = 64

VALID_CONFIGS = ("baseline", "rq8", "rq4c", "rq1c")

# Dynamic 2-step rescoring presets applied in-place after raw (rescore_limit=0) measurements.
RESCORE_PRESETS: dict[str, dict[str, float | int]] = {
    "rq8": {"rescore_limit": 50, "rescore_factor": 2.0},
    "rq4c": {"rescore_limit": 50, "rescore_factor": 4.0},
    "rq1c": {"rescore_limit": 100, "rescore_factor": 10.0},
}


def connect_weaviate(host: str = "127.0.0.1", http_port: int = 8080, grpc_port: int = 50051) -> weaviate.WeaviateClient:
    """Connect to a local or standalone Weaviate instance and fail fast if it is not ready."""
    timeout = AdditionalConfig(timeout=Timeout(init=15, query=60, insert=180))
    if host in ("127.0.0.1", "localhost"):
        client = weaviate.connect_to_local(
            host=host, port=http_port, grpc_port=grpc_port, additional_config=timeout
        )
    else:
        client = weaviate.connect_to_custom(
            http_host=host,
            http_port=http_port,
            http_secure=False,
            grpc_host=host,
            grpc_port=grpc_port,
            grpc_secure=False,
            additional_config=timeout,
        )
    if not client.is_ready():
        client.close()
        raise RuntimeError(f"Weaviate at {host}:{http_port} is not ready.")
    return client


def _get_systemd_unit_info(unit: str) -> tuple[int | None, Path | None]:
    """Return (main_pid, cgroup_dir) for a user systemd unit, or (None, None) if unavailable."""
    try:
        pid_out = subprocess.check_output(
            ["systemctl", "--user", "show", unit, "-p", "MainPID", "--value"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        cg_out = subprocess.check_output(
            ["systemctl", "--user", "show", unit, "-p", "ControlGroup", "--value"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        pid = int(pid_out) if pid_out.isdigit() and int(pid_out) > 0 else None
        cg_dir = Path("/sys/fs/cgroup") / cg_out.lstrip("/") if cg_out else None
        return pid, cg_dir if (cg_dir and cg_dir.is_dir()) else None
    except (OSError, subprocess.SubprocessError):
        return None, None


def _find_weaviate_pid() -> int | None:
    """Locate a standalone weaviate binary PID for non-systemd environments (e.g., Kaggle)."""
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        try:
            name = (proc.info.get("name") or "").lower()
            cmdline = " ".join(proc.info.get("cmdline") or []).lower()
            if name == "weaviate" or "/weaviate " in cmdline or cmdline.endswith("/weaviate"):
                return int(proc.info["pid"])
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    return None


def _parse_size_to_mb(text: str) -> float:
    """Convert podman stats size tokens like '142.3MiB' or '1.2GiB' into MiB."""
    s = text.strip().upper()
    units = [("GIB", 1024.0), ("GB", 1000.0), ("MIB", 1.0), ("MB", 1000.0 / 1024.0), ("KIB", 1.0 / 1024.0), ("B", 1.0 / (1024.0 * 1024.0))]
    for suffix, factor in units:
        if s.endswith(suffix):
            return float(s[: -len(suffix)].strip()) * factor
    return 0.0


def sample_ram_mb(
    runtime: str = "binary",
    unit: str = "weaviate-bench",
    pid: int | None = None,
) -> dict[str, Any]:
    """Read Weaviate memory usage in MiB using the configured runtime backend.

    Prefers Linux cgroups v2 (`memory.current` / `memory.peak`) for local systemd runs,
    falling back to `psutil` RSS for standalone Kaggle binaries or `podman stats`.
    """
    mib = 1024.0 * 1024.0

    if runtime == "podman":
        raw = subprocess.check_output(
            ["podman", "stats", "--no-stream", "--format", "json", unit],
            text=True,
        )
        entries = json.loads(raw)
        entry = entries[0] if isinstance(entries, list) else entries
        mem_used = str(entry.get("mem_usage", "0B")).split("/")[0].strip()
        cur_mb = _parse_size_to_mb(mem_used)
        return {"current_mb": round(cur_mb, 2), "peak_mb": round(cur_mb, 2), "source": "podman_stats"}

    if runtime != "binary":
        raise ValueError(f"Unknown runtime '{runtime}'. Expected 'binary' or 'podman'.")

    # Local WSL2 systemd cgroup v2 path gives exact kernel-tracked current & peak RAM.
    if pid is None:
        unit_pid, cg_dir = _get_systemd_unit_info(unit)
        if cg_dir is not None and (cg_dir / "memory.current").is_file():
            cur_bytes = int((cg_dir / "memory.current").read_text(encoding="utf-8").strip())
            peak_file = cg_dir / "memory.peak"
            peak_bytes = int(peak_file.read_text(encoding="utf-8").strip()) if peak_file.is_file() else cur_bytes
            return {
                "current_mb": round(cur_bytes / mib, 2),
                "peak_mb": round(peak_bytes / mib, 2),
                "source": "cgroup_v2",
            }
        pid = unit_pid or _find_weaviate_pid()

    if pid is None:
        raise RuntimeError("Could not locate Weaviate process/cgroup for RAM sampling.")

    rss_mb = psutil.Process(pid).memory_info().rss / mib
    return {"current_mb": round(rss_mb, 2), "peak_mb": round(rss_mb, 2), "source": f"psutil_pid_{pid}"}


class RamMonitor:
    """Background sampler tracking Peak Build RAM during ingestion and async compression."""

    def __init__(self, runtime: str, unit: str, pid: int | None = None, interval_sec: float = 0.25) -> None:
        self.runtime = runtime
        self.unit = unit
        self.pid = pid
        self.interval_sec = interval_sec
        self.peak_mb = 0.0
        self.last_mb = 0.0
        self.source = ""
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _record_once(self) -> None:
        sample = sample_ram_mb(runtime=self.runtime, unit=self.unit, pid=self.pid)
        self.source = sample["source"]
        self.last_mb = sample["current_mb"]
        self.peak_mb = max(self.peak_mb, sample["current_mb"], sample["peak_mb"])

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._record_once()
            except Exception:
                pass  # Transient read errors must not crash the benchmark timer thread.
            self._stop.wait(self.interval_sec)

    def __enter__(self) -> "RamMonitor":
        self._record_once()
        self._thread.start()
        return self

    def __exit__(self, *_: Any) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self._record_once()


def measure_disk_mb(data_dir: Path | str) -> dict[str, float]:
    """Return both logical (apparent) and physical (allocated) disk usage of weaviate_data in MiB."""
    path = Path(data_dir)
    if not path.exists():
        return {"logical_mb": 0.0, "physical_mb": 0.0}

    mib = 1024.0 * 1024.0
    logical_bytes = int(subprocess.check_output(["du", "--apparent-size", "-sb", str(path)], text=True).split()[0])
    physical_bytes = int(subprocess.check_output(["du", "-sb", str(path)], text=True).split()[0])
    return {
        "logical_mb": round(logical_bytes / mib, 3),
        "physical_mb": round(physical_bytes / mib, 3),
    }


def _build_quantizer(config_name: str, train_limit: int) -> Any:
    """Return a Weaviate RQ quantizer configured RAW (rescore_limit=0) or None for baseline."""
    if config_name == "baseline":
        return None
    if config_name == "rq8":
        return Configure.VectorIndex.Quantizer.rq(bits=8, rescore_limit=0)
    if config_name == "rq4c":
        return Configure.VectorIndex.Quantizer.rq(
            bits=4, centering=True, training_limit=train_limit, rescore_limit=0
        )
    if config_name == "rq1c":
        return Configure.VectorIndex.Quantizer.rq(
            bits=1, centering=True, training_limit=train_limit, rescore_limit=0
        )
    raise ValueError(f"Unknown config '{config_name}'. Expected one of {VALID_CONFIGS}.")


def create_collection(
    client: weaviate.WeaviateClient,
    name: str,
    config_name: str,
    train_limit: int,
    corpus_size: int,
) -> Any:
    """Create a fresh benchmark collection with self-provided vectors and locked HNSW params.

    Fails loudly if `train_limit >= corpus_size` for centered RQ configs, because Weaviate
    otherwise silently skips training and leaves the index uncompressed.
    """
    if config_name in ("rq4c", "rq1c") and not (1 <= train_limit < corpus_size):
        raise ValueError(
            f"training_limit={train_limit} must be in [1, {corpus_size - 1}] for '{config_name}', "
            "or centered RQ stays uncompressed."
        )

    if client.collections.exists(name):
        client.collections.delete(name)

    # FIELD tokenization keeps multi-word tags (e.g. "Computer Science") intact for exact filtering.
    return client.collections.create(
        name=name,
        properties=[
            Property(name="row_idx", data_type=DataType.INT),
            Property(name="doc_id", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="source", data_type=DataType.TEXT, tokenization=Tokenization.FIELD),
            Property(name="title", data_type=DataType.TEXT),
            Property(name="abstract", data_type=DataType.TEXT),
            Property(name="sources", data_type=DataType.TEXT_ARRAY, tokenization=Tokenization.FIELD),
            Property(name="s2fieldsofstudy", data_type=DataType.TEXT_ARRAY, tokenization=Tokenization.FIELD),
            Property(name="payload_json", data_type=DataType.TEXT),
        ],
        vector_config=Configure.Vectors.self_provided(
            vector_index_config=Configure.VectorIndex.hnsw(
                distance_metric=VectorDistances.COSINE,
                max_connections=HNSW_MAX_CONNECTIONS,
                ef_construction=HNSW_EF_CONSTRUCTION,
                ef=HNSW_DEFAULT_EF,
                quantizer=_build_quantizer(config_name, train_limit),
            )
        ),
    )


def ingest_corpus(
    collection: Any,
    corpus_df: pd.DataFrame,
    corpus_vecs: np.ndarray,
    batch_size: int = 200,
) -> float:
    """Batch-insert precomputed vectors and metadata via gRPC, returning client insert time (s)."""
    if len(corpus_df) != corpus_vecs.shape[0]:
        raise ValueError(f"Row/vector mismatch: {len(corpus_df)} rows vs {corpus_vecs.shape[0]} vectors.")

    records = corpus_df.to_dict(orient="records")
    seen_row_idx: set[int] = set()
    t0 = time.perf_counter()
    with collection.batch.fixed_size(batch_size=batch_size) as batch:
        for rec in records:
            row_idx = int(rec["row_idx"])
            if not (0 <= row_idx < corpus_vecs.shape[0]):
                raise ValueError(f"Out-of-bounds row_idx={row_idx} for {corpus_vecs.shape[0]} vectors.")
            if row_idx in seen_row_idx:
                raise ValueError(f"Duplicate row_idx={row_idx} in corpus_df.")
            seen_row_idx.add(row_idx)
            doc_id = str(rec["id"])
            batch.add_object(
                uuid=generate_uuid5(doc_id),
                vector=corpus_vecs[row_idx].tolist(),
                properties={
                    "row_idx": row_idx,
                    "doc_id": doc_id,
                    "source": str(rec["source"]),
                    "title": str(rec["title"]),
                    "abstract": str(rec["abstract"]),
                    "sources": [str(x) for x in rec["sources"]],
                    "s2fieldsofstudy": [str(x) for x in rec["s2fieldsofstudy"]],
                    "payload_json": str(rec.get("payload_json", "{}")),
                },
            )
    insert_sec = time.perf_counter() - t0

    failed = collection.batch.failed_objects
    if failed:
        raise RuntimeError(f"Batch ingest failed for {len(failed)} objects. First error: {failed[0].message}")
    return insert_sec


def wait_until_ready(
    client: weaviate.WeaviateClient,
    collection_name: str,
    expect_compressed: bool,
    expected_count: int,
    timeout_sec: float = 180.0,
    poll_sec: float = 0.25,
) -> tuple[float, bool]:
    """Wait until shards are READY, vector queue is empty, count matches, and compression finishes.

    Stopping the build timer before this gate passes understates true build time because
    ASYNC_INDEXING and background RQ compression continue after batch insert returns.
    """
    t0 = time.perf_counter()
    deadline = t0 + timeout_sec
    last_state = "no shards yet"
    col = client.collections.get(collection_name)

    while time.perf_counter() < deadline:
        nodes = client.cluster.nodes(collection=collection_name, output="verbose")
        shards = [s for n in nodes for s in (n.shards or [])]
        if shards:
            ready = all(
                getattr(s, "vector_indexing_status", getattr(s, "status", None)) == "READY"
                for s in shards
            )
            queue_len = sum(s.vector_queue_length for s in shards)
            compressed = all(bool(s.compressed) for s in shards)
            # Weaviate v1.41.3 shard.object_count can lag at 0; aggregate is authoritative.
            obj_count = int(col.aggregate.over_all(total_count=True).total_count or 0)
            last_state = (
                f"ready={ready} queue={queue_len} objects={obj_count}/{expected_count} compressed={compressed}"
            )
            if ready and queue_len == 0 and obj_count == expected_count and (compressed or not expect_compressed):
                return time.perf_counter() - t0, compressed
        time.sleep(poll_sec)

    raise TimeoutError(
        f"Timed out after {timeout_sec:.0f}s waiting for '{collection_name}' ({last_state})."
    )


def reconfigure_rescore(collection: Any, config_name: str) -> dict[str, float | int]:
    """Enable 2-step oversampling + rescoring in-place without re-ingesting vectors."""
    if config_name not in RESCORE_PRESETS:
        raise ValueError(f"No rescore preset for config '{config_name}'. Expected one of {tuple(RESCORE_PRESETS)}.")
    preset = RESCORE_PRESETS[config_name]
    collection.config.update(
        vector_config=Reconfigure.Vectors.update(
            name="default",
            vector_index_config=Reconfigure.VectorIndex.hnsw(
                quantizer=Reconfigure.VectorIndex.Quantizer.rq(
                    rescore_limit=int(preset["rescore_limit"]),
                    rescore_factor=float(preset["rescore_factor"]),
                )
            ),
        )
    )
    return preset


def reconfigure_ef(collection: Any, ef: int) -> None:
    """Update query-time HNSW `ef` in-place to sweep the Recall-vs-Latency/QPS curve."""
    collection.config.update(
        vector_config=Reconfigure.Vectors.update(
            name="default",
            vector_index_config=Reconfigure.VectorIndex.hnsw(ef=int(ef)),
        )
    )
