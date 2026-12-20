"""Audit a JSONL corpus, profile real metadata filters, embed once, and freeze exact FAISS ground truth.

Produces a self-contained artifact directory shared by Tier 1 (local CPU, 1k rows)
and Tier 2 (Kaggle GPU, 200k-500k rows) so downstream benchmark configs never
re-embed or drift from each other.
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Sequence

import numpy as np
import pandas as pd

# Heavy ML/ANN deps (torch, sentence_transformers, faiss) are imported lazily
# inside their functions so `--audit-only` completes in under a second.

REQUIRED_DEFECTS = (
    "empty_title",
    "empty_abstract",
    "mid_sentence_start",
    "truncated_or_ellipsis",
    "xml_or_pdf_junk",
    "empty_s2fieldsofstudy",
    "empty_sources",
    "non_cs_leakage",
    "non_empty_payload",
)
FILTER_FIELDS = ("s2fieldsofstudy", "sources")
MAX_AUDIT_SAMPLES = 5
FILTER_DRIFT_WARN_THRESHOLD = 0.08


def _slugify(text: str) -> str:
    """Return a lowercase, filesystem-safe identifier for artifact filenames."""
    slug = "".join(ch if ch.isalnum() else "_" for ch in text.lower()).strip("_")
    while "__" in slug:
        slug = slug.replace("__", "_")
    return slug


def _sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    """Compute SHA-256 in 1 MiB chunks so multi-GB Tier 2 inputs stay O(1) RAM."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def _normalize_row(raw: dict[str, Any], row_idx: int, seen_ids: set[str], loc: str) -> dict[str, Any]:
    """Validate and normalize one raw record from either JSONL or Parquet."""
    raw_id = raw.get("id")
    doc_id = "" if raw_id is None else str(raw_id).strip()
    if not doc_id:
        raise ValueError(f"Missing or empty 'id' at {loc}")
    if doc_id in seen_ids:
        raise ValueError(f"Duplicate id '{doc_id}' at {loc}")
    seen_ids.add(doc_id)

    source = str(raw.get("source") or "").strip()
    title = str(raw.get("title") or "").strip()
    abstract = str(raw.get("abstract") or "").strip()

    # Parquet list columns deserialize as numpy.ndarray, not Python list.
    raw_sources = raw.get("sources")
    sources = (
        [str(x).strip() for x in raw_sources if x is not None and str(x).strip()]
        if isinstance(raw_sources, (list, tuple, np.ndarray))
        else []
    )
    raw_fos = raw.get("s2fieldsofstudy")
    fos = (
        [str(x).strip() for x in raw_fos if x is not None and str(x).strip()]
        if isinstance(raw_fos, (list, tuple, np.ndarray))
        else []
    )

    raw_payload = raw.get("payload")
    if isinstance(raw_payload, dict):
        payload = dict(raw_payload)
    elif isinstance(raw_payload, str) and raw_payload.strip():
        try:
            parsed = json.loads(raw_payload)
            payload = parsed if isinstance(parsed, dict) else {"value": parsed}
        except json.JSONDecodeError:
            payload = {"raw": raw_payload}
    else:
        payload = {}

    # Join title + abstract so titles rescue truncated abstracts without mutating raw fields.
    embed_text = f"{title}. {abstract}" if (title and abstract) else (title or abstract)
    embed_text = embed_text.replace("\n", " ").strip()

    return {
        "row_idx": row_idx,  # Must stay aligned with corpus_vectors.npy row position.
        "id": doc_id,
        "source": source,
        "title": title,
        "abstract": abstract,
        "embed_text": embed_text,
        "text_len": len(embed_text),
        "sources": sources,
        "s2fieldsofstudy": fos,
        "payload": payload,
    }


def load_jsonl(path: Path | str, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Stream and normalize a JSONL corpus while preserving row order and team IDs.

    Raises FileNotFoundError, ValueError on malformed JSON, missing/duplicate IDs,
    or empty input so parity violations fail fast before embedding begins.
    """
    path_obj = Path(path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"Input JSONL not found: {path_obj}")
    if max_rows is not None and max_rows <= 0:
        raise ValueError(f"max_rows must be positive (got {max_rows}).")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    with path_obj.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            if max_rows is not None and len(rows) >= max_rows:
                break

            try:
                raw = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON at {path_obj}:{line_no}: {exc}") from exc
            if not isinstance(raw, dict):
                raise ValueError(f"Expected JSON object at {path_obj}:{line_no}, got {type(raw).__name__}")

            rows.append(_normalize_row(raw, len(rows), seen_ids, f"{path_obj}:{line_no}"))

    if not rows:
        raise ValueError(f"No valid rows found in {path_obj}")
    return rows


def load_parquet(path: Path | str, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Load and normalize a Parquet corpus using the exact same contract as load_jsonl."""
    path_obj = Path(path)
    if not path_obj.is_file():
        raise FileNotFoundError(f"Input Parquet not found: {path_obj}")
    if max_rows is not None and max_rows <= 0:
        raise ValueError(f"max_rows must be positive (got {max_rows}).")

    df = pd.read_parquet(path_obj)
    if max_rows is not None:
        df = df.iloc[:max_rows]
    if df.empty:
        raise ValueError(f"No valid rows found in {path_obj}")

    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for i, rec in enumerate(df.to_dict(orient="records")):
        rows.append(_normalize_row(rec, i, seen_ids, f"{path_obj}:row{i}"))
    return rows


def load_corpus(path: Path | str, max_rows: int | None = None) -> list[dict[str, Any]]:
    """Dispatch corpus loading by file extension (.jsonl/.ndjson or .parquet)."""
    suffix = Path(path).suffix.lower()
    if suffix in (".jsonl", ".ndjson"):
        return load_jsonl(path, max_rows=max_rows)
    if suffix == ".parquet":
        return load_parquet(path, max_rows=max_rows)
    raise ValueError(f"Unsupported corpus format '{suffix}' for {path}. Use .jsonl or .parquet.")


def audit_data(
    rows: list[dict[str, Any]],
    targets: Sequence[float] = (0.65, 0.25, 0.05),
    min_count: int = 50,
) -> dict[str, Any]:
    """Audit corpus quality and auto-select real metadata filters nearest each target selectivity."""
    total = len(rows)
    if total == 0:
        raise ValueError("Cannot audit an empty row list.")

    issues: dict[str, dict[str, Any]] = {
        name: {"count": 0, "pct": 0.0, "sample_ids": []} for name in REQUIRED_DEFECTS
    }
    text_lens = np.empty(total, dtype=np.float64)
    source_values: Counter[str] = Counter()
    field_counters: dict[str, Counter[str]] = {f: Counter() for f in FILTER_FIELDS}

    for i, row in enumerate(rows):
        row_id = row["id"]
        title, abstract = row["title"], row["abstract"]
        fields, sources = row["s2fieldsofstudy"], row["sources"]

        if row["source"]:
            source_values[row["source"]] += 1
        text_lens[i] = row["text_len"]

        # Deduplicate per row so repeated tags never inflate filter selectivity above Weaviate counts.
        for field_name in FILTER_FIELDS:
            field_counters[field_name].update(set(row[field_name]))

        flags = {
            "empty_title": not title,
            "empty_abstract": not abstract,
            "mid_sentence_start": bool(abstract) and abstract[0].islower(),
            "truncated_or_ellipsis": bool(abstract)
            and (abstract.endswith("...") or abstract.endswith("…") or abstract[-1] not in ".!?)"),
            "xml_or_pdf_junk": "<" in abstract or "(cid:" in abstract,
            "empty_s2fieldsofstudy": not fields,
            "empty_sources": not sources,
            "non_cs_leakage": "Computer Science" not in fields,
            "non_empty_payload": bool(row["payload"]),
        }
        for name, hit in flags.items():
            if hit:
                bucket = issues[name]
                bucket["count"] += 1
                if len(bucket["sample_ids"]) < MAX_AUDIT_SAMPLES:
                    bucket["sample_ids"].append(row_id)

    for bucket in issues.values():
        bucket["pct"] = round(100.0 * bucket["count"] / total, 2)

    text_len_stats = {
        "min": int(text_lens.min()),
        "p50": round(float(np.percentile(text_lens, 50)), 1),
        "p95": round(float(np.percentile(text_lens, 95)), 1),
        "p99": round(float(np.percentile(text_lens, 99)), 1),
        "max": int(text_lens.max()),
    }

    # Exclude trivial 0% / 100% filters and sort deterministically so ties resolve identically.
    candidates = sorted(
        (
            (field_name, value, count, count / total)
            for field_name, counter in field_counters.items()
            for value, count in counter.items()
            if min_count <= count < total
        ),
        key=lambda item: (item[0], item[1]),
    )

    selected_filters: list[dict[str, Any]] = []
    filter_warnings: list[str] = []
    used_pairs: set[tuple[str, str]] = set()
    used_bucket_names: set[str] = set()

    for target in targets:
        available = [c for c in candidates if (c[0], c[1]) not in used_pairs]
        if not available:
            raise ValueError(
                f"No unused metadata filter candidates with min_count={min_count} for target {target:.2f}."
            )
        field_name, value, count, selectivity = min(available, key=lambda c: abs(c[3] - target))
        used_pairs.add((field_name, value))

        slug = _slugify(value) or hashlib.sha1(value.encode("utf-8")).hexdigest()[:8]
        bucket_name = f"sel{int(round(target * 100)):02d}_{field_name}_{slug}"
        if bucket_name in used_bucket_names:
            bucket_name = f"{bucket_name}_{hashlib.sha1(value.encode('utf-8')).hexdigest()[:6]}"
        used_bucket_names.add(bucket_name)
        selected_filters.append(
            {
                "bucket_name": bucket_name,
                "field": field_name,
                "value": value,
                "count": count,
                "target_selectivity": float(target),
                "actual_selectivity": round(selectivity, 4),
            }
        )
        drift = abs(selectivity - target)
        if drift > FILTER_DRIFT_WARN_THRESHOLD:
            filter_warnings.append(
                f"'{bucket_name}' drifted {drift:.2%} from target {target:.2%} "
                f"(actual {selectivity:.2%}, {count}/{total} rows)."
            )

    return {
        "total_rows": total,
        "unique_source_values": dict(source_values.most_common()),
        "issues": issues,
        "text_len_stats": text_len_stats,
        "top_s2fieldsofstudy": [
            {"value": v, "count": c, "pct": round(100.0 * c / total, 2)}
            for v, c in field_counters["s2fieldsofstudy"].most_common(15)
        ],
        "top_sources": [
            {"value": v, "count": c, "pct": round(100.0 * c / total, 2)}
            for v, c in field_counters["sources"].most_common(15)
        ],
        "selected_filters": selected_filters,
        "filter_warnings": filter_warnings,
    }


def build_queries(
    rows: list[dict[str, Any]],
    num_queries: int = 200,
    seed: int = 42,
    mode: str = "title_only",
) -> list[dict[str, Any]]:
    """Deterministically sample non-leaking evaluation queries without mutating global RNG state."""
    if mode != "title_only":
        raise ValueError(f"Unsupported query mode '{mode}'. Supported: ('title_only',).")

    eligible = sorted((r for r in rows if r["title"]), key=lambda r: r["row_idx"])
    if num_queries <= 0 or num_queries > len(eligible):
        raise ValueError(f"num_queries must be in [1, {len(eligible)}], got {num_queries}.")

    # Use title_only (never embed_text) so queries do not trivially self-match at cosine 1.0.
    sampled = random.Random(seed).sample(eligible, num_queries)
    return [
        {
            "query_id": f"q_{i:04d}",
            "query_text": row["title"],
            "query_type": mode,
            "target_id": row["id"],
            "target_idx": row["row_idx"],
        }
        for i, row in enumerate(sampled)
    ]


def embed_corpus_and_queries(
    corpus_texts: Sequence[str],
    query_texts: Sequence[str],
    model_name: str = "BAAI/bge-small-en-v1.5",
    device: str = "auto",
    batch_size: int | None = None,
    trust_remote_code: bool = False,
    max_seq_length: int | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Load the encoder once and return L2-normalized, C-contiguous float32 matrices.

    Unit L2 norms guarantee inner product (FAISS IndexFlatIP) equals cosine similarity,
    matching Weaviate's COSINE distance ordering: `dot(a, b) == 1 - cosine_dist(a, b)`.
    """
    import torch
    from sentence_transformers import SentenceTransformer

    resolved_device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
    resolved_batch = batch_size if batch_size is not None else (128 if resolved_device.startswith("cuda") else 32)
    infer_dtype = "float16" if resolved_device.startswith("cuda") else "float32"

    model = SentenceTransformer(
        model_name,
        device=resolved_device,
        trust_remote_code=trust_remote_code,
    )
    if max_seq_length is not None:
        if max_seq_length <= 0:
            raise ValueError(f"max_seq_length must be positive (got {max_seq_length}).")
        model.max_seq_length = max_seq_length
    if resolved_device.startswith("cuda"):
        model.half()  # Halve VRAM/bandwidth on T4/P100; outputs are still cast to float32 below.

    def _encode(texts: Sequence[str], label: str) -> np.ndarray:
        vecs = model.encode(
            list(texts),
            batch_size=resolved_batch,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )
        # FAISS requires C-contiguous float32 regardless of inference precision.
        vecs = np.ascontiguousarray(vecs, dtype=np.float32)
        if vecs.ndim != 2 or vecs.shape[0] != len(texts):
            raise ValueError(f"Unexpected {label} embedding shape: {vecs.shape}")
        if not np.isfinite(vecs).all():
            raise ValueError(f"Non-finite values (NaN/Inf) detected in {label} embeddings.")
        norms = np.linalg.norm(vecs, axis=1)
        if not np.allclose(norms, 1.0, atol=1e-3):
            raise ValueError(
                f"{label} embeddings are not unit-normalized (min={norms.min():.5f}, max={norms.max():.5f})."
            )
        return vecs

    corpus_vecs = _encode(corpus_texts, "corpus")
    query_vecs = _encode(query_texts, "query")
    if corpus_vecs.shape[1] != query_vecs.shape[1]:
        raise ValueError(f"Vector dim mismatch: corpus={corpus_vecs.shape[1]}, query={query_vecs.shape[1]}")

    corpus_norms = np.linalg.norm(corpus_vecs, axis=1)
    query_norms = np.linalg.norm(query_vecs, axis=1)
    meta = {
        "model": model_name,
        "dim": int(corpus_vecs.shape[1]),
        "device": resolved_device,
        "inference_dtype": infer_dtype,
        "storage_dtype": "float32",
        "batch_size": resolved_batch,
        "trust_remote_code": trust_remote_code,
        "max_seq_length": max_seq_length,
        "corpus_norm_range": [round(float(corpus_norms.min()), 6), round(float(corpus_norms.max()), 6)],
        "query_norm_range": [round(float(query_norms.min()), 6), round(float(query_norms.max()), 6)],
    }
    return corpus_vecs, query_vecs, meta


def compute_ground_truth(
    corpus_vecs: np.ndarray,
    query_vecs: np.ndarray,
    rows: list[dict[str, Any]],
    selected_filters: Sequence[dict[str, Any]],
    top_k: int = 100,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, Any]]:
    """Compute exact brute-force top-K neighbors via FAISS IndexFlatIP (unfiltered + per filter).

    Filtered indices are remapped from subset-local positions back to global corpus `row_idx`,
    guarding `-1` sentinels so Python negative indexing can never silently select the last row.
    """
    import faiss

    for name, arr in (("corpus_vecs", corpus_vecs), ("query_vecs", query_vecs)):
        if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
            raise ValueError(f"{name} must be a non-empty 2D array (got shape {arr.shape}).")
        if arr.dtype != np.float32 or not arr.flags["C_CONTIGUOUS"]:
            raise ValueError(f"{name} must be C-contiguous float32 (got {arr.dtype}, c={arr.flags['C_CONTIGUOUS']}).")
    if corpus_vecs.shape[1] != query_vecs.shape[1]:
        raise ValueError(f"Dim mismatch: corpus={corpus_vecs.shape[1]}, query={query_vecs.shape[1]}.")
    if top_k <= 0:
        raise ValueError(f"top_k must be positive (got {top_k}).")

    n_queries, dim = query_vecs.shape
    k_unfiltered = min(top_k, corpus_vecs.shape[0])

    full_index = faiss.IndexFlatIP(dim)
    full_index.add(corpus_vecs)
    top_scores, raw_ids = full_index.search(query_vecs, k_unfiltered)
    gt_unfiltered = raw_ids.astype(np.int64, copy=False)
    if (gt_unfiltered < 0).any():
        raise ValueError("Unexpected -1 sentinel in unfiltered ground truth.")

    stats: dict[str, Any] = {
        "top_k_requested": top_k,
        "unfiltered": {
            "k_effective": k_unfiltered,
            "top1_score_min": round(float(top_scores[:, 0].min()), 4),
            "top1_score_mean": round(float(top_scores[:, 0].mean()), 4),
            "top1_score_max": round(float(top_scores[:, 0].max()), 4),
        },
        "filters": {},
    }

    gt_filtered: dict[str, np.ndarray] = {}
    for bucket in selected_filters:
        field_name, value = bucket["field"], bucket["value"]
        subset_idx = np.array(
            [row["row_idx"] for row in rows if value in row[field_name]],
            dtype=np.int64,
        )
        if len(subset_idx) != bucket["count"]:
            raise ValueError(
                f"Filter '{bucket['bucket_name']}' drift: audit counted {bucket['count']}, "
                f"GT matched {len(subset_idx)}."
            )
        if len(subset_idx) == 0:
            raise ValueError(f"Filter '{bucket['bucket_name']}' matched 0 rows.")

        k_eff = min(top_k, len(subset_idx))
        sub_index = faiss.IndexFlatIP(dim)
        sub_index.add(np.ascontiguousarray(corpus_vecs[subset_idx]))
        _, local_ids = sub_index.search(query_vecs, k_eff)

        global_gt = np.full((n_queries, k_eff), -1, dtype=np.int64)
        valid = local_ids >= 0
        global_gt[valid] = subset_idx[local_ids[valid]]
        gt_filtered[bucket["bucket_name"]] = global_gt
        stats["filters"][bucket["bucket_name"]] = {
            "subset_size": int(len(subset_idx)),
            "k_effective": int(k_eff),
        }

    return gt_unfiltered, gt_filtered, stats


def _print_audit_summary(report: dict[str, Any]) -> None:
    """Print a compact summary of corpus defects, length spread, and selected filter buckets."""
    total = report["total_rows"]
    print(f"\n=== Data Quality Audit ({total:,} rows) ===")
    print(f"Sources: {report['unique_source_values']}")
    for name, info in report["issues"].items():
        if info["count"]:
            print(f"  - {name:22s}: {info['count']:>5,} ({info['pct']:>5.2f}%)  samples={info['sample_ids']}")
    s = report["text_len_stats"]
    print(f"text_len chars: min={s['min']} p50={s['p50']} p95={s['p95']} p99={s['p99']} max={s['max']}")
    print("\n=== Auto-Selected Real Metadata Filters ===")
    for f in report["selected_filters"]:
        print(
            f"  - {f['bucket_name']}: {f['field']} contains '{f['value']}' "
            f"-> {f['count']:,}/{total:,} ({f['actual_selectivity']:.2%}, target {f['target_selectivity']:.0%})"
        )
    for warn in report["filter_warnings"]:
        print(f"  [WARN] {warn}")


def load_heldout_queries(
    path: Path | str,
    corpus_ids: set[str],
    num_queries: int | None = None,
) -> list[dict[str, Any]]:
    """Load disjoint held-out query JSONL/Parquet rows, failing loudly if any ID overlaps the corpus."""
    rows = load_corpus(path, max_rows=num_queries)
    overlap = corpus_ids.intersection(r["id"] for r in rows)
    if overlap:
        raise ValueError(
            f"Data leakage detected: {len(overlap)} held-out query IDs also appear in corpus "
            f"(sample: {sorted(overlap)[:5]})."
        )
    return [
        {
            "query_id": f"q_{i:04d}",
            "query_text": row["embed_text"],
            "query_type": "held_out",
            "target_id": row["id"],
            "target_idx": -1,
        }
        for i, row in enumerate(rows)
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Audit corpus, embed once, and freeze FAISS ground truth.")
    parser.add_argument("--input", type=Path, default=Path("data/team_1k.jsonl"))
    parser.add_argument("--queries-input", type=Path, default=None, help="Optional disjoint held-out query JSONL.")
    parser.add_argument("--out-dir", type=Path, default=Path("data/tier1_1k"))
    parser.add_argument("--model", default="BAAI/bge-small-en-v1.5")
    parser.add_argument("--num-queries", type=int, default=200)
    parser.add_argument("--top-k", type=int, default=100)
    parser.add_argument("--targets", type=float, nargs="+", default=[0.65, 0.25, 0.05])
    parser.add_argument("--min-filter-count", type=int, default=50)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=None, help="Optional token length cap (e.g. 512).")
    parser.add_argument("--trust-remote-code", action="store_true", help="Required for custom HF models like Nemotron.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--audit-only", action="store_true", help="Skip PyTorch/FAISS and exit after audit.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_corpus(args.input, max_rows=args.max_rows)
    audit = audit_data(rows, targets=args.targets, min_count=args.min_filter_count)
    _print_audit_summary(audit)

    audit_path = args.out_dir / "audit_report.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    if args.audit_only:
        print(f"\nSaved {audit_path} (--audit-only).")
        return

    if args.queries_input is not None:
        queries = load_heldout_queries(
            args.queries_input,
            corpus_ids={r["id"] for r in rows},
            num_queries=args.num_queries,
        )
        query_mode = "held_out"
    else:
        queries = build_queries(rows, num_queries=args.num_queries, seed=args.seed)
        query_mode = "title_only"
    corpus_vecs, query_vecs, embed_meta = embed_corpus_and_queries(
        [r["embed_text"] for r in rows],
        [q["query_text"] for q in queries],
        model_name=args.model,
        device=args.device,
        batch_size=args.batch_size,
        trust_remote_code=args.trust_remote_code,
        max_seq_length=args.max_seq_length,
    )
    gt_unfiltered, gt_filtered, gt_stats = compute_ground_truth(
        corpus_vecs, query_vecs, rows, audit["selected_filters"], top_k=args.top_k
    )

    # PyArrow cannot serialize columns of empty structs (`{}`), so persist payload as JSON text.
    corpus_df = pd.DataFrame(
        [
            {
                **{k: v for k, v in r.items() if k != "payload"},
                "payload_json": json.dumps(r["payload"], sort_keys=True),
            }
            for r in rows
        ]
    )
    corpus_df.to_parquet(args.out_dir / "corpus.parquet", index=False)
    pd.DataFrame(queries).to_parquet(args.out_dir / "queries.parquet", index=False)
    np.save(args.out_dir / "corpus_vectors.npy", corpus_vecs)
    np.save(args.out_dir / "query_vectors.npy", query_vecs)
    np.save(args.out_dir / "gt_unfiltered.npy", gt_unfiltered)
    for bucket_name, gt_arr in gt_filtered.items():
        np.save(args.out_dir / f"gt_filter_{bucket_name}.npy", gt_arr)

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "input_path": str(args.input),
        "input_sha256": _sha256_file(args.input),
        "max_rows": args.max_rows,
        "num_rows": len(rows),
        "num_queries": len(queries),
        "seed": args.seed,
        "query_mode": query_mode,
        "queries_input": str(args.queries_input) if args.queries_input else None,
        "embedding": embed_meta,
        "ground_truth": gt_stats,
    }
    (args.out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"\n=== Frozen Artifacts ({args.out_dir}) ===")
    for artifact in sorted(args.out_dir.iterdir()):
        print(f"  {artifact.name:48s} {artifact.stat().st_size / 1024:8.1f} KiB")
    u = gt_stats["unfiltered"]
    print(f"Top-1 cosine score sanity: min={u['top1_score_min']} mean={u['top1_score_mean']} max={u['top1_score_max']}")


if __name__ == "__main__":
    main()
