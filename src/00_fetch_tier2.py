"""Stream a 200k-500k Tier 2 corpus from Hugging Face into the benchmark's 7-column JSONL contract.

Supports:
  - `pes2o_filtered` (default): streams `common-pile/peS2o_filtered`, which already includes
    real titles, abstracts, `s2fieldsofstudy`, `pdf_src`, `oa_status`, and `oa_license`.
  - `openscholar_v2`: streams `OpenSciLM/OpenScholar-DataStore-V2` chunks (3 columns only),
    assigning deterministic SHA-256 selectivity buckets (`sel_50`, `sel_10`, `sel_01`) into `sources`.

Never downloads full multi-hundred-GB datasets — stops streaming the instant target counts are met.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from tqdm import tqdm


def _synthetic_buckets(doc_id: str) -> list[str]:
    """Deterministically assign overlapping selectivity tags (~50%, ~10%, ~1%) from doc_id."""
    bucket = int.from_bytes(hashlib.sha256(doc_id.encode("utf-8")).digest()[:4], "big") % 100
    tags: list[str] = []
    if bucket < 50:
        tags.append("sel_50")
    if bucket < 10:
        tags.append("sel_10")
    if bucket < 1:
        tags.append("sel_01")
    return tags


def map_pes2o_row(
    raw: dict[str, Any],
    min_chars: int = 150,
    max_chars: int = 2500,
    require_fos: bool = False,
    require_title: bool = True,
) -> dict[str, Any] | None:
    """Convert one `common-pile/peS2o_filtered` row into the 7-column JSONL contract, or None if filtered."""
    raw_id = raw.get("id")
    doc_id = "" if raw_id is None else str(raw_id).strip()
    if not doc_id:
        return None

    text = str(raw.get("text") or "").strip()
    if not text:
        return None

    parts = [p.strip() for p in text.split("\n\n") if p.strip()]
    if len(parts) < 2:
        return None
    title, abstract = parts[0], parts[1]
    if require_title and (not title or len(title) > 500):
        return None
    abstract = abstract[:max_chars].strip()
    if len(abstract) < min_chars:
        return None

    meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    raw_fos = meta.get("s2fieldsofstudy")
    fos = (
        [str(x).strip() for x in raw_fos if x is not None and str(x).strip()]
        if isinstance(raw_fos, list)
        else []
    )
    if require_fos and not fos:
        return None

    # Use real provenance/license tags so filter benchmarking tests genuine posting-list skew.
    sources: list[str] = []
    for key in ("pdf_src", "oa_status", "oa_license"):
        val = meta.get(key)
        if val is not None and str(val).strip():
            sources.append(str(val).strip())

    payload: dict[str, Any] = {}
    if meta.get("year") is not None:
        payload["year"] = meta["year"]

    return {
        "id": doc_id,
        "source": str(raw.get("source") or "pes2o/filtered").strip(),
        "title": title,
        "abstract": abstract,
        "sources": sources,
        "s2fieldsofstudy": fos,
        "payload": payload,
    }


def map_openscholar_row(
    raw: dict[str, Any],
    min_chars: int = 150,
    max_chars: int = 2500,
) -> dict[str, Any] | None:
    """Convert one `OpenSciLM/OpenScholar-DataStore-V2` chunk into the 7-column JSONL contract."""
    raw_id = raw.get("id")
    row_id = "" if raw_id is None else str(raw_id).strip()
    doc_id = str(raw.get("doc_id") or row_id).strip()
    text = str(raw.get("text") or "").strip()[:max_chars].strip()
    if not row_id or len(text) < min_chars:
        return None

    return {
        "id": row_id,
        "source": "openscholar_v2",
        "title": "",
        "abstract": text,
        "sources": _synthetic_buckets(doc_id),
        "s2fieldsofstudy": [],
        "payload": {"doc_id": doc_id},
    }


def fetch_stream(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    if args.num_rows <= 0:
        raise ValueError(f"--num-rows must be positive (got {args.num_rows}).")
    if args.heldout_queries < 0:
        raise ValueError(f"--heldout-queries cannot be negative (got {args.heldout_queries}).")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.heldout_queries > 0:
        args.queries_out.parent.mkdir(parents=True, exist_ok=True)

    if args.dataset == "pes2o_filtered":
        ds_name = "common-pile/peS2o_filtered"
        ds = load_dataset(ds_name, split="train", streaming=True)
    elif args.dataset == "openscholar_v2":
        ds_name = "OpenSciLM/OpenScholar-DataStore-V2"
        ds = load_dataset(ds_name, split="train", streaming=True, data_dir="pes2o-chunks-32-shards")
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")

    total_needed = args.num_rows + args.heldout_queries
    seen_ids: set[str] = set()
    kept_corpus = 0
    kept_queries = 0
    skipped = 0

    corpus_fh = args.out.open("w", encoding="utf-8")
    query_fh = args.queries_out.open("w", encoding="utf-8") if args.heldout_queries > 0 else None
    try:
        pbar = tqdm(total=total_needed, desc=f"Streaming {args.dataset}")
        for raw in ds:
            if kept_corpus >= args.num_rows and kept_queries >= args.heldout_queries:
                break

            if args.dataset == "pes2o_filtered":
                if args.source_filter and str(raw.get("source") or "") != args.source_filter:
                    skipped += 1
                    continue
                record = map_pes2o_row(
                    raw,
                    min_chars=args.min_chars,
                    max_chars=args.max_chars,
                    require_fos=args.require_fos,
                )
            else:
                record = map_openscholar_row(raw, min_chars=args.min_chars, max_chars=args.max_chars)

            if record is None or record["id"] in seen_ids:
                skipped += 1
                continue
            seen_ids.add(record["id"])

            line = json.dumps(record, ensure_ascii=False) + "\n"
            if kept_corpus < args.num_rows:
                corpus_fh.write(line)
                kept_corpus += 1
            elif query_fh is not None:
                query_fh.write(line)
                kept_queries += 1
            pbar.update(1)
        pbar.close()
    finally:
        corpus_fh.close()
        if query_fh is not None:
            query_fh.close()

    if kept_corpus < args.num_rows:
        raise RuntimeError(f"Stream ended early: collected {kept_corpus}/{args.num_rows} corpus rows.")
    print(f"Source: {ds_name}")
    print(f"Saved {kept_corpus:,} corpus rows -> {args.out} (skipped {skipped:,})")
    if args.heldout_queries > 0:
        print(f"Saved {kept_queries:,} disjoint held-out query rows -> {args.queries_out}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stream Tier 2 dataset rows into benchmark JSONL format.")
    parser.add_argument("--dataset", choices=("pes2o_filtered", "openscholar_v2"), default="pes2o_filtered")
    parser.add_argument("--num-rows", type=int, default=200_000)
    parser.add_argument("--heldout-queries", type=int, default=1_000)
    parser.add_argument("--out", type=Path, default=Path("data/tier2_200k.jsonl"))
    parser.add_argument("--queries-out", type=Path, default=Path("data/tier2_queries.jsonl"))
    parser.add_argument("--min-chars", type=int, default=150)
    parser.add_argument("--max-chars", type=int, default=2500)
    parser.add_argument("--source-filter", default=None, help="Optional exact match for raw 'source' (pes2o_filtered).")
    parser.add_argument("--require-fos", action="store_true", help="Drop pes2o_filtered rows with empty s2fieldsofstudy.")
    return parser.parse_args()


if __name__ == "__main__":
    fetch_stream(parse_args())
