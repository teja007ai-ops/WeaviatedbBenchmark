"""Adversarial edge-case and property-based invariant test suite for src/ scripts.

Run anytime with:
    .venv/bin/python tests/test_adversarial.py
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def _load(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


p0 = _load("fetch", "src/00_fetch_tier2.py")
p1 = _load("prep", "src/01_audit_and_prepare.py")
p2 = _load("wutils", "src/02_weaviate_utils.py")
p3 = _load("runner", "src/03_run_benchmark.py")
p4 = _load("analyze", "src/04_analyze.py")


def _expect_raises(exc_type: type[Exception], fn, msg_contains: str = "") -> None:
    try:
        fn()
    except exc_type as exc:
        if msg_contains and msg_contains.lower() not in str(exc).lower():
            raise AssertionError(f"Raised {exc_type.__name__}('{exc}'), missing '{msg_contains}'")
        return
    raise AssertionError(f"Expected {exc_type.__name__} to be raised.")


def test_load_jsonl_adversarial() -> None:
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        _expect_raises(FileNotFoundError, lambda: p1.load_jsonl(td / "missing.jsonl"))

        f = td / "valid.jsonl"
        f.write_text('{"id":"1","title":"T","abstract":"A."}\n', encoding="utf-8")
        _expect_raises(ValueError, lambda: p1.load_jsonl(f, max_rows=0), "positive")
        _expect_raises(ValueError, lambda: p1.load_jsonl(f, max_rows=-5), "positive")

        f_empty = td / "empty.jsonl"
        f_empty.write_text("\n   \n\t\n", encoding="utf-8")
        _expect_raises(ValueError, lambda: p1.load_jsonl(f_empty), "No valid rows")

        f_dup = td / "dup.jsonl"
        f_dup.write_text('{"id":123}\n{"id":" 123 "}\n', encoding="utf-8")
        _expect_raises(ValueError, lambda: p1.load_jsonl(f_dup), "Duplicate id")

        f_bad = td / "bad.jsonl"
        f_bad.write_text('{"id":"1"}\n{broken}\n', encoding="utf-8")
        _expect_raises(ValueError, lambda: p1.load_jsonl(f_bad), ":2:")

        f_arr = td / "arr.jsonl"
        f_arr.write_text('{"id":"1"}\n\n[1,2,3]\n', encoding="utf-8")
        _expect_raises(ValueError, lambda: p1.load_jsonl(f_arr), ":3,")

        f_none = td / "none.jsonl"
        f_none.write_text(
            json.dumps(
                {
                    "id": "u1",
                    "source": None,
                    "title": None,
                    "abstract": "Café\nline2",
                    "sources": ["IEEE", "IEEE", None, "  ", 42],
                    "s2fieldsofstudy": [None, "Computer Science"],
                    "payload": None,
                }
            )
            + "\n",
            encoding="utf-8",
        )
        rows = p1.load_jsonl(f_none)
        assert len(rows) == 1
        assert rows[0]["sources"] == ["IEEE", "IEEE", "42"]
        assert rows[0]["s2fieldsofstudy"] == ["Computer Science"]
        assert rows[0]["payload"] == {}
        assert rows[0]["embed_text"] == "Café line2"


def test_audit_data_adversarial() -> None:
    _expect_raises(ValueError, lambda: p1.audit_data([]))

    # Symbol-only distinct tags must never collide on bucket filenames.
    rows_sym = [
        {
            "row_idx": i,
            "id": str(i),
            "source": "x",
            "title": "",
            "abstract": "",
            "embed_text": "",
            "text_len": 0,
            "sources": ["!!!"] if i < 6 else (["???"] if i < 12 else ["ALL"]),
            "s2fieldsofstudy": ["ALL"],
            "payload": {},
        }
        for i in range(20)
    ]
    rep = p1.audit_data(rows_sym, targets=(0.3, 0.3), min_count=1)
    names = [b["bucket_name"] for b in rep["selected_filters"]]
    assert len(names) == len(set(names)), f"Bucket collision: {names}"
    assert all(b["value"] != "ALL" for b in rep["selected_filters"]), "100% tag must be excluded"

    # Too few candidates (3 non-trivial tags) for 4 requested targets must fail loudly.
    _expect_raises(ValueError, lambda: p1.audit_data(rows_sym, targets=(0.3, 0.3, 0.3, 0.3), min_count=1))


def test_build_queries_adversarial() -> None:
    rows = p1.load_jsonl(ROOT / "data/team_1k.jsonl")
    _expect_raises(ValueError, lambda: p1.build_queries(rows, num_queries=5, mode="invalid"))
    _expect_raises(ValueError, lambda: p1.build_queries(rows, num_queries=0))
    _expect_raises(ValueError, lambda: p1.build_queries(rows, num_queries=len(rows) + 1))

    # Shuffling input list must NOT change selected queries for the same seed.
    assert p1.build_queries(rows, 50, seed=42) == p1.build_queries(list(reversed(rows)), 50, seed=42)


def test_ground_truth_property_fuzz() -> None:
    # 50 randomized trials comparing FAISS IndexFlatIP against independent NumPy Q @ C.T.
    for seed in range(50):
        rng = np.random.default_rng(seed)
        n = int(rng.integers(20, 80))
        q_n = int(rng.integers(1, 15))
        d = int(rng.integers(4, 32))
        c = rng.normal(size=(n, d)).astype(np.float32)
        c /= np.linalg.norm(c, axis=1, keepdims=True)
        q = rng.normal(size=(q_n, d)).astype(np.float32)
        q /= np.linalg.norm(q, axis=1, keepdims=True)

        chosen = set(rng.choice(n, size=int(rng.integers(1, max(2, n // 3))), replace=False).tolist())
        rows = [{"row_idx": i, "sources": ["TAG"] if i in chosen else ["NO"]} for i in range(n)]
        flt = [{"bucket_name": "tag", "field": "sources", "value": "TAG", "count": len(chosen)}]

        gt_u, gt_f, _ = p1.compute_ground_truth(c, q, rows, flt, top_k=25)
        sim = q @ c.T
        np_u = np.argsort(-sim, axis=1)[:, : min(25, n)]
        assert gt_u.shape == np_u.shape
        for i in range(q_n):
            assert set(gt_u[i]) == set(np_u[i]), f"Unfiltered mismatch seed={seed} q={i}"

        sub_idx = np.array(sorted(chosen), dtype=np.int64)
        np_f = sub_idx[np.argsort(-(q @ c[sub_idx].T), axis=1)[:, : min(25, len(sub_idx))]]
        assert gt_f["tag"].shape == np_f.shape
        for i in range(q_n):
            assert all(int(x) in chosen for x in gt_f["tag"][i])
            assert set(gt_f["tag"][i]) == set(np_f[i]), f"Filtered mismatch seed={seed} q={i}"

    # Input validation traps.
    c4 = np.eye(4, dtype=np.float32)
    q2 = np.eye(2, 4, dtype=np.float32)
    _expect_raises(ValueError, lambda: p1.compute_ground_truth(c4.T, q2, [], [], top_k=2), "C-contiguous")
    _expect_raises(ValueError, lambda: p1.compute_ground_truth(c4.astype(np.float64), q2, [], [], top_k=2), "float32")
    _expect_raises(ValueError, lambda: p1.compute_ground_truth(c4, q2[0], [], [], top_k=2), "2D")
    _expect_raises(ValueError, lambda: p1.compute_ground_truth(c4, np.ascontiguousarray(q2[:, :2]), [], [], top_k=2), "Dim mismatch")
    _expect_raises(ValueError, lambda: p1.compute_ground_truth(c4, q2, [], [], top_k=0), "positive")
    _expect_raises(
        ValueError,
        lambda: p1.compute_ground_truth(
            c4, q2, [{"row_idx": i, "sources": ["A"]} for i in range(4)],
            [{"bucket_name": "zero", "field": "sources", "value": "NO", "count": 0}], top_k=2,
        ),
        "0 rows",
    )


def test_weaviate_utils_guards() -> None:
    assert abs(p2._parse_size_to_mb("1GiB") - 1024.0) < 1e-6
    assert abs(p2._parse_size_to_mb("256KiB") - 0.25) < 1e-6
    assert p2._parse_size_to_mb("0B") == 0.0
    _expect_raises(ValueError, lambda: p2._build_quantizer("unknown", 500))
    _expect_raises(ValueError, lambda: p2.reconfigure_rescore(None, "baseline"))

    class FakeCols:
        def exists(self, name):
            return False

    class FakeClient:
        collections = FakeCols()

    _expect_raises(ValueError, lambda: p2.create_collection(FakeClient(), "X", "rq4c", 0, 1000))
    _expect_raises(ValueError, lambda: p2.create_collection(FakeClient(), "X", "rq4c", -10, 1000))
    _expect_raises(ValueError, lambda: p2.create_collection(FakeClient(), "X", "rq4c", 1000, 1000))
    _expect_raises(ValueError, lambda: p2.create_collection(FakeClient(), "X", "rq1c", 1500, 1000))

    class FakeBatch:
        failed_objects = []
        def __enter__(self): return self
        def __exit__(self, *a): pass
        def add_object(self, **kw): pass

    class FakeCol:
        class batch:
            @staticmethod
            def fixed_size(batch_size): return FakeBatch()

    bad_df = pd.DataFrame([{"row_idx": -1, "id": "a", "source": "", "title": "", "abstract": "", "sources": [], "s2fieldsofstudy": []}])
    _expect_raises(ValueError, lambda: p2.ingest_corpus(FakeCol(), bad_df, np.zeros((1, 4), dtype=np.float32)), "Out-of-bounds")
    dup_df = pd.DataFrame([
        {"row_idx": 0, "id": "a", "source": "", "title": "", "abstract": "", "sources": [], "s2fieldsofstudy": []},
        {"row_idx": 0, "id": "b", "source": "", "title": "", "abstract": "", "sources": [], "s2fieldsofstudy": []},
    ])
    _expect_raises(ValueError, lambda: p2.ingest_corpus(FakeCol(), dup_df, np.zeros((2, 4), dtype=np.float32)), "Duplicate row_idx")


def test_runner_and_analyzer_guards() -> None:
    gt = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    assert abs(p3._recall_at_k([5] * 10, gt, 10) - 0.1) < 1e-9
    assert abs(p3._recall_at_k([5, 6, 99, 98, 97], np.array([5, 6, -1, -1, -1]), 5) - 1.0) < 1e-9
    assert p3._recall_at_k([1, 2], np.array([-1, -1]), 2) == 0.0
    _expect_raises(ValueError, lambda: p3._measure_qps(None, [[1.0]], gt[:1], 0, 1, 10))
    _expect_raises(ValueError, lambda: p3._measure_qps(None, [[1.0]], gt[:1], 1, 1, 0))

    # Duplicate (run_name, config) append must fail loudly.
    with tempfile.TemporaryDirectory() as td:
        csv_p = Path(td) / "dup.csv"
        row = {col: "" for col in p3.CSV_COLUMNS}
        row["run_name"], row["config"] = "r1", "baseline"
        p3._append_csv_rows(csv_p, [row])
        _expect_raises(ValueError, lambda: p3._append_csv_rows(csv_p, [row]), "already contains")

    # Analyzer renders real Tier 1 report cleanly with integer Queries Timed.
    md = p4.build_report(ROOT / "results/tier1_1k_benchmark.csv", ROOT / "data/tier1_1k")
    assert "| 400 |" in md
    assert "| 400.0 |" not in md


def test_fetch_tier2_and_heldout() -> None:
    # peS2o mapping: valid row, missing abstract paragraph, short abstract, empty FOS.
    valid_raw = {
        "id": "999",
        "source": "pes2o/s2orc",
        "text": "Great Paper Title\n\n" + ("Scientific abstract sentence. " * 10),
        "metadata": {
            "s2fieldsofstudy": ["Computer Science", None],
            "pdf_src": "Arxiv",
            "oa_status": "GOLD",
            "oa_license": "CCBY",
            "year": 2024,
        },
    }
    mapped = p0.map_pes2o_row(valid_raw, min_chars=50, max_chars=200, require_fos=True)
    assert mapped is not None
    assert mapped["title"] == "Great Paper Title"
    assert len(mapped["abstract"]) <= 200
    assert mapped["s2fieldsofstudy"] == ["Computer Science"]
    assert mapped["sources"] == ["Arxiv", "GOLD", "CCBY"]
    assert mapped["payload"] == {"year": 2024}

    assert p0.map_pes2o_row({**valid_raw, "text": "Only one block"}, min_chars=10) is None
    assert p0.map_pes2o_row({**valid_raw, "metadata": {"s2fieldsofstudy": []}}, require_fos=True) is None
    assert p0.map_pes2o_row({**valid_raw, "id": ""}, min_chars=10) is None

    # OpenScholar mapping + synthetic selectivity buckets hit ~50% / ~10% / ~1% deterministically.
    os_row = p0.map_openscholar_row({"id": "1", "doc_id": "d1", "text": "A" * 200})
    assert os_row is not None and os_row["sources"] == p0._synthetic_buckets("d1")
    counts = {"sel_50": 0, "sel_10": 0, "sel_01": 0}
    n_ids = 10_000
    for i in range(n_ids):
        for tag in p0._synthetic_buckets(f"doc_{i}"):
            counts[tag] += 1
    assert 0.47 < counts["sel_50"] / n_ids < 0.53, counts
    assert 0.08 < counts["sel_10"] / n_ids < 0.12, counts
    assert 0.005 < counts["sel_01"] / n_ids < 0.015, counts

    # Held-out query leakage guard must fail loudly on even 1 overlapping ID.
    with tempfile.TemporaryDirectory() as td:
        qf = Path(td) / "q.jsonl"
        qf.write_text(
            json.dumps({"id": "10", "title": "T", "abstract": "A."}) + "\n"
            + json.dumps({"id": "20", "title": "T2", "abstract": "A2."}) + "\n",
            encoding="utf-8",
        )
        _expect_raises(ValueError, lambda: p1.load_heldout_queries(qf, {"10", "99"}), "leakage")
        ok = p1.load_heldout_queries(qf, {"99", "100"})
        assert len(ok) == 2 and all(q["query_type"] == "held_out" and q["target_idx"] == -1 for q in ok)


def test_parquet_corpus_loader() -> None:
    pq_path = ROOT / "cs_pes2o_10500.parquet"
    if not pq_path.is_file():
        return
    rows = p1.load_corpus(pq_path)
    assert len(rows) == 10_500
    assert rows[0]["row_idx"] == 0 and rows[-1]["row_idx"] == 10_499
    # Regression guard: Parquet list columns decode as numpy.ndarray, never drop them to [].
    assert len(rows[0]["sources"]) > 0
    assert len(rows[0]["s2fieldsofstudy"]) > 0
    assert rows[0]["payload"] == {}
    rep = p1.audit_data(rows, targets=(0.50, 0.10, 0.01), min_count=50)
    assert len(rep["selected_filters"]) == 3
    assert all(b["count"] >= 50 for b in rep["selected_filters"])


def main() -> None:
    tests = [
        test_load_jsonl_adversarial,
        test_audit_data_adversarial,
        test_build_queries_adversarial,
        test_ground_truth_property_fuzz,
        test_weaviate_utils_guards,
        test_runner_and_analyzer_guards,
        test_fetch_tier2_and_heldout,
        test_parquet_corpus_loader,
    ]
    for fn in tests:
        fn()
        print(f"PASS  {fn.__name__}")
    print(f"\nALL {len(tests)} ADVERSARIAL TEST SUITES PASSED (including 50 randomized FAISS==NumPy fuzz trials).")


if __name__ == "__main__":
    main()
