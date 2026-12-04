"""Tests for tmll.assistant.cache: derived-result caching, per-TID table scans, invalidation."""

import sqlite3

import pytest

from tmll.assistant import cache as cache_module
from tmll.assistant.cache import TraceCache


@pytest.fixture
def cache(tmp_path):
    return TraceCache(tmp_path / "cache" / "tmll.sqlite")


def _row(start, duration, **extra):
    return {
        "start_timestamp_ns": start,
        "duration_ns": duration,
        "end_timestamp_exclusive_ns": start + duration,
        "duration_ms": round(duration / 1e6, 3),
        **extra,
    }


def test_source_hash_covers_files_that_exist():
    """The version hashes must name real files (a renamed module breaks import)."""
    assert len(cache_module.RAW_VERSION) == 12
    assert len(cache_module.DERIVED_VERSION) == 12
    assert cache_module.RAW_VERSION != cache_module.DERIVED_VERSION


def test_source_hash_changes_with_content(tmp_path):
    a, b = tmp_path / "a.py", tmp_path / "b.py"
    a.write_text("x = 1")
    b.write_text("x = 2")
    assert cache_module._source_hash([a]) != cache_module._source_hash([b])
    assert cache_module._source_hash([a]) == cache_module._source_hash([a])


class TestDisabledCache:
    def test_every_call_computes(self):
        cache = TraceCache(None)
        calls = []
        assert not cache.enabled
        for _ in range(2):
            value, cached = cache.get_or_compute("fp", "ns", {"a": 1}, lambda: calls.append(1) or 7)
            assert (value, cached) == (7, False)
        assert len(calls) == 2

    def test_no_table_rows_or_stats(self):
        cache = TraceCache(None)
        assert cache.table_rows_for_tid("fp", "syscall", 1, 10) is None
        assert cache.stats() == {"enabled": False}
        cache.clear()  # must not raise


class TestGetOrCompute:
    def test_second_call_is_served_from_cache(self, cache):
        calls = []

        def compute():
            calls.append(1)
            return {"answer": [1, 2, 3]}

        first = cache.get_or_compute("fp", "analysis", {"tid": 5}, compute)
        second = cache.get_or_compute("fp", "analysis", {"tid": 5}, compute)
        assert first == ({"answer": [1, 2, 3]}, False)
        assert second == ({"answer": [1, 2, 3]}, True)
        assert len(calls) == 1

    def test_params_fingerprint_and_namespace_separate_entries(self, cache):
        cache.get_or_compute("fp", "ns", {"tid": 1}, lambda: "one")
        assert cache.get_or_compute("fp", "ns", {"tid": 2}, lambda: "two") == ("two", False)
        assert cache.get_or_compute("other", "ns", {"tid": 1}, lambda: "x") == ("x", False)
        assert cache.get_or_compute("fp", "ns2", {"tid": 1}, lambda: "y") == ("y", False)
        assert cache.get_or_compute("fp", "ns", {"tid": 1}, lambda: "z") == ("one", True)

    def test_param_order_does_not_matter(self, cache):
        cache.get_or_compute("fp", "ns", {"a": 1, "b": 2}, lambda: "v")
        assert cache.get_or_compute("fp", "ns", {"b": 2, "a": 1}, lambda: "w") == ("v", True)

    def test_persists_across_instances(self, tmp_path):
        path = tmp_path / "c.sqlite"
        TraceCache(path).get_or_compute("fp", "ns", {}, lambda: [1])
        assert TraceCache(path).get_or_compute("fp", "ns", {}, lambda: [2]) == ([1], True)

    def test_new_analysis_code_does_not_reuse_old_results(self, cache, monkeypatch):
        cache.get_or_compute("fp", "ns", {}, lambda: "old")
        monkeypatch.setattr(cache_module, "DERIVED_VERSION", "different-code")
        assert cache.get_or_compute("fp", "ns", {}, lambda: "new") == ("new", False)

    def test_exception_in_compute_is_not_cached(self, cache):
        with pytest.raises(RuntimeError):
            cache.get_or_compute("fp", "ns", {}, lambda: (_ for _ in ()).throw(RuntimeError("boom")))
        assert cache.get_or_compute("fp", "ns", {}, lambda: "ok") == ("ok", False)


class TestTableScan:
    def _scan(self, cache, rows, complete=True, max_rows=100, scanned=None):
        writer = cache.begin_table_scan("fp", "syscall")
        writer.add(rows)
        writer.finish(scanned_rows=scanned if scanned is not None else len(rows),
                      complete=complete, max_rows=max_rows)

    def test_rows_are_grouped_by_tid(self, cache):
        self._scan(cache, [
            (10, _row(100, 5, system_call="read")),
            (11, _row(110, 7, system_call="write")),
            (10, _row(200, 9, system_call="close")),
        ])
        result = cache.table_rows_for_tid("fp", "syscall", 10, max_rows=100)
        assert result["scan_complete"] is True
        assert result["scanned_rows"] == 3
        assert [r["system_call"] for r in result["rows"]] == ["read", "close"]
        assert cache.table_rows_for_tid("fp", "syscall", 11, 100)["rows"][0]["system_call"] == "write"

    def test_derived_fields_are_rebuilt_on_read(self, cache):
        self._scan(cache, [(1, _row(1_000, 2_500_000, system_call="read"))])
        row = cache.table_rows_for_tid("fp", "syscall", 1, 100)["rows"][0]
        assert row["end_timestamp_exclusive_ns"] == 1_000 + 2_500_000
        assert row["duration_ms"] == 2.5

    def test_unknown_tid_returns_empty_rows_not_none(self, cache):
        self._scan(cache, [(1, _row(0, 1))])
        result = cache.table_rows_for_tid("fp", "syscall", 999, 100)
        assert result is not None and result["rows"] == []

    def test_missing_scan_returns_none(self, cache):
        assert cache.table_rows_for_tid("fp", "syscall", 1, 100) is None
        self._scan(cache, [(1, _row(0, 1))])
        assert cache.table_rows_for_tid("other", "syscall", 1, 100) is None
        assert cache.table_rows_for_tid("fp", "futex", 1, 100) is None

    def test_truncated_scan_only_serves_requests_it_covers(self, cache):
        self._scan(cache, [(1, _row(0, 1))], complete=False, max_rows=50)
        assert cache.table_rows_for_tid("fp", "syscall", 1, max_rows=50) is not None
        assert cache.table_rows_for_tid("fp", "syscall", 1, max_rows=10) is not None
        assert cache.table_rows_for_tid("fp", "syscall", 1, max_rows=51) is None

    def test_complete_scan_serves_any_limit(self, cache):
        self._scan(cache, [(1, _row(0, 1))], complete=True, max_rows=50)
        assert cache.table_rows_for_tid("fp", "syscall", 1, max_rows=10**9) is not None

    def test_rescan_replaces_previous_rows(self, cache):
        self._scan(cache, [(1, _row(0, 1, system_call="old"))])
        self._scan(cache, [(1, _row(0, 1, system_call="new"))])
        rows = cache.table_rows_for_tid("fp", "syscall", 1, 100)["rows"]
        assert [r["system_call"] for r in rows] == ["new"]

    def test_scan_from_other_probe_version_is_ignored(self, cache, monkeypatch):
        self._scan(cache, [(1, _row(0, 1))])
        monkeypatch.setattr(cache_module, "RAW_VERSION", "other-normalization")
        assert cache.table_rows_for_tid("fp", "syscall", 1, 100) is None

    def test_tids_colliding_in_one_spill_bucket_stay_separate(self, cache):
        a, b = 3, 3 + cache_module._SPILL_BUCKETS
        self._scan(cache, [(a, _row(0, 1, system_call="a")), (b, _row(0, 1, system_call="b"))])
        assert cache.table_rows_for_tid("fp", "syscall", a, 100)["rows"][0]["system_call"] == "a"
        assert cache.table_rows_for_tid("fp", "syscall", b, 100)["rows"][0]["system_call"] == "b"

    def test_nothing_visible_until_finish(self, cache):
        writer = cache.begin_table_scan("fp", "syscall")
        writer.add([(1, _row(0, 1))])
        assert cache.table_rows_for_tid("fp", "syscall", 1, 100) is None
        writer.finish(1, True, 100)
        assert cache.table_rows_for_tid("fp", "syscall", 1, 100) is not None

    def test_temp_spill_directory_is_removed(self, cache):
        before = set(cache.path.parent.iterdir())
        self._scan(cache, [(1, _row(0, 1))])
        assert set(cache.path.parent.iterdir()) == before

    def test_abort_discards_scan_and_spill(self, cache):
        before = set(cache.path.parent.iterdir())
        writer = cache.begin_table_scan("fp", "syscall")
        writer.add([(1, _row(0, 1))])
        writer.abort()
        assert cache.table_rows_for_tid("fp", "syscall", 1, 100) is None
        assert set(cache.path.parent.iterdir()) == before

    def test_empty_add_is_a_noop(self, cache):
        writer = cache.begin_table_scan("fp", "syscall")
        writer.add([])
        writer.finish(0, True, 100)
        assert cache.table_rows_for_tid("fp", "syscall", 1, 100)["rows"] == []


class TestMaintenance:
    def test_stats_report_results_and_scans(self, cache):
        cache.get_or_compute("fp", "analysis", {}, lambda: 1)
        writer = cache.begin_table_scan("fp", "futex")
        writer.add([(1, _row(0, 1))])
        writer.finish(1, True, 10)
        stats = cache.stats()
        assert stats["enabled"] is True
        assert stats["results_by_namespace"] == {"analysis": 1}
        assert stats["table_scans"] == [{
            "fingerprint": "fp", "kind": "futex", "scanned_rows": 1,
            "stored_rows": 1, "complete": True,
        }]
        assert stats["size_bytes"] > 0

    def test_clear_one_fingerprint_keeps_others(self, cache):
        cache.get_or_compute("a", "ns", {}, lambda: 1)
        cache.get_or_compute("b", "ns", {}, lambda: 2)
        cache.clear("a")
        assert cache.get_or_compute("a", "ns", {}, lambda: 9) == (9, False)
        assert cache.get_or_compute("b", "ns", {}, lambda: 9) == (2, True)

    def test_clear_all_empties_every_table(self, cache):
        cache.get_or_compute("a", "ns", {}, lambda: 1)
        writer = cache.begin_table_scan("a", "syscall")
        writer.add([(1, _row(0, 1))])
        writer.finish(1, True, 10)
        cache.clear()
        with sqlite3.connect(cache.path) as db:
            for table in ("results", "table_scans", "tid_rows"):
                assert db.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0


class _Response:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class TestFingerprint:
    def _patch_server(self, monkeypatch, traces, counter=None):
        def fake_get(url, timeout):
            if counter is not None:
                counter.append(url)
            return _Response({"traces": [{"path": str(p)} for p in traces]})

        monkeypatch.setattr(cache_module.requests, "get", fake_get)

    def test_changes_when_trace_file_changes(self, cache, tmp_path, monkeypatch):
        trace = tmp_path / "trace"
        trace.mkdir()
        (trace / "chan_0").write_bytes(b"1234")
        self._patch_server(monkeypatch, [trace])
        first = cache.fingerprint("h", 1, "exp")

        (trace / "chan_0").write_bytes(b"12345678")  # re-captured in place
        cache._fingerprints.clear()  # skip the short-lived memo
        assert cache.fingerprint("h", 1, "exp") != first

    def test_independent_of_experiment_id(self, cache, tmp_path, monkeypatch):
        trace = tmp_path / "trace"
        trace.mkdir()
        (trace / "chan_0").write_bytes(b"x")
        self._patch_server(monkeypatch, [trace])
        assert cache.fingerprint("h", 1, "uuid-1") == cache.fingerprint("h", 1, "uuid-2")

    def test_is_memoized_for_a_few_seconds(self, cache, tmp_path, monkeypatch):
        trace = tmp_path / "trace"
        trace.mkdir()
        (trace / "chan_0").write_bytes(b"x")
        urls = []
        self._patch_server(monkeypatch, [trace], urls)
        cache.fingerprint("h", 1, "exp")
        cache.fingerprint("h", 1, "exp")
        assert len(urls) == 1
