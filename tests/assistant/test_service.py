"""Tests for the assistant service's pure summarizers (no Trace Server needed)."""

import pytest

pytest.importorskip("loguru")
pytest.importorskip("chromadb")
pytest.importorskip("sentence_transformers")

from tmll.assistant.service import (  # noqa: E402
    classify_dominant_syscalls,
    duration_by_state,
    longest_blocked_intervals,
    summarize_futex_contention,
    summarize_syscall_frequency,
)

S = 1_000_000_000


def _syscall(name, start_ns, duration_ns):
    return {
        "system_call": name,
        "start_timestamp_ns": start_ns,
        "end_timestamp_exclusive_ns": start_ns + duration_ns,
        "duration_ns": duration_ns,
    }


def _futex(event, duration_ns, uaddr="0xa", name="w"):
    return {
        "event_type": event,
        "duration_ns": duration_ns,
        "duration_ms": round(duration_ns / 1e6, 3),
        "futex_uaddr": uaddr,
        "thread_name": name,
    }


class TestSyscallFrequency:
    def test_no_rows(self):
        assert summarize_syscall_frequency({"rows": []})["available"] is False

    def test_counts_rates_and_ordering(self):
        rows = [_syscall("read", i * S // 10, 1_000) for i in range(10)] + [_syscall("write", 0, 2_000)]
        result = summarize_syscall_frequency({"rows": rows})
        assert result["total_call_count"] == 11
        assert [s["system_call"] for s in result["by_syscall"]] == ["read", "write"]
        read = result["by_syscall"][0]
        assert read["call_count"] == 10
        assert read["avg_duration_us"] == 1.0

    def test_truncated_scan_is_flagged(self):
        result = summarize_syscall_frequency(
            {"rows": [_syscall("read", 0, 1)], "scan_complete": False, "scanned_rows": 5, "max_rows": 5}
        )
        assert result["table_scan_complete"] is False
        assert result["table_rows_scanned"] == 5

    def test_missing_name_is_unknown(self):
        row = _syscall("x", 0, 1)
        row["system_call"] = None
        assert summarize_syscall_frequency({"rows": [row]})["by_syscall"][0]["system_call"] == "unknown"


class TestClassifyDominantSyscalls:
    def _freq(self, *names):
        return {"available": True, "by_syscall": [{"system_call": n} for n in names]}

    def test_unavailable_or_unmatched_is_none(self):
        assert classify_dominant_syscalls({"available": False}) is None
        assert classify_dominant_syscalls(self._freq("getpid")) is None

    def test_matches_categories(self):
        assert classify_dominant_syscalls(self._freq("futex")) == "futex_contention"
        assert classify_dominant_syscalls(self._freq("recvfrom")) == "cross_host_messaging"
        assert classify_dominant_syscalls(self._freq("pread64")) == "disk_io"


class TestFutexContention:
    def test_no_rows(self):
        assert summarize_futex_contention({"rows": []})["available"] is False

    def test_only_waits_count_as_blocking_time(self):
        rows = [_futex("WAIT", 40_000_000), _futex("WAIT", 2_000_000, uaddr="0xb"), _futex("WAKE", 100), _futex("WAKE_OP", 100)]
        result = summarize_futex_contention({"rows": rows})
        assert result["wait_count"] == 2
        assert result["wake_count"] == 2
        assert result["total_wait_ms"] == 42.0
        assert result["longest_wait_ms"] == 40.0
        assert result["longest_wait_uaddr"] == "0xa"
        assert result["distinct_lock_addresses"] == 2

    def test_sub_microsecond_waits_are_not_rounded_away(self):
        rows = [_futex("WAIT", 400) for _ in range(5000)]
        assert summarize_futex_contention({"rows": rows})["total_wait_ms"] == 2.0

    def test_wakes_only(self):
        result = summarize_futex_contention({"rows": [_futex("WAKE", 5)]})
        assert result["wait_count"] == 0 and result["longest_wait_ms"] == 0.0
        assert result["longest_wait_uaddr"] is None


class TestControlFlowSummaries:
    def test_duration_by_state(self):
        result = {"state_summary": [{"state": "BLOCKED", "duration_ns": 5}, {"state": "RUNNING_USER_MODE", "duration_ns": 2}]}
        assert duration_by_state(result) == {"BLOCKED": 5, "RUNNING_USER_MODE": 2}

    def test_longest_blocked_intervals_ranked_and_limited(self):
        def blocked(start, duration):
            return {"state": "BLOCKED", "start_timestamp_ns": start, "end_timestamp_exclusive_ns": start + duration, "duration_ns": duration}

        result = {"intervals": [
            blocked(0, 1_000_000), blocked(10, 3_000_000), blocked(20, 3_000_000),
            {"state": "RUNNING_USER_MODE", "start_timestamp_ns": 0, "end_timestamp_exclusive_ns": 99, "duration_ns": 99_000_000},
        ]}
        top = longest_blocked_intervals(result, limit=2)
        assert [(t["rank"], t["start_timestamp_ns"]) for t in top] == [(1, 10), (2, 20)]  # ties: earlier first
        assert top[0]["duration_ms"] == 3.0
