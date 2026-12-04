"""Tests for the pure parsing and normalization helpers of the control-flow probe."""

import math

import pytest

pd = pytest.importorskip("pandas")

from tmll.assistant.control_flow_probe import (  # noqa: E402
    _integer,
    _normalize_futex_row,
    _normalize_syscall_row,
    canonical_state,
    normalized_token,
    parse_thread_entry_name,
    style_tokens,
)


class TestTokens:
    def test_normalized_token(self):
        assert normalized_token("Wait-Blocked") == "WAIT BLOCKED"
        assert normalized_token(None) == ""
        assert normalized_token(float("nan")) == ""

    def test_style_tokens_reads_preferred_keys_and_nested(self):
        style = {"parentKey": "WAIT_BLOCKED", "values": {"name": "inner"}, "ignored": "x"}
        assert style_tokens(style) == ["WAIT_BLOCKED", "inner"]

    def test_style_tokens_other_types(self):
        assert style_tokens("RUN") == ["RUN"]
        assert style_tokens(None) == []
        assert style_tokens(math.nan) == []
        assert style_tokens(7) == ["7"]


class TestCanonicalState:
    @pytest.mark.parametrize(
        "style, expected",
        [
            ("NOT ALIVE", "NOT_ALIVE"),
            ("WAIT_BLOCKED", "BLOCKED"),
            ("WAIT_FOR_CPU", "RUNNABLE_WAITING_FOR_CPU"),
            ("RUNNABLE", "RUNNABLE_WAITING_FOR_CPU"),
            ("SYSCALL", "RUNNING_SYSTEM_CALL"),
            ("USERMODE", "RUNNING_USER_MODE"),
            ("INTERRUPTED", "INTERRUPTED"),
            ("WAIT_FORK", "WAITING_FOR_FORK"),
            ("ZOMBIE", "ZOMBIE"),
            ("EXIT", "EXITED"),
        ],
    )
    def test_from_style(self, style, expected):
        assert canonical_state(None, {"parentKey": style}) == expected

    def test_bare_running_depends_on_whether_a_syscall_label_exists(self):
        assert canonical_state("read", "RUNNING") == "RUNNING_SYSTEM_CALL"
        assert canonical_state("", "RUNNING") == "RUNNING_USER_MODE"

    def test_label_used_when_style_is_uninformative(self):
        assert canonical_state("Wait CPU", None) == "RUNNABLE_WAITING_FOR_CPU"

    def test_unknown(self):
        assert canonical_state("gibberish", None) == "UNKNOWN"


class TestThreadEntryName:
    def test_parses_name_tid_pid_ppid(self):
        assert parse_thread_entry_name("worker-2 159975 159971 1") == ("worker-2", 159975, 159971, 1)

    def test_name_may_contain_spaces(self):
        assert parse_thread_entry_name("my thread 5 4 3") == ("my thread", 5, 4, 3)

    @pytest.mark.parametrize("bad", ["worker", "worker 1 2", "", "a b c d"])
    def test_rejects_other_formats(self, bad):
        assert parse_thread_entry_name(bad) is None


class TestRowNormalization:
    def test_integer_strips_separators(self):
        assert _integer(" 1,234,567 ") == 1234567

    def test_syscall_row(self):
        row = {"index": 3, "values": {
            "TID": "100", "Timestamp ns": "1,000", "Duration": "2,500,000",
            "System Call": "read", "Return value": "0", "Component": "c", "File": "f",
        }}
        tid, normalized = _normalize_syscall_row(row)
        assert tid == 100
        assert normalized["start_timestamp_ns"] == 1000
        assert normalized["end_timestamp_exclusive_ns"] == 2_501_000
        assert normalized["duration_ms"] == 2.5
        assert normalized["system_call"] == "read"
        assert normalized["table_index"] == 3

    def test_syscall_row_with_bad_numbers_is_dropped(self):
        assert _normalize_syscall_row({"values": {"TID": "x", "Timestamp ns": "1", "Duration": "1"}}) is None
        assert _normalize_syscall_row({"values": {}}) is None

    def test_futex_row(self):
        row = {"index": 1, "values": {
            "Content": "uaddr=0x7f00, name=worker-2, thread=159975",
            "Timestamp ns": "10", "Duration": "40,000,000", "Name": "WAIT", "Trace": "t",
        }}
        tid, normalized = _normalize_futex_row(row)
        assert tid == 159975
        assert normalized["futex_uaddr"] == "0x7f00"
        assert normalized["thread_name"] == "worker-2"
        assert normalized["event_type"] == "WAIT"
        assert normalized["duration_ms"] == 40.0

    def test_futex_row_without_matching_content_is_dropped(self):
        assert _normalize_futex_row({"values": {"Content": "nothing here"}}) is None
