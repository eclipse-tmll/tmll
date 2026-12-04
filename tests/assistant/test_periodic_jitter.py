"""Tests for tmll.assistant.periodic_jitter: activation detection, gap classification, series stats."""

import pytest

pytest.importorskip("loguru")
pytest.importorskip("scipy")

from tmll.assistant.periodic_jitter import (  # noqa: E402
    _classify_gap,
    _gap_state_breakdown,
    _running_ns,
    detect_periodic_jitter_anomalies,
    detect_series_anomalies,
)

MS = 1_000_000


def _interval(state, start_ms, end_ms):
    return {
        "state": state,
        "start_timestamp_ns": start_ms * MS,
        "end_timestamp_exclusive_ns": end_ms * MS,
    }


def _periodic_thread(periods_ms, run_ms=1):
    """BLOCKED -> WAITING -> RUNNING cycles whose wake-ups are periods_ms apart."""
    intervals, wake = [], 0
    for period in [0, *periods_ms]:
        wake += period
        intervals.append(_interval("BLOCKED", wake - 2 if wake >= 2 else 0, wake - 1 if wake >= 1 else 0))
        intervals.append(_interval("RUNNABLE_WAITING_FOR_CPU", wake - 1, wake))
        intervals.append(_interval("RUNNING_USER_MODE", wake, wake + run_ms))
    return {"tid": 42, "intervals": intervals}


class TestGapStateBreakdown:
    def test_clips_intervals_to_the_window(self):
        intervals = [_interval("BLOCKED", 0, 10), _interval("RUNNING_USER_MODE", 10, 20)]
        assert _gap_state_breakdown(intervals, 5 * MS, 15 * MS) == {
            "BLOCKED": 5 * MS,
            "RUNNING_USER_MODE": 5 * MS,
        }

    def test_ignores_intervals_outside_the_window(self):
        intervals = [_interval("BLOCKED", 0, 5), _interval("BLOCKED", 20, 30)]
        assert _gap_state_breakdown(intervals, 5 * MS, 20 * MS) == {}

    def test_missing_state_is_unknown(self):
        interval = {"start_timestamp_ns": 0, "end_timestamp_exclusive_ns": 10}
        assert _gap_state_breakdown([interval], 0, 10) == {"UNKNOWN": 10}


class TestClassifyGap:
    @pytest.mark.parametrize(
        "breakdown, kind",
        [
            ({"BLOCKED": 80, "RUNNING_USER_MODE": 20}, "blocked"),
            ({"RUNNABLE_WAITING_FOR_CPU": 60, "BLOCKED": 40}, "waiting_for_cpu"),
            ({"RUNNING_USER_MODE": 30, "RUNNING_SYSTEM_CALL": 30, "BLOCKED": 40}, "running"),
            ({"BLOCKED": 40, "RUNNABLE_WAITING_FOR_CPU": 30, "RUNNING_USER_MODE": 30}, "mixed"),
            ({}, "mixed"),
        ],
    )
    def test_kind_is_the_state_taking_at_least_half(self, breakdown, kind):
        assert _classify_gap(breakdown)["gap_kind"] == kind

    def test_percentages_sum_to_100(self):
        percent = _classify_gap({"BLOCKED": 1, "RUNNING_USER_MODE": 3})["gap_state_percent"]
        assert percent == {"BLOCKED": 25.0, "RUNNING_USER_MODE": 75.0}

    def test_running_ns_counts_all_running_states(self):
        assert _running_ns({"RUNNING_USER_MODE": 2, "RUNNING_SYSTEM_CALL": 3, "BLOCKED": 9}) == 5


class TestDetectPeriodicJitter:
    def test_too_few_activations_is_unavailable(self):
        result = detect_periodic_jitter_anomalies(_periodic_thread([10]))
        assert result["available"] is False

    def test_short_series_is_unavailable_rather_than_raising(self):
        """TMLL's z-score strategy raises on fewer than 10 points."""
        result = detect_periodic_jitter_anomalies(_periodic_thread([10] * 8))
        assert result["available"] is False
        assert "at least 11" in result["reason"]

    def test_empty_intervals_is_unavailable(self):
        assert detect_periodic_jitter_anomalies({"intervals": []})["available"] is False

    def test_preemption_fragments_are_not_activations(self):
        """RUNNING chopped by RUNNABLE_WAITING is one cycle, not several."""
        intervals = []
        for wake in range(10, 10 + 10 * 20, 10):
            intervals += [
                _interval("BLOCKED", wake - 2, wake - 1),
                _interval("RUNNABLE_WAITING_FOR_CPU", wake - 1, wake),
                _interval("RUNNING_USER_MODE", wake, wake + 1),
                _interval("RUNNABLE_WAITING_FOR_CPU", wake + 1, wake + 2),  # preempted
                _interval("RUNNING_USER_MODE", wake + 2, wake + 3),
            ]
        result = detect_periodic_jitter_anomalies({"intervals": intervals})
        assert result["activation_count"] == 20

    def test_period_and_median_expected_period(self):
        result = detect_periodic_jitter_anomalies(_periodic_thread([10] * 20))
        assert result["available"] is True
        assert result["expected_period_ms"] == pytest.approx(10.0)
        assert result["longest_period_ms"] == pytest.approx(10.0)
        assert result["anomaly_count"] == 0
        assert result["tid"] == 42

    def test_explicit_expected_period_wins(self):
        result = detect_periodic_jitter_anomalies(
            _periodic_thread([10] * 20), expected_period_ns=5 * MS
        )
        assert result["expected_period_ns"] == 5 * MS

    def test_isolated_late_cycle_is_flagged_on_a_clean_signal(self):
        """A clean signal ties at its minimum; the direct z-score fallback must still catch the spike."""
        periods = [10] * 40
        periods[20] = 100
        result = detect_periodic_jitter_anomalies(_periodic_thread(periods))
        assert result["anomaly_count"] == 1
        anomaly = result["anomalies"][0]
        assert anomaly["observed_period_ms"] == pytest.approx(100.0)
        assert anomaly["delay_ms"] == pytest.approx(90.0)
        assert anomaly["delay_factor"] == pytest.approx(10.0)
        assert anomaly["local_size"].startswith("major")
        assert result["late_cycles_by_size"] == {"major": 1, "noticeable": 0, "small": 0}
        assert result["fallback_used"] is True
        assert result["fallback_reason"]

    def test_anomaly_window_spans_the_gap(self):
        periods = [10] * 40
        periods[20] = 100
        anomaly = detect_periodic_jitter_anomalies(_periodic_thread(periods))["anomalies"][0]
        assert anomaly["gap_end_timestamp_ns"] - anomaly["gap_start_timestamp_ns"] == 100 * MS
        assert anomaly["activation_timestamp_ns"] == anomaly["gap_end_timestamp_ns"]
        assert anomaly["expected_activation_timestamp_ns"] == anomaly["gap_start_timestamp_ns"] + 10 * MS

    def test_anomalies_sorted_by_delay_descending(self):
        periods = [10] * 60
        periods[10], periods[30] = 80, 200
        delays = [
            a["delay_ns"]
            for a in detect_periodic_jitter_anomalies(_periodic_thread(periods), zscore_threshold=2.0)["anomalies"]
        ]
        assert delays == sorted(delays, reverse=True) and len(delays) == 2

    def test_longest_cycle_reported_even_when_not_flagged(self):
        result = detect_periodic_jitter_anomalies(_periodic_thread([10, 11, 10, 12] * 5))
        assert result["longest_period_ms"] == pytest.approx(12.0)


class TestDetectSeriesAnomalies:
    @pytest.mark.parametrize("count", [0, 2, 3, 9])
    def test_fewer_than_ten_values_is_unavailable_not_an_error(self, count):
        result = detect_series_anomalies([1.0 + i % 3 for i in range(count)])
        assert result["available"] is False and f"{count} value" in result["reason"]

    def test_constant_series_has_no_anomalies(self):
        result = detect_series_anomalies([20.0] * 30)
        assert result["available"] is True
        assert result["anomaly_count"] == 0
        assert result["median_ms"] == result["min_ms"] == result["max_ms"] == 20.0
        assert result["stdev_ms"] == 0.0

    def test_spike_is_flagged_with_its_position_and_timestamp(self):
        values = [10.0] * 40 + [500.0]
        stamps = [i * 1_000 for i in range(41)]
        result = detect_series_anomalies(values, stamps)
        assert result["anomaly_count"] == 1
        assert result["anomalies"][0] == {"index": 40, "value_ms": 500.0, "timestamp_ns": 40_000}
        assert result["max_ms"] == 500.0

    def test_mismatched_timestamps_fall_back_to_indices(self):
        result = detect_series_anomalies([10.0] * 40 + [500.0], timestamps_ns=[1, 2])
        assert result["anomalies"][0]["timestamp_ns"] == 40

    def test_stats(self):
        result = detect_series_anomalies([float(v) for v in range(1, 13)])
        assert result["count"] == 12
        assert result["mean_ms"] == 6.5
        assert result["median_ms"] == 6.5
        assert result["min_ms"] == 1.0 and result["max_ms"] == 12.0
