"""Unit tests for asr_bench.metrics.robustness."""
from __future__ import annotations

from asr_bench.metrics.robustness import compute_degradation_curve


class TestDegradationCurve:
    def test_empty_input(self):
        c = compute_degradation_curve([], axis_field="snr_db")
        assert c.points == []
        assert c.axis_name == "snr_db"

    def test_groups_correctly(self):
        rows = [
            {"snr_db": 20.0, "cer": 0.05},
            {"snr_db": 20.0, "cer": 0.07},
            {"snr_db": 10.0, "cer": 0.15},
            {"snr_db": 5.0,  "cer": 0.30},
        ]
        c = compute_degradation_curve(rows, axis_field="snr_db")
        assert len(c.points) == 3
        # Sorted ascending by axis
        assert [p[0] for p in c.points] == [5.0, 10.0, 20.0]

    def test_mean_and_count(self):
        rows = [
            {"snr_db": 20.0, "cer": 0.04},
            {"snr_db": 20.0, "cer": 0.06},   # mean = 0.05, n = 2
        ]
        c = compute_degradation_curve(rows, axis_field="snr_db")
        _, mean, _, n = c.points[0]
        assert mean == 0.05
        assert n == 2

    def test_skips_malformed_rows(self):
        rows = [
            {"snr_db": 10.0, "cer": 0.1},
            {"snr_db": "invalid", "cer": 0.2},   # type error
            {"snr_db": 10.0},                    # missing metric
            {"cer": 0.3},                        # missing axis
        ]
        c = compute_degradation_curve(rows, axis_field="snr_db")
        # Only the first row survives.
        assert len(c.points) == 1
        assert c.points[0][3] == 1

    def test_to_dict_roundtrip(self):
        rows = [{"snr_db": 5.0, "cer": 0.2}, {"snr_db": 10.0, "cer": 0.1}]
        c = compute_degradation_curve(rows, axis_field="snr_db", axis_unit="dB")
        d = c.to_dict()
        assert d["axis_name"] == "snr_db"
        assert d["axis_unit"] == "dB"
        assert d["metric"] == "cer"
        assert len(d["points"]) == 2
