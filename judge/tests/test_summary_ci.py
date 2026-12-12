"""Bootstrap intervals on the board's latency figures."""

import json

import numpy as np
import pytest

from judge import build_manifest
from judge.summary import p50_gap_ci95, percentile_ci95


def _calls(center: float, n: int = 60, turns: int = 4, spread: float = 150.0,
           seed: int = 1) -> list[list[float]]:
    rng = np.random.default_rng(seed)
    return [list(center + rng.normal(0, spread, turns)) for _ in range(n)]


def test_interval_brackets_the_point_estimate():
    calls = _calls(1400)
    ci = percentile_ci95(calls)
    pooled = np.concatenate(calls)
    for p in (50, 95):
        lo, hi = ci[f"p{p}"]
        assert lo < np.percentile(pooled, p) < hi


def test_interval_is_reproducible():
    assert percentile_ci95(_calls(1400)) == percentile_ci95(_calls(1400))


def test_resampling_is_by_call_not_by_turn():
    """Turns that move together within a call carry less information than the
    same number of independent turns, so the interval must be wider."""
    rng = np.random.default_rng(2)
    shifts = rng.normal(0, 300, 50)
    clustered = [[1400 + s] * 4 for s in shifts]
    independent = [[v] for call in clustered for v in call]
    width = lambda ci: ci["p50"][1] - ci["p50"][0]  # noqa: E731
    assert width(percentile_ci95(clustered)) > 1.5 * width(percentile_ci95(independent))


def test_too_few_calls_gives_no_interval():
    assert percentile_ci95([[1000.0, 1100.0]]) == {}
    assert p50_gap_ci95([[1000.0]], _calls(1000)) == {}


def test_clear_gap_is_not_a_tie():
    gap = p50_gap_ci95(_calls(1600, seed=3), _calls(1300, seed=4))
    assert gap["gap_ms"] == pytest.approx(300, abs=40)
    assert gap["ci95_ms"][0] > 0
    assert gap["tied"] is False


def test_identical_runs_are_a_tie():
    gap = p50_gap_ci95(_calls(1400, seed=5), _calls(1400, seed=5))
    assert gap["gap_ms"] == 0
    assert gap["ci95_ms"][0] < 0 < gap["ci95_ms"][1]
    assert gap["tied"] is True


def _artifact(run_dir, i, onsets, call_discard=None):
    turns = [{"index": k, "ttfab_onset_ms": v, "discard_reason": None}
             for k, v in enumerate(onsets, start=1)]
    (run_dir / f"call-{i:03d}.json").write_text(json.dumps(
        {"result": {"call_id": f"call-{i:03d}", "turns": turns,
                    "discard_reason": call_discard}}))


def test_manifest_marks_the_tie_set(tmp_path, monkeypatch):
    data = tmp_path / "data"
    runs = data / "voice-runs"
    # "close" is "fast" shifted 10 ms: a real gap, far inside the noise.
    vendors = {"fast": _calls(1300, seed=1), "close": _calls(1310, seed=1),
               "slow": _calls(1700, seed=2)}
    snapshot = {"vendors": {}}
    for slug, calls in vendors.items():
        run_dir = runs / f"bench-{slug}"
        run_dir.mkdir(parents=True)
        for i, onsets in enumerate(calls):
            _artifact(run_dir, i, onsets)
        _artifact(run_dir, 999, [50.0] * 4, call_discard="dead_air")  # ignored
        p50 = float(np.percentile(np.concatenate(calls), 50))
        snapshot["vendors"][slug] = {"run_id": f"bench-{slug}",
                                     "report": {"ttfab_onset_ms": {"p50": p50}}}
    (data / "latest-voice.json").write_text(json.dumps(snapshot))
    monkeypatch.setattr(build_manifest, "ROOT", tmp_path)
    monkeypatch.setattr(build_manifest, "DATA", data)
    monkeypatch.setattr(build_manifest, "RUNS", runs)

    board = {row["provider_slug"]: row for row in build_manifest.build("t")["leaderboard"]}

    assert board["fast"]["rank"] == 1 and board["fast"]["tied_with_leader"] is True
    assert board["close"]["rank"] == 2
    assert board["close"]["p50_gap_to_leader_ms"] == pytest.approx(10)
    assert board["close"]["tied_with_leader"] is True
    assert board["slow"]["tied_with_leader"] is False
    assert board["slow"]["p50_gap_to_leader_ci95_ms"][0] > 0
    assert board["fast"]["tied_with_previous"] is None
    assert board["close"]["tied_with_previous"] is True
    assert board["slow"]["tied_with_previous"] is False


def test_manifest_finds_a_tie_below_the_leader(tmp_path, monkeypatch):
    """#2 and #3 tied with each other, both clearly behind #1."""
    data = tmp_path / "data"
    runs = data / "voice-runs"
    vendors = {"a": _calls(1000, seed=1), "b": _calls(1400, seed=2),
               "c": _calls(1410, seed=2)}
    snapshot = {"vendors": {}}
    for slug, calls in vendors.items():
        (runs / f"bench-{slug}").mkdir(parents=True)
        for i, onsets in enumerate(calls):
            _artifact(runs / f"bench-{slug}", i, onsets)
        snapshot["vendors"][slug] = {"run_id": f"bench-{slug}", "report": {
            "ttfab_onset_ms": {"p50": float(np.percentile(np.concatenate(calls), 50))}}}
    (data / "latest-voice.json").write_text(json.dumps(snapshot))
    monkeypatch.setattr(build_manifest, "ROOT", tmp_path)
    monkeypatch.setattr(build_manifest, "DATA", data)
    monkeypatch.setattr(build_manifest, "RUNS", runs)

    board = {row["provider_slug"]: row for row in build_manifest.build("t")["leaderboard"]}

    assert board["c"]["tied_with_leader"] is False
    assert board["c"]["tied_with_previous"] is True


def test_manifest_without_artifacts_leaves_gap_empty(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    (data / "latest-voice.json").write_text(json.dumps({"vendors": {
        "a": {"run_id": "bench-a", "report": {"ttfab_onset_ms": {"p50": 1}}}}}))
    monkeypatch.setattr(build_manifest, "ROOT", tmp_path)
    monkeypatch.setattr(build_manifest, "DATA", data)
    monkeypatch.setattr(build_manifest, "RUNS", data / "voice-runs")

    row = build_manifest.build("t")["leaderboard"][0]
    assert row["tied_with_leader"] is None
    assert row["p50_gap_to_leader_ci95_ms"] is None
    assert row["tied_with_previous"] is None
