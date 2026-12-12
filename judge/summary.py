"""Turn a run's per-call measurements into its reported figures.

Pure: reads measured results, never audio, network or credentials.
"""

from __future__ import annotations

import numpy as np


def _percentiles(values: list[float], points=(50, 90, 95, 99)) -> dict:
    if not values:
        return {}
    arr = np.array(values, dtype=np.float64)
    return {f"p{p}": round(float(np.percentile(arr, p)), 1) for p in points}


#: Resamples for every bootstrap interval. Seeded, so a rebuilt report is
#: byte-identical to the published one.
BOOTSTRAP_RESAMPLES = 2000
BOOTSTRAP_SEED = 0


def _bootstrap_stats(calls: list[list[float]], points=(50, 95),
                     stream: int = 0) -> np.ndarray:
    """Percentiles of pooled turns, recomputed over call-level resamples.

    Resamples CALLS, not turns. The turns of one call share a connection, a
    warmup and an endpointer state, so they are not independent, and resampling
    turns would make the interval too narrow. `stream` picks an independent
    random stream, for when two tools are resampled side by side.
    Returns shape (resamples, points).
    """
    calls = [c for c in calls if c]
    rng = np.random.default_rng([BOOTSTRAP_SEED, stream])
    out = np.empty((BOOTSTRAP_RESAMPLES, len(points)))
    for i in range(BOOTSTRAP_RESAMPLES):
        picked = rng.integers(0, len(calls), len(calls))
        pooled = np.concatenate([calls[j] for j in picked])
        out[i] = np.percentile(pooled, points)
    return out


def percentile_ci95(calls: list[list[float]], points=(50, 95)) -> dict:
    """95% interval for each pooled percentile, clustered by call."""
    if sum(1 for c in calls if c) < 2:
        return {}
    stats = _bootstrap_stats(calls, points)
    lo, hi = np.percentile(stats, [2.5, 97.5], axis=0)
    return {f"p{p}": [round(float(a), 1), round(float(b), 1)]
            for p, a, b in zip(points, lo, hi)}


def p50_gap_ci95(calls: list[list[float]], leader: list[list[float]]) -> dict:
    """How far one tool's median is behind the leader's, with a 95% interval.

    Each side is resampled by call, independently. That is conservative for a
    sync_bench run, where call N of every tool shares a round and a question
    set: pairing by call would usually narrow the interval. `tied` is true when the
    interval includes zero, the same rule the other Openbenchmarks boards use to
    publish a tie set rather than a single winner.
    """
    if sum(1 for c in calls if c) < 2 or sum(1 for c in leader if c) < 2:
        return {}
    ours = _bootstrap_stats(calls, (50,), stream=1)[:, 0]
    theirs = _bootstrap_stats(leader, (50,), stream=2)[:, 0]
    gaps = ours - theirs
    point = (float(np.percentile(np.concatenate([c for c in calls if c]), 50))
             - float(np.percentile(np.concatenate([c for c in leader if c]), 50)))
    lo, hi = np.percentile(gaps, [2.5, 97.5])
    return {"gap_ms": round(point, 1),
            "ci95_ms": [round(float(lo), 1), round(float(hi), 1)],
            "tied": bool(lo <= 0 <= hi)}


def _turns_of(result) -> list:
    """Every turn of a call, including single-turn calls recorded before turns
    existed (their top-level fields are the one turn)."""
    turns = getattr(result, "turns", None)
    if turns:
        return turns
    return [result]


def onset_by_call(results: list) -> list[list[float]]:
    """Usable TTFAB onsets grouped by call: the unit the bootstrap resamples."""
    return [[t.ttfab_onset_ms for t in _turns_of(r)
             if getattr(t, "usable", False) and t.ttfab_onset_ms is not None]
            for r in results if r.discard_reason is None]


def build_report(results: list, vendor_name: str, run_id: str,
                 applied: dict) -> dict:
    """Turn per-call results into the reported figures.

    Latency figures are POOLED OVER TURNS, not over calls: a 4-turn call
    contributes four measurements. Discards are counted per turn too, because one
    bad turn should not waste the other three.
    """
    # A call-level discard invalidates the whole conversation; otherwise each turn
    # stands or falls on its own.
    all_turns = []
    for r in results:
        if r.discard_reason is not None:
            continue
        all_turns.extend(_turns_of(r))

    usable_turns = [t for t in all_turns if getattr(t, "usable", False)]
    onset = [t.ttfab_onset_ms for t in usable_turns if t.ttfab_onset_ms is not None]
    content = [t.ttfab_content_ms for t in usable_turns
               if t.ttfab_content_ms is not None]

    # TTFG is a property of the CALL (the greeting happens once), so it stays
    # call-scoped.
    usable_calls = [r for r in results if r.usable]
    ttfg = [r.ttfg_ms for r in usable_calls if r.ttfg_ms is not None]

    discards: dict[str, int] = {}
    for r in results:
        if r.discard_reason is not None:
            # Whole call lost: count it once, and note how many turns went with it.
            discards[r.discard_reason] = discards.get(r.discard_reason, 0) + 1
            continue
        for turn in _turns_of(r):
            if not getattr(turn, "usable", False):
                key = turn.discard_reason or "unknown"
                discards[key] = discards.get(key, 0) + 1

    turn_counts = sorted({getattr(t, "index", 1) or 1 for t in all_turns})
    per_turn = {}
    for index in turn_counts:
        at_index = [t for t in all_turns if (getattr(t, "index", 1) or 1) == index]
        good = [t for t in at_index if getattr(t, "usable", False)]
        values = [t.ttfab_onset_ms for t in good if t.ttfab_onset_ms is not None]
        per_turn[str(index)] = {
            "attempts": len(at_index),
            "usable": len(good),
            "n": len(values),
            **_percentiles(values, points=(50, 90, 95)),
        }

    report = {
        "run_id": run_id,
        "vendor": vendor_name,
        "attempts": len(results),
        "usable": len(usable_calls),
        "turns_per_call": max(turn_counts) if turn_counts else 1,
        "turn_attempts": len(all_turns),
        "turns_usable": len(usable_turns),
        "per_turn": per_turn,
        "discards": discards,
        "ttfab_onset_ms": _percentiles(onset),
        "ttfab_onset_ci95_ms": percentile_ci95(onset_by_call(results)),
        "ttfab_onset_n": len(onset),
        "ttfab_content_ms": _percentiles(content, points=(50, 95)),
        "ttfab_content_n": len(content),
        # Labelled at every point of use: this is measured from the start of the
        # recording, which is when our record_start took effect -- NOT carrier
        # answer.
        "ttfg_from_recording_start_ms": _percentiles(ttfg, points=(50, 95)),
        "negative_ttfab_count": sum(1 for v in onset if v < 0),
        "vendor_config_sha256": applied.get("sha256"),
        "vendor_defaults_used": applied.get("defaults_used"),
        "vendor_unsupported": applied.get("unsupported"),
    }

    if onset:
        p50 = float(np.percentile(onset, 50))
        p95 = float(np.percentile(onset, 95))
        report["consistency_p95_over_p50"] = round(p95 / p50, 3) if p50 else None
        report["beyond_2x_median_fraction"] = round(
            sum(1 for v in onset if v > 2 * p50) / len(onset), 3
        )

    # Does this vendor's TTS wait for the whole answer before
    # speaking? If so, longer replies start later and TTFAB correlates with
    # response duration. Reported, never corrected for.
    pairs = [(t.vendor_response_duration_ms, t.ttfab_onset_ms) for t in usable_turns
             if t.vendor_response_duration_ms and t.ttfab_onset_ms is not None]
    if len(pairs) >= 4:
        durations = np.array([p[0] for p in pairs], dtype=np.float64)
        onsets = np.array([p[1] for p in pairs], dtype=np.float64)
        if durations.std() > 0 and onsets.std() > 0:
            report["buffering_correlation_r"] = round(
                float(np.corrcoef(durations, onsets)[0, 1]), 3
            )
            report["buffering_n"] = len(pairs)

    return report
