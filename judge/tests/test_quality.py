"""Offline unit tests for judge.quality and quality metrics in judge.summary.

No speech model: the end-to-end tests pass a stub transcriber through the same
entry points a real run uses.
"""

import json

import numpy as np
import pytest
import soundfile as sf

from judge import quality
from judge.__main__ import main
from judge.fixtures.dialog import build_all_dialog
from judge.measure import Result, TurnResult, analyze_run
from judge.quality import (
    TranscriptSegment,
    detect_filler_stall,
    load_scenarios,
    normalize_text,
    score_transcript,
)
from judge.summary import build_report


def test_normalize_text_spoken_numbers():
    assert normalize_text("Thirty-nine dollars a month.") == "39 dollars a month"
    assert normalize_text("Two gigabits per second!") == "2 gigabits per second"
    assert normalize_text("Three hundred megabits") == "300 megabits"


@pytest.mark.parametrize("spoken, expected", [
    ("one hundred and twenty nine", "129"),
    ("one hundred twenty-nine", "129"),
    ("one twenty nine", "129"),
    ("two thousand and eleven", "2011"),
    ("twenty eleven", "2011"),
    ("one thousand", "1000"),
    ("a hundred", "a 100"),
    ("six, ten", "6 10"),
    ("six ten", "6 10"),
    ("six to ten", "6 to 10"),
    ("one hundred and two hundred", "100 and 200"),
    ("$39.00", "39"),
    ("$39.99", "39.99"),
    ("1,129", "1129"),
    ("6AM to 10PM", "6 am to 10 pm"),
])
def test_normalize_text_number_forms(spoken, expected):
    assert normalize_text(spoken) == expected


def test_score_transcript_digit_word_boundary():
    passed, missing = score_transcript("The plan is 39 dollars.", ["39"])
    assert passed is True
    assert missing == []

    # "3" must not match "39"
    passed_false, missing_false = score_transcript("The plan is 39 dollars.", ["3"])
    assert passed_false is False
    assert missing_false == ["3"]


def test_score_transcript_spoken_number_and_plural():
    passed, missing = score_transcript(
        "You get two gigabits per second on Premium.",
        ["2", "gigabit"],
    )
    assert passed is True
    assert missing == []


@pytest.mark.parametrize("transcript, keywords", [
    ("I don't know about cancellation.", ["no", "cancellation"]),
    ("You can reschedule up to 12 hours before.", ["2 hours"]),
    ("You get 13 months of router rental.", ["3 months", "router"]),
    ("It is $39.99 a month.", ["39"]),
    ("Freezing a plan is possible.", ["free"]),
])
def test_score_transcript_rejects_partial_words(transcript, keywords):
    assert score_transcript(transcript, keywords)[0] is False


@pytest.mark.parametrize("transcript, keywords", [
    ("Email help@northwindinternet.com.", ["northwind"]),
    ("Our email is helpatnorthwindinternet.com.", ["northwind"]),
    ("It is month-to-month.", ["month-to-month"]),
    ("Within four business days.", ["4", "business days"]),
    ("Up to 2 hours before.", ["2 hours"]),
    ("We were founded in twenty eleven in Portland.", ["2011", "Portland"]),
    ("The Business plan is one hundred and twenty-nine dollars.", ["129"]),
])
def test_score_transcript_accepts_natural_forms(transcript, keywords):
    assert score_transcript(transcript, keywords) == (True, [])


def test_every_scenario_keyword_matches_itself():
    for case_id, keywords in load_scenarios().items():
        assert score_transcript(" ".join(f"{k}." for k in keywords),
                                keywords)[0], case_id


def test_detect_filler_stall_flags_leading_filler_and_computes_ttma():
    segments = [
        TranscriptSegment(start_ms=1400.0, end_ms=2100.0, text="Sure, let me check that for you."),
        TranscriptSegment(start_ms=2900.0, end_ms=4200.0, text="The Basic plan is thirty-nine dollars a month."),
    ]
    verdict = detect_filler_stall(segments, ["39"], t1_ms=1000.0)
    assert verdict.passed is True
    assert verdict.filler_stall is True
    assert verdict.ttma_ms == 1900.0
    assert "thirty-nine" in verdict.transcript


def test_detect_filler_stall_keyword_inside_a_filler_word_does_not_hide_it():
    segments = [
        TranscriptSegment(1400.0, 2000.0, "Let me check that now."),
        TranscriptSegment(3500.0, 4000.0, "There is no cancellation fee."),
    ]
    verdict = detect_filler_stall(segments, ["no", "cancellation"], t1_ms=1000.0)
    assert verdict.filler_stall is True
    assert verdict.ttma_ms == 2500.0


def test_detect_filler_stall_needs_a_pause():
    segments = [
        TranscriptSegment(1400.0, 2000.0, "The Basic plan costs"),
        TranscriptSegment(2100.0, 2600.0, "39 dollars."),
    ]
    verdict = detect_filler_stall(segments, ["39"], t1_ms=1000.0)
    assert verdict.filler_stall is False
    assert verdict.ttma_ms == 400.0


def test_detect_filler_stall_finds_a_keyword_split_by_a_pause():
    segments = [
        TranscriptSegment(1400.0, 1800.0, "Up to two"),
        TranscriptSegment(2700.0, 3000.0, "hours before."),
    ]
    verdict = detect_filler_stall(segments, ["2 hours"], t1_ms=1000.0)
    assert verdict.passed is True
    assert verdict.ttma_ms == 1700.0


def test_detect_filler_stall_direct_answer_has_no_stall():
    segments = [
        TranscriptSegment(start_ms=1450.0, end_ms=2600.0, text="The Basic plan costs 39 dollars per month."),
    ]
    verdict = detect_filler_stall(segments, ["39"], t1_ms=1000.0)
    assert verdict.passed is True
    assert verdict.filler_stall is False
    assert verdict.ttma_ms == 450.0


def test_detect_filler_stall_wrong_answer_is_not_timed():
    segments = [
        TranscriptSegment(start_ms=1400.0, end_ms=2100.0, text="I don't have that information right now."),
    ]
    verdict = detect_filler_stall(segments, ["39"], t1_ms=1000.0)
    assert verdict.passed is False
    assert verdict.filler_stall is None
    assert verdict.ttma_ms is None


def test_load_scenarios_reads_repo_cases():
    scenarios = load_scenarios()
    assert "price-basic" in scenarios
    assert scenarios["price-basic"] == ["39"]


def test_summary_includes_quality_metrics_only_when_present():
    base_result = Result(
        call_id="c1",
        turns=[
            TurnResult(index=1, ttfab_onset_ms=400.0, ttfab_content_ms=400.0),
        ],
    )
    plain = build_report([base_result], "vapi", "run-1", {})
    assert "answer_accuracy" not in plain
    assert "filler_stall_rate" not in plain
    assert "ttma_ms" not in plain

    scored = [
        Result(
            call_id="c1",
            turns=[
                TurnResult(
                    index=1,
                    ttfab_onset_ms=400.0,
                    answer_passed=True,
                    filler_stall=True,
                    ttma_ms=1900.0,
                ),
            ],
        ),
        Result(
            call_id="c2",
            turns=[
                TurnResult(index=1, ttfab_onset_ms=450.0, answer_passed=False),
            ],
        ),
    ]
    with_quality = build_report(scored, "vapi", "run-2", {})
    assert with_quality["answer_accuracy"] == 0.5
    assert with_quality["answer_n"] == 2
    assert with_quality["filler_stall_rate"] == 1.0
    assert with_quality["filler_stall_n"] == 1
    assert with_quality["ttma_ms"] == {"p50": 1900.0, "p95": 1900.0}


# --------------------------------------------------------------------------- #
# End to end, over a call directory shaped like a live run
# --------------------------------------------------------------------------- #

AGENT_LEVEL = 1000


@pytest.fixture
def live_run(tmp_path):
    """One clean dialog call, with the agent on channel 0 as live calls have it."""
    build_all_dialog(tmp_path / "all")
    run = tmp_path / "run"
    run.mkdir()
    call = (tmp_path / "all" / "dlg_clean").rename(run / "dlg_clean")

    audio, rate = sf.read(call / "recording.wav", dtype="int16", always_2d=True)
    sf.write(call / "recording.wav", audio[:, ::-1], rate, subtype="PCM_16")

    meta = json.loads((call / "metadata.json").read_text())
    meta["channel_map"] = {"near": 1, "far": 0}
    # Turn 1 is checked; turn 2 gives only a case id; the rest have nothing.
    meta["turns"][0]["expect_keywords"] = ["39"]
    meta["turns"][1]["case_id"] = "price-premium"
    (call / "metadata.json").write_text(json.dumps(meta))
    return run


class StubTranscriber:
    """Says the given lines in order, then "39 dollars", and keeps the audio."""

    def __init__(self, *lines):
        self.lines = list(lines)
        self.heard = []

    def __call__(self, audio, rate):
        self.heard.append((audio, rate))
        return self.lines.pop(0) if self.lines else "39 dollars"


def test_each_turn_is_scored_against_its_own_question(live_run):
    stub = StubTranscriber()
    [result] = analyze_run(live_run, transcriber=stub)

    first, second, *rest = result.turns
    assert first.answer_passed is True
    assert second.answer_passed is False     # asked for 74
    assert all(t.answer_passed is None for t in rest)
    assert len(stub.heard) == 2


def test_a_direct_answer_is_timed_exactly_like_ttfab(live_run):
    [result] = analyze_run(live_run, transcriber=StubTranscriber())

    first = result.turns[0]
    assert first.filler_stall is False
    assert first.ttma_ms == pytest.approx(first.ttfab_onset_ms, abs=0.1)


def test_a_pause_inside_the_reply_is_found_in_the_recording(live_run):
    [before] = analyze_run(live_run, write=False)
    path = live_run / "dlg_clean" / "recording.wav"
    audio, rate = sf.read(path, dtype="int16", always_2d=True)
    reply = int(before.turns[0].t2_ms * rate / 1000)
    audio[reply + int(0.3 * rate):reply + int(1.2 * rate), 0] = 0
    sf.write(path, audio, rate, subtype="PCM_16")

    stub = StubTranscriber("Let me check.", "39 dollars")
    [result] = analyze_run(live_run, transcriber=stub)

    first = result.turns[0]
    assert first.filler_stall is True
    assert first.ttma_ms >= first.ttfab_onset_ms + 1000.0


def test_the_agents_channel_is_transcribed(live_run):
    stub = StubTranscriber()
    [result] = analyze_run(live_run, transcriber=stub)

    audio, rate = stub.heard[0]
    full, _ = sf.read(live_run / "dlg_clean" / "recording.wav", dtype="int16")
    onset_ms = result.turns[0].t2_ms
    start = int(round((onset_ms - quality.ASR_PAD_MS) * rate / 1000.0))
    assert np.array_equal(audio, full[start:start + len(audio), 0])
    assert np.abs(audio.astype(int)).max() > AGENT_LEVEL
    # The slice stops before our next question.
    assert (start + len(audio)) * 1000.0 / rate <= (
        result.turns[1].stimulus_start_ms + 1.0)


def test_reanalysis_keeps_the_scores_without_transcribing_again(live_run):
    analyze_run(live_run, transcriber=StubTranscriber())
    first = (live_run / "dlg_clean" / "result.json").read_bytes()

    results = analyze_run(live_run)

    assert (live_run / "dlg_clean" / "result.json").read_bytes() == first
    assert build_report(results, "v", "r", {})["answer_n"] == 2


def test_no_write_leaves_the_run_untouched(live_run):
    before = sorted(p.name for p in (live_run / "dlg_clean").iterdir())
    [result] = analyze_run(live_run, write=False, transcriber=StubTranscriber())
    assert result.turns[0].answer_passed is True
    assert sorted(p.name for p in (live_run / "dlg_clean").iterdir()) == before


def test_cli_with_quality_prints_the_figures(live_run, monkeypatch, capsys):
    monkeypatch.setattr(quality, "load_model", lambda: None)
    monkeypatch.setattr(quality, "transcribe", StubTranscriber())

    assert main([str(live_run), "--with-quality"]) == 0

    assert "answers correct  50.0% of 2 turns" in capsys.readouterr().out
    assert (live_run / "dlg_clean" / "transcript.json").is_file()


def test_cli_without_the_dependency_writes_nothing(live_run, monkeypatch, capsys):
    def missing():
        raise RuntimeError("--with-quality requires faster-whisper")

    monkeypatch.setattr(quality, "load_model", missing)

    assert main([str(live_run), "--with-quality"]) == 2

    assert "faster-whisper" in capsys.readouterr().err
    assert not (live_run / "dlg_clean" / "result.json").exists()


def test_cli_writes_into_the_call_directory_whatever_the_call_id(tmp_path):
    for name, meta in [("call-001", None), ("call-002", {"call_id": "other"})]:
        call = tmp_path / name
        call.mkdir()
        if meta:
            (call / "metadata.json").write_text(json.dumps(meta))

    assert main([str(tmp_path)]) == 0

    for name in ("call-001", "call-002"):
        assert (tmp_path / name / "result.json").read_bytes().endswith(b"\n")
