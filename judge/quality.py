"""Offline answer-quality and filler-stall verification for voice turns.

`data/voice-bench/ttfab_scenarios.json` gives every scenario a factual answer
(`expect_keywords`) that a transcript can be checked against. Timing alone
cannot tell a fast, accurate reply apart from a fast hallucination or a
filler-stall ("Sure, let me check..." followed by a pause before the real
answer).

This module is opt-in (`python -m judge <run_dir> --with-quality`) and keeps
`faster-whisper` as a lazy import so Gate A and offline unit tests need no extra
dependencies. Transcription happens once: its output is saved next to the
recording as `transcript.json`, and every later analysis of the run re-scores
from that file, so re-analyzing a run keeps its quality figures.

All timing comes from the judge's speech detector, the same one behind TTFAB.
The speech model only turns each detected utterance into text: its own word
timestamps can run hundreds of milliseconds early.

Scoring is keyword matching. It does not understand negation, so "data is not
unlimited" still contains "unlimited".
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import soundfile as sf

from . import onset as O
from .measure import (
    GREETING_MERGE_GAP_MS,
    METADATA_JSON,
    RECORDING_WAV,
    channel_indices,
)
from .resample import ms_to_samples, resample_int16, samples_to_ms

if TYPE_CHECKING:
    from .measure import Result

DEFAULT_SCENARIOS_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "voice-bench"
    / "ttfab_scenarios.json"
)

TRANSCRIPT_JSON = "transcript.json"
MODEL_SIZE = "base.en"
ASR_RATE = 16000

#: Silence that separates a filler phrase from the answer. The same gap the
#: judge already uses to tell two utterances apart.
MIN_STALL_PAUSE_MS = GREETING_MERGE_GAP_MS

#: Audio kept either side of an utterance so the model hears its edges.
ASR_PAD_MS = 200.0

_UNITS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14,
    "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES = ("hundred", "thousand")


@dataclass(frozen=True)
class TranscriptSegment:
    """One utterance from the far (agent) channel."""

    start_ms: float
    end_ms: float
    text: str


@dataclass(frozen=True)
class QualityVerdict:
    """Answer correctness and filler-stall verdict for a single turn.

    `filler_stall` and `ttma_ms` describe how a correct answer arrived, so both
    are None when the answer did not pass.
    """

    passed: bool
    missing_keywords: list[str]
    filler_stall: bool | None
    ttma_ms: float | None
    transcript: str


#: `(mono int16 audio, sample rate) -> text`
Transcriber = Callable[[np.ndarray, int], str]


# --------------------------------------------------------------------------- #
# Text matching
# --------------------------------------------------------------------------- #


def _token(tokens: list[str], i: int) -> str | None:
    return tokens[i] if i < len(tokens) else None


def _below_hundred(tokens: list[str], i: int) -> tuple[int, int] | None:
    """Read "seven" or "thirty nine" at `i`. Returns (value, next index)."""
    word = _token(tokens, i)
    if word in _TENS:
        unit = _UNITS.get(_token(tokens, i + 1), 0)
        if 1 <= unit <= 9:
            return _TENS[word] + unit, i + 2
        return _TENS[word], i + 1
    if word in _UNITS:
        return _UNITS[word], i + 1
    return None


def _read_number(tokens: list[str], i: int) -> tuple[int, int] | None:
    """Read one spoken number starting at `i`. Returns (value, next index).

    Words that cannot belong to the same number are left for the next read, so
    "six ten" stays two numbers rather than being summed.
    """
    head = _below_hundred(tokens, i)
    if head:
        value, j = head
    elif _token(tokens, i) in _SCALES:
        value, j = 1, i
    else:
        return None

    if _token(tokens, j) == "hundred":
        value, j = value * 100, j + 1
        k = j + 1 if _token(tokens, j) == "and" else j
        tail = _below_hundred(tokens, k)
        # "one hundred and two hundred" is two numbers, not 102 hundred.
        if tail and _token(tokens, tail[1]) not in _SCALES:
            value, j = value + tail[0], tail[1]
    elif head:
        tail = _below_hundred(tokens, j)
        # "one twenty nine" is 129; "twenty eleven" is the year 2011.
        if tail and ((1 <= value <= 9 and tail[0] >= 20)
                     or (value in (19, 20) and tail[0] >= 10)):
            value, j = value * 100 + tail[0], tail[1]

    if _token(tokens, j) == "thousand":
        value, j = value * 1000, j + 1
        k = j + 1 if _token(tokens, j) == "and" else j
        rest = _read_number(tokens, k)
        if rest and rest[0] < 1000:
            value, j = value + rest[0], rest[1]
    return value, j


def normalize_text(text: str) -> str:
    """Lowercase, strip punctuation, and normalize spoken numbers to digits."""
    text = text.lower()
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)   # 1,129 -> 1129
    text = re.sub(r"(?<=\d)\.0+(?!\d)", "", text)         # 39.00 -> 39
    # Punctuation is tokenized so that it ends a number: "six, ten" is not one.
    # Hyphens are not, so "thirty-nine" is.
    tokens = re.findall(r"\d+(?:\.\d+)?|[a-z]+|[.,;:!?]", text)

    out: list[str] = []
    i = 0
    while i < len(tokens):
        number = _read_number(tokens, i)
        if number:
            out.append(str(number[0]))
            i = number[1]
            continue
        if tokens[i] not in ".,;:!?":
            out.append(tokens[i])
        i += 1
    return " ".join(out)


def _keyword_in_text(norm_kw: str, norm_text: str) -> bool:
    """Whole-word match, tolerant of plurals and of longer words' endings.

    "no" must not match "know" and "2 hours" must not match "12 hours", while
    "gigabit" should match "gigabits". A single word of eight letters or more may
    also sit inside a longer one, because an email address is often transcribed
    as "helpatnorthwindinternet".
    """
    if not norm_kw:
        return True
    body, last = norm_kw, norm_kw.split()[-1]
    suffix = ""
    if last.isalpha():
        if len(last) > 3 and last.endswith("s") and not last.endswith("ss"):
            body, last = body[:-1], last[:-1]
        if len(last) >= 6:
            suffix = "[a-z]*"
        elif len(last) > 2:
            suffix = "s?"
    start = r"(?<![a-z0-9.])"
    if norm_kw.isalpha() and len(norm_kw) >= 8:
        start = ""
    pattern = rf"{start}{re.escape(body)}{suffix}(?![a-z0-9.])"
    return re.search(pattern, norm_text) is not None


def score_transcript(
    transcript: str,
    expect_keywords: list[str],
) -> tuple[bool, list[str]]:
    """Return (passed, missing_keywords) for `transcript` against `expect_keywords`."""
    norm_text = normalize_text(transcript)
    missing = [kw for kw in expect_keywords
               if not _keyword_in_text(normalize_text(kw), norm_text)]
    return (not missing, missing)


def _phrases(segments: list[TranscriptSegment]) -> list[TranscriptSegment]:
    """Join segments that are not separated by a real pause."""
    merged: list[TranscriptSegment] = []
    for seg in segments:
        text = seg.text.strip()
        if not text:
            continue
        if merged and seg.start_ms - merged[-1].end_ms < MIN_STALL_PAUSE_MS:
            last = merged[-1]
            merged[-1] = TranscriptSegment(last.start_ms, seg.end_ms,
                                           f"{last.text} {text}")
        else:
            merged.append(TranscriptSegment(seg.start_ms, seg.end_ms, text))
    return merged


def detect_filler_stall(
    segments: list[TranscriptSegment],
    expect_keywords: list[str],
    t1_ms: float,
) -> QualityVerdict:
    """Evaluate answer correctness and detect filler-stalls.

    A correct turn is a `filler_stall` when the agent said something containing
    none of `expect_keywords`, paused for at least `MIN_STALL_PAUSE_MS`, and only
    then began the phrase that delivers one. `ttma_ms` (Time To Meaningful
    Answer) is the start of that phrase minus `t1_ms`.
    """
    phrases = _phrases(segments)
    transcript = " ".join(p.text for p in phrases)
    passed, missing = score_transcript(transcript, expect_keywords)

    answer_idx: int | None = None
    if passed and expect_keywords:
        norm_keywords = [normalize_text(kw) for kw in expect_keywords]
        # Matched cumulatively so a keyword split by a pause is still found.
        for idx in range(len(phrases)):
            heard = normalize_text(" ".join(p.text for p in phrases[:idx + 1]))
            if any(_keyword_in_text(kw, heard) for kw in norm_keywords):
                answer_idx = idx
                break

    return QualityVerdict(
        passed=passed,
        missing_keywords=missing,
        filler_stall=None if answer_idx is None else answer_idx > 0,
        ttma_ms=(None if answer_idx is None
                 else round(phrases[answer_idx].start_ms - t1_ms, 1)),
        transcript=transcript,
    )


# --------------------------------------------------------------------------- #
# Transcription
# --------------------------------------------------------------------------- #


@lru_cache(maxsize=1)
def load_model():
    """The speech model, loaded once. The first ever load downloads it."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError(
            "--with-quality requires faster-whisper "
            "(`pip install -r requirements-quality.txt`)"
        ) from exc
    return WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")


def transcribe(audio: np.ndarray, rate: int) -> str:
    """The words in a mono int16 audio slice."""
    if audio.size == 0:
        return ""
    samples = resample_int16(audio, rate, ASR_RATE).astype(np.float32) / 32768.0
    segments, _ = load_model().transcribe(samples, vad_filter=True)
    return " ".join(s.text.strip() for s in segments if s.text.strip())


# --------------------------------------------------------------------------- #
# Scoring a call directory
# --------------------------------------------------------------------------- #


def load_scenarios(path: Path | None = None) -> dict[str, list[str]]:
    """Load `{case_id: expect_keywords}` from `ttfab_scenarios.json`."""
    target = path or DEFAULT_SCENARIOS_PATH
    data = json.loads(target.read_text(encoding="utf-8"))
    return {
        case["id"]: list(case.get("expect_keywords", []))
        for case in data.get("cases", [])
        if "id" in case
    }


def expected_keywords(meta: dict, result: Result,
                      scenarios: dict[str, list[str]]) -> dict[int, list[str]]:
    """`{turn index: keywords}` for the turns of this call that can be checked.

    The call's own metadata comes first, because it records what was asked when
    the call was placed; the scenarios file may have changed since.
    """
    expected: dict[int, list[str]] = {}
    for position, row in enumerate(meta.get("turns") or [], start=1):
        keywords = (row.get("expect_keywords")
                    or scenarios.get(row.get("case_id") or ""))
        if keywords:
            expected[row.get("index", position)] = list(keywords)

    # A single-turn call may name its scenario for the call as a whole.
    if not expected and len(result.turns) == 1:
        keywords = scenarios.get(result.stimulus_id or "")
        if keywords:
            expected[result.turns[0].index] = keywords
    return expected


def _transcribe_call(call_dir: Path, result: Result, meta: dict,
                     expected: dict[int, list[str]],
                     transcriber: Transcriber) -> dict[int, list[TranscriptSegment]]:
    """Transcribe the agent's reply to every turn that can be checked.

    A reply is every utterance from the onset TTFAB was measured at up to our
    next line, split wherever the agent paused for `MIN_STALL_PAUSE_MS`.
    """
    audio, rate = sf.read(call_dir / RECORDING_WAV, dtype="int16", always_2d=True)
    far = np.ascontiguousarray(audio[:, channel_indices(meta)[1]])
    speech = O.analyze(far, rate, refine_offsets=True).segments
    pad = ms_to_samples(ASR_PAD_MS, rate)

    transcripts: dict[int, list[TranscriptSegment]] = {}
    for position, turn in enumerate(result.turns):
        if not turn.usable or turn.t2_ms is None or turn.index not in expected:
            continue
        next_ms = next((later.stimulus_start_ms
                        for later in result.turns[position + 1:]
                        if later.stimulus_start_ms is not None), None)
        begin = ms_to_samples(turn.t2_ms, rate)
        end = len(far) if next_ms is None else ms_to_samples(next_ms, rate)
        reply = O.OnsetAnalysis(
            segments=[s for s in speech if begin <= s.start < end], rate=rate)

        transcripts[turn.index] = [
            TranscriptSegment(
                samples_to_ms(u.start, rate),
                samples_to_ms(u.end, rate),
                transcriber(far[max(0, u.start - pad):min(end, u.end + pad)], rate),
            )
            for u in reply.utterance_groups(MIN_STALL_PAUSE_MS)
        ]
    return transcripts


def score_call(
    call_dir: Path,
    result: Result,
    *,
    transcriber: Transcriber | None = None,
    save: bool = True,
    scenarios_path: Path | None = None,
) -> None:
    """Fill the quality fields on one call's turns.

    With a `transcriber` the recording is transcribed (and, if `save`, written to
    `transcript.json`). Without one the saved transcript is used, and a call that
    has none is left unscored.
    """
    if result.discard_reason is not None:
        return
    path = call_dir / TRANSCRIPT_JSON
    if transcriber is None and not path.is_file():
        return

    meta_path = call_dir / METADATA_JSON
    meta = (json.loads(meta_path.read_text(encoding="utf-8"))
            if meta_path.is_file() else {})
    expected = expected_keywords(meta, result, load_scenarios(scenarios_path))

    if transcriber is None:
        saved = json.loads(path.read_text(encoding="utf-8"))
        transcripts = {
            int(index): [TranscriptSegment(**row) for row in rows]
            for index, rows in saved["turns"].items()
        }
    else:
        transcripts = _transcribe_call(call_dir, result, meta, expected, transcriber)
        if save:
            body = {
                "model": MODEL_SIZE,
                "turns": {str(index): [asdict(s) for s in segments]
                          for index, segments in transcripts.items()},
            }
            path.write_text(json.dumps(body, indent=2) + "\n", encoding="utf-8")

    for turn in result.turns:
        if (not turn.usable or turn.t1_ms is None
                or turn.index not in expected or turn.index not in transcripts):
            continue
        verdict = detect_filler_stall(
            transcripts[turn.index], expected[turn.index], turn.t1_ms)
        turn.answer_passed = verdict.passed
        turn.filler_stall = verdict.filler_stall
        turn.ttma_ms = verdict.ttma_ms
        turn.transcript = verdict.transcript
