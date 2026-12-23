"""Putting speaker names on a transcript: the speech model says what was said and when, the speaker
model which voice is active when. Voices are numbered in order of appearance; nobody is identified."""

from __future__ import annotations

from typing import Any

import numpy as np

from .engines import SPEAKER_RATE

ACTIVE = 128          # of 255: a voice counts as speaking
MIN_VOICE_S = 1.0     # a voice heard less than this in the whole recording is not a speaker
MIN_RUN_S = 0.4       # a change of voice shorter than this inside a sentence is ignored


def _voices(activity: np.ndarray) -> list[int]:
    """Columns of the voices that really speak, most active first."""
    if not activity.size:
        return []
    loudest = np.where(activity.max(axis=1) >= ACTIVE, activity.argmax(axis=1), -1)
    seconds = [(loudest == v).sum() / SPEAKER_RATE for v in range(activity.shape[1])]
    return [v for v in np.argsort(seconds)[::-1].tolist() if seconds[v] >= MIN_VOICE_S]


def _voice(activity: np.ndarray, start: float, end: float) -> int | None:
    """Index of the column most active between two times; None if nobody is."""
    a = max(0, int(start * SPEAKER_RATE))
    rows = activity[a:max(a + 1, int(end * SPEAKER_RATE))]
    if not rows.size or rows.max() < ACTIVE:
        return None
    return int(rows.mean(axis=0, dtype=np.float32).argmax())


def _split(segment: dict[str, Any], activity: np.ndarray) -> list[tuple[int | None, dict[str, Any]]]:
    """The segment, cut where the voice changes if its words are timed."""
    words = segment.get("words")
    if not words:
        return [(_voice(activity, segment["start"], segment["end"]), segment)]
    runs: list[list[Any]] = []  # [voice, first word, last word]
    for i, (start, end, _) in enumerate(words):
        v = _voice(activity, start, end)
        if runs and (v is None or v == runs[-1][0] or runs[-1][0] is None):
            runs[-1][0] = v if runs[-1][0] is None else runs[-1][0]
            runs[-1][2] = i
        else:
            runs.append([v, i, i])
    kept: list[list[Any]] = []
    for r in runs:
        short = words[r[2]][1] - words[r[1]][0] < MIN_RUN_S
        if kept and (short or r[0] == kept[-1][0]):
            kept[-1][2] = r[2]
        elif kept and len(kept) == 1 and words[kept[0][2]][1] - words[kept[0][1]][0] < MIN_RUN_S:
            kept[0] = [r[0], kept[0][1], r[2]]  # a short first run joins the next
        else:
            kept.append(r)
    out = []
    for n, (v, first, last) in enumerate(kept):
        a = 0 if n == 0 else words[first][2]
        b = len(segment["text"]) if n == len(kept) - 1 else words[last + 1][2]
        out.append((v, {**segment, "text": segment["text"][a:b].strip(),
                        "words": [(s, e, at - a) for s, e, at in words[first:last + 1]],
                        "start": segment["start"] if n == 0 else round(words[first][0], 2),
                        "end": segment["end"] if n == len(kept) - 1 else round(words[last][1], 2)}))
    return out


def label(segments: list[dict[str, Any]], activity: np.ndarray) -> list[dict[str, Any]]:
    """The segments with "speaker" added, or [] when fewer than two people speak."""
    voices = _voices(activity)
    if len(voices) < 2:
        return []
    activity = activity[:, voices]
    parts = [p for s in segments for p in _split(s, activity)]
    known = [v for v, _ in parts if v is not None]
    if len(set(known)) < 2:
        return []
    names: dict[int, str] = {}
    current, out = known[0], []
    for v, s in parts:
        current = current if v is None else v  # unclear: whoever spoke last
        out.append({**s, "id": len(out), "speaker": names.setdefault(current, f"Speaker {len(names) + 1}")})
    return out
