"""Noting silences in a transcript: stretches of at least so many seconds in which nobody speaks.

Where speech starts and stops comes from the times of the words. For models that only time whole
segments, whose ends often reach into the silence, the speaker model's voice activity narrows them."""

from __future__ import annotations

from typing import Any

import numpy as np

from .engines import SPEAKER_RATE
from .speakers import ACTIVE


def narrow(segments: list[dict[str, Any]], activity: np.ndarray) -> None:
    """Give segments without timed words a "spoken" (start, end): the part in which a voice is active."""
    voice = activity.max(axis=1) >= ACTIVE if activity.size else np.empty(0, bool)
    for s in segments:
        if s.get("words"):
            continue
        a = int(s["start"] * SPEAKER_RATE)
        heard = np.flatnonzero(voice[a:int(s["end"] * SPEAKER_RATE)])
        if heard.size:
            s["spoken"] = ((a + int(heard[0])) / SPEAKER_RATE, (a + int(heard[-1]) + 1) / SPEAKER_RATE)


def _cut(s: dict[str, Any], min_s: float) -> list[tuple[float, float, dict[str, Any]]]:
    """(speech starts, speech ends, segment), with the segment cut at long silences between its words."""
    words = s.get("words")
    if not words:
        return [(*s.get("spoken", (s["start"], s["end"])), s)]
    firsts = [0] + [i for i in range(1, len(words)) if words[i][0] - words[i - 1][1] >= min_s]
    if len(firsts) == 1:
        return [(words[0][0], words[-1][1], s)]
    out = []
    for n, first in enumerate(firsts):
        last = (firsts[n + 1] if n + 1 < len(firsts) else len(words)) - 1
        a = 0 if n == 0 else words[first][2]
        b = words[last + 1][2] if last + 1 < len(words) else len(s["text"])
        out.append((words[first][0], words[last][1], {**s, "text": s["text"][a:b].strip(), "start": words[first][0],
                                                      "end": words[last][1]}))
    return out


def insert(segments: list[dict[str, Any]], min_s: float, total_s: float) -> list[dict[str, Any]]:
    """The segments with {"pause": seconds, "start", "end"} entries where nobody speaks for min_s or
    longer. 0 adds none. A recording without any speech stays empty."""
    if not min_s > 0 or not segments:
        return segments
    out: list[dict[str, Any]] = []
    spoken_until = 0.0
    for s in segments:
        for start, end, part in _cut(s, min_s):
            if start - spoken_until >= min_s:
                out.append({"pause": start - spoken_until, "start": spoken_until, "end": start})
                part = {**part, "start": max(part["start"], start)}
            out.append(part)
            spoken_until = max(spoken_until, end)
    if total_s - spoken_until >= min_s:
        out.append({"pause": total_s - spoken_until, "start": spoken_until, "end": total_s})
    return out


def describe(seconds: float) -> str:
    if seconds < 1:
        return f"[pause, {seconds:.1f} s]"
    minutes, rest = divmod(round(seconds), 60)
    return "[pause, " + " ".join([f"{minutes} min"] * bool(minutes) + [f"{rest} s"] * bool(rest or not minutes)) + "]"
