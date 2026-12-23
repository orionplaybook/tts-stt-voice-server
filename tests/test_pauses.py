"""Silences noted in transcripts: 4 s by default, another length or none on request."""

from urllib.parse import urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceserver import engines, pauses, speakers
from voiceserver.app import create_app
from voiceserver.config import load_config
from voiceserver.text import render_transcript


def call(client, tool, ok=True, **arguments):
    r = client.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    result = r.json()["result"]
    assert bool(result.get("isError")) != ok, result
    return result["structuredContent"] if ok else result["content"][0]["text"]


def seg(start, end, text, words=None, **more):
    return {"id": 0, "start": start, "end": end, "text": text, **({"words": words} if words else {}), **more}


TALK = [seg(5, 8, "Hello there.", [(5, 6, 0), (6, 8, 6)]),
        seg(10, 20, "I think so, yes.", [(10, 11, 0), (11, 12, 2), (12, 13, 8), (19, 20, 12)]),
        seg(22, 24, "Good.", [(22, 24, 0)])]


def shown(min_s, total=30.0, fmt="text", segments=TALK):
    return render_transcript("PLAIN", segments, fmt, pause_s=min_s, total_s=total)


def test_start_middle_of_a_sentence_and_end():
    assert shown(4) == ("[pause, 5 s]\n\nHello there. I think so,\n\n[pause, 6 s]\n\nyes. Good.\n\n[pause, 6 s]")


def test_length_decides_and_zero_turns_it_off():
    assert shown(6) == "Hello there. I think so,\n\n[pause, 6 s]".join(["", "\n\nyes. Good.\n\n[pause, 6 s]"])
    assert shown(2).count("[pause") == 5
    assert shown(0) == shown(7) == shown(float("nan")) == "PLAIN"


def test_timestamps_and_subtitles():
    lines = shown(4, fmt="timestamps").splitlines()
    assert lines[:4] == ["[00:00:00] [pause, 5 s]", "[00:00:05] Hello there.", "[00:00:10] I think so,",
                         "[00:00:13] [pause, 6 s]"] and lines[4] == "[00:00:19] yes."
    assert shown(4, fmt="srt") == shown(0, fmt="srt") and "pause" not in shown(4, fmt="vtt")


def test_with_speakers():
    activity = np.zeros((3000, 8), np.uint8)
    activity[500:1300, 0] = activity[2200:2400, 1] = activity[1900:2000, 1] = 230
    out = shown(4, segments=speakers.label(TALK, activity))
    assert out == ("[pause, 5 s]\n\nSpeaker 1: Hello there. I think so,\n\n[pause, 6 s]\n\n"
                   "Speaker 2: yes. Good.\n\n[pause, 6 s]")


def test_untimed_segments_are_narrowed_by_voice_activity():
    segments = [seg(0, 10, "One."), seg(10, 20, "Two."), seg(20, 30, "Three.")]
    activity = np.zeros((3000, 8), np.uint8)
    activity[0:300, 0] = activity[1200:1900, 0] = 230  # nobody heard in the third: left as it is
    pauses.narrow(segments, activity)
    assert shown(4, segments=segments) == "One.\n\n[pause, 9 s]\n\nTwo. Three."
    assert shown(4, fmt="timestamps", segments=segments).splitlines()[2] == "[00:00:12] Two."


def test_no_speech_at_all_stays_empty():
    assert render_transcript("", [], "text", pause_s=4, total_s=60) == ""


@pytest.fixture
def talk(cfg, token, fake_engines, monkeypatch, tmp_path, wav_bytes):
    """A server whose model hears two words with 5 s between them."""
    def transcribe(model, repo, audio, *, want_words=False, **kw):
        return engines.Transcript(text="one two", language="en", duration=20, segments=[
            seg(0, 1.9, "one two", [(0.0, 0.2, 0), (1.4, 1.9, 4)] if want_words else None)])
    monkeypatch.setattr(engines, "transcribe", transcribe)
    (tmp_path / "a.wav").write_bytes(wav_bytes)
    cfg.mcp.audio_dirs, cfg.mcp.pause_s = [tmp_path], 1
    with TestClient(create_app(cfg)) as c:
        c.headers["Authorization"] = f"Bearer {token}"
        yield c


def test_tool_option_and_server_default(talk, tmp_path):
    file = str(tmp_path / "a.wav")
    noted = "one\n\n[pause, 1 s]\n\ntwo"
    r = call(talk, "transcribe_file", file=file)
    assert r["transcript"] == noted
    assert call(talk, "get_transcript", job_id=r["job_id"], pause_s=0)["transcript"] == "one two"
    off = call(talk, "transcribe_file", file=file, pause_s=0)
    assert off["transcript"] == "one two"
    assert call(talk, "get_transcript", job_id=off["job_id"])["transcript"] == "one two"  # keeps the choice
    again = call(talk, "get_transcript", job_id=off["job_id"], pause_s=0.5)
    assert again["transcript"] == noted
    for answer, text in ((r, noted), (off, "one two"), (again, noted)):
        url = urlsplit(answer["download_url"])
        assert talk.get(f"{url.path}?{url.query}").text == text + "\n"
    call(talk, "transcribe_file", ok=False, file=file, pause_s=-1)


def test_http_api_has_no_pauses(talk, wav_bytes):
    r = talk.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav_bytes)},
                  data={"model": "whisper-1", "response_format": "verbose_json"}).json()
    assert r["text"] == "one two" and "words" not in r["segments"][0]


def test_config(cfg):
    path = cfg.source[0]
    base = path.read_text()
    assert cfg.mcp.pause_s == 4
    path.write_text(base + "\n[mcp]\npause_s = 0\n")
    assert load_config(path).mcp.pause_s == 0
    for bad in ("-1", '"4"', "true", "nan"):
        path.write_text(base + f"\n[mcp]\npause_s = {bad}\n")
        with pytest.raises(ValueError, match="pause_s"):
            load_config(path)
