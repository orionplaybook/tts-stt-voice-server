"""Speaker labels: on by default when several voices are heard, off on request, never in the way."""

from types import SimpleNamespace
from urllib.parse import urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceserver import engines, speakers
from voiceserver.app import create_app
from voiceserver.config import ModelConfig, load_config
from voiceserver.text import render_transcript


def call(client, tool, **arguments):
    r = client.post("/mcp", headers={"Accept": "application/json, text/event-stream"}, json={
        "jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}})
    result = r.json()["result"]
    assert not result.get("isError"), result
    return result["structuredContent"]


@pytest.fixture
def folder(cfg, tmp_path, wav_bytes):
    d = tmp_path / "recordings"
    d.mkdir()
    (d / "note.wav").write_bytes(wav_bytes)
    cfg.mcp.audio_dirs = [d]
    return d


def activity(*spans, seconds=10.0, voices=8):
    """(voice, start, end) -> activity rows."""
    a = np.zeros((int(seconds * 100), voices), np.uint8)
    for v, start, end in spans:
        a[int(start * 100):int(end * 100), v] = 230
    return a


def seg(start, end, text, words=None):
    s = {"id": 0, "start": start, "end": end, "text": text}
    return {**s, "words": words} if words else s


def said(labelled):
    return [(s["speaker"], s["text"]) for s in labelled]


def test_numbered_in_order_of_appearance():
    out = speakers.label([seg(0, 3, "Hi."), seg(3, 6, "Hello."), seg(6, 9, "Well.")],
                         activity((5, 0, 3), (2, 3, 6), (5, 6, 9)))
    assert said(out) == [("Speaker 1", "Hi."), ("Speaker 2", "Hello."), ("Speaker 1", "Well.")]
    assert [s["id"] for s in out] == [0, 1, 2]


@pytest.mark.parametrize("spans", [[], [(0, 0, 9)], [(0, 0, 8), (1, 8, 8.5)]])
def test_one_voice_gets_no_labels(spans):  # a cough or an echo is not a second speaker
    assert speakers.label([seg(0, 8, "Just me."), seg(8, 9, "Yes.")], activity(*spans)) == []


def test_no_activity_at_all():
    assert speakers.label([seg(0, 1, "Hi.")], np.empty((0, 8), np.uint8)) == []


def test_unclear_stretch_goes_to_whoever_spoke_last():
    out = speakers.label([seg(0, 3, "A."), seg(3, 4, "Hm."), seg(4, 7, "B.")], activity((0, 0, 3), (1, 4, 7)))
    assert [s["speaker"] for s in out] == ["Speaker 1", "Speaker 1", "Speaker 2"]


def test_sentence_is_cut_where_the_voice_changes():
    text = "Ready to go? Yes, now."
    words = [(0.0, 0.5, 0), (0.5, 0.8, 6), (0.8, 1.5, 9), (1.5, 2.2, 13), (2.2, 3.0, 18)]
    out = speakers.label([seg(0, 3, text, words)], activity((0, 0, 1.5), (1, 1.5, 3)))
    assert said(out) == [("Speaker 1", "Ready to go?"), ("Speaker 2", "Yes, now.")]
    assert (out[0]["end"], out[1]["start"], out[1]["end"]) == (1.5, 1.5, 3)
    assert [[at for *_, at in s["words"]] for s in out] == [[0, 6, 9], [0, 5]]  # counted from the new start


def test_flicker_inside_a_sentence_is_ignored():
    words = [(0.0, 1.0, 0), (1.0, 1.2, 4), (1.2, 2.0, 6), (2.0, 2.9, 10)]
    other = seg(4, 7, "Other.")
    for spans in ([(0, 0, 1), (1, 1, 1.2), (0, 1.2, 3)], [(1, 0, .0), (0, 0, 3)]):
        out = speakers.label([seg(0, 3, "One a two three", words), other], activity(*spans, (1, 4, 7)))
        assert said(out) == [("Speaker 1", "One a two three"), ("Speaker 2", "Other.")]


def test_word_positions_match_the_text():
    text = "Ça va ? Oui. Bien"
    words = [("Ça", 0, .3), ("va", .3, .6), ("Oui.", 1, 1.4), ("Bien", 1.5, 2)]
    segment = {"start": 0.0, "end": 2.0, "text": text, "words": [{"word": w, "start": a, "end": b} for w, a, b in words]}
    m = SimpleNamespace(generate=lambda *a, **k: SimpleNamespace(text=text, segments=[segment], language=None))
    r = engines.transcribe(m, "cohere-transcribe-2", np.zeros(16000, np.float32), want_segments=True, want_words=True)
    assert [s["text"] for s in r.segments] == ["Ça va ?", "Oui.", "Bien"]
    assert [[s["text"][at:at + 2] for *_, at in s["words"]] for s in r.segments] == [["Ça", "va"], ["Ou"], ["Bi"]]
    plain = engines.transcribe(m, "cohere-transcribe-2", np.zeros(16000, np.float32), want_segments=True)
    assert all(set(s) == {"id", "start", "end", "text"} for s in plain.segments)  # the HTTP API's format


def test_formats():
    segs = [{"id": i, "start": i, "end": i + 1, "text": t, "speaker": f"Speaker {n}"}
            for i, (n, t) in enumerate([(1, "Hi."), (1, "Ready?"), (2, "Yes.")])]
    assert render_transcript("", segs, "text") == "Speaker 1: Hi. Ready?\n\nSpeaker 2: Yes."
    assert render_transcript("", segs, "timestamps").splitlines()[2] == "[00:00:02] Speaker 2: Yes."
    assert "\nSpeaker 2: Yes.\n" in render_transcript("", segs, "srt")


@pytest.fixture
def heard(monkeypatch):
    """What the speaker model is made to hear, and the audio it was given."""
    h = {"activity": activity((0, 0, 1.5), (1, 1.5, 3), seconds=3), "samples": 0, "calls": 0, "error": None}

    def speaker_activity(model, state, audio, final=False):
        h["calls"] += 1
        h["samples"] += audio.size
        if h["error"]:
            raise h["error"]
        return (h["activity"] if final else h["activity"][:0]), "state"
    monkeypatch.setattr(speakers, "MIN_VOICE_S", 0.4)
    monkeypatch.setattr(engines, "load_speakers", lambda repo, revision=None: object())
    monkeypatch.setattr(engines, "speaker_activity", speaker_activity)
    return h


@pytest.fixture
def labelling(cfg, token, fake_engines, heard, folder):
    cfg.models["speakers"] = ModelConfig("speakers", "speakers", "fake/diarization", preload=False)
    with TestClient(create_app(cfg)) as c:
        c.headers["Authorization"] = f"Bearer {token}"
        yield c


def test_on_by_default_and_optional(labelling, folder, heard):
    file = str(folder / "note.wav")
    r = call(labelling, "transcribe_file", file=file)
    assert r["transcript"] == "Speaker 1: hello there\n\nSpeaker 2: general" and r["speakers"] == 2
    assert heard["samples"] == 32000  # all of it, once
    assert labelling.get(urlsplit(r["download_url"]).path).text.startswith("Speaker 1:")
    plain = call(labelling, "get_transcript", job_id=r["job_id"], speakers=False)
    assert plain["transcript"] == "hello there general" and "speakers" not in plain
    url = urlsplit(plain["download_url"])
    assert labelling.get(f"{url.path}?{url.query}").text == "hello there general\n"
    off = call(labelling, "transcribe_file", file=file, speakers=False)
    assert off["transcript"] == "hello there general" and "speakers" not in off


def test_single_voice_reads_as_before(labelling, folder, heard):
    heard["activity"] = activity((0, 0, 3), seconds=3)
    r = call(labelling, "transcribe_file", file=str(folder / "note.wav"))
    assert r["transcript"] == "hello there general" and "speakers" not in r and "note" not in r


def test_a_failure_costs_only_the_labels(labelling, folder, heard):
    heard["error"] = RuntimeError("broken")
    r = call(labelling, "transcribe_file", file=str(folder / "note.wav"))
    assert r["status"] == "done" and r["transcript"] == "hello there general" and "could not" in r["note"]
    assert heard["calls"] == 1
    assert "note" not in call(labelling, "transcribe_file", file=str(folder / "note.wav"), speakers=False)


def test_speaker_model_is_not_offered_for_transcription(labelling):
    assert "speakers" not in [m["id"] for m in labelling.get("/v1/models").json()["data"]]
    r = call(labelling, "list_models")
    assert r["speaker_labels"] is True and "speakers" not in [m["name"] for m in r["models"]]


def test_config(cfg):
    path = cfg.source[0]
    base = path.read_text()
    assert cfg.speaker_model is None  # configs without the section keep working
    path.write_text(base + '\n[speakers]\nrepo = "x/diar"\n')
    m = load_config(path).speaker_model
    assert m.repo == "x/diar" and not m.preload and m.idle_unload_s == 600
    path.write_text(base + '\n[speakers]\nrepo = "x/diar"\nenabled = false\n')
    assert load_config(path).speaker_model is None
