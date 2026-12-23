"""Cohere Transcribe 2: the language is never silently English, and times come from its words."""

from types import SimpleNamespace

import numpy as np
import pytest

from voiceserver import engines

REPO = "mlx-community/cohere-transcribe-2.0-8bit"


class FakeModel:
    def __init__(self, text, words, aligns=True):
        self.text, self.words, self.aligns, self.calls = text, words, aligns, []

    def generate(self, audio, **kw):
        self.calls.append(kw)
        if kw.get("word_timestamps") and not self.aligns:
            raise ValueError("No feasible word boundary alignment for this transcript")
        seg = {"start": 0.0, "end": 4.0, "text": self.text}
        if kw.get("word_timestamps"):
            seg["words"] = [{"word": w, "start": a, "end": b} for w, a, b in self.words]
        return SimpleNamespace(text=self.text, segments=[seg], language=kw["language"])


def run(model, language=None, segments=False):
    return engines.transcribe(model, REPO, np.zeros(16000, np.float32), language=language, prompt="Names",
                              want_segments=segments)


@pytest.mark.parametrize("asked, given", [("fr-CA", "fr"), ("German", "de"), (None, None), ("auto", None), ("ru", None)])
def test_language(asked, given):
    m = FakeModel("bonjour", [])
    r = run(m, asked)
    assert m.calls == [{"language": given}]  # no prompt: the model takes none
    assert r.text == "bonjour"


def test_first_version_is_another_model():
    assert engines.stt_family("mlx-community/cohere-transcribe-03-2026-mlx-8bit") == "generic"
    assert engines.stt_family("mlx-community/cohere-transcribe-2.0-nano-8bit") == "cohere-transcribe-2"


def test_sentences_are_timed_and_keep_their_punctuation():
    m = FakeModel("Ça va ? Oui, très bien. Merci", [
        ("Ça", 0.1, 0.3), ("va", 0.3, 0.5), ("Oui,", 1.0, 1.2), ("très", 1.2, 1.4), ("bien.", 1.4, 1.8), ("Merci", 2.5, 3)])
    assert [(s["id"], s["start"], s["end"], s["text"]) for s in run(m, "fr", True).segments] == [
        (0, 0.1, 0.5, "Ça va ?"), (1, 1.0, 1.8, "Oui, très bien."), (2, 2.5, 3.0, "Merci")]


def test_long_speech_without_punctuation_is_still_split():
    words = [(f"w{i}", float(i), i + 0.9) for i in range(20)]
    segments = run(FakeModel(" ".join(w for w, _, _ in words), words), "en", True).segments
    assert len(segments) == 3 and all(s["end"] - s["start"] <= 8 for s in segments)
    assert " ".join(s["text"] for s in segments) == " ".join(w for w, _, _ in words)


def test_text_survives_when_words_cannot_be_timed():
    m = FakeModel("Hello there", [("Hello", 0, 1)], aligns=False)
    r = run(m, "en", True)
    assert r.text == "Hello there" and [s["text"] for s in r.segments] == ["Hello there"] and len(m.calls) == 2
    assert [s["text"] for s in run(FakeModel("Hello there", [("other", 0, 1)]), "en", True).segments] == ["Hello there"]
