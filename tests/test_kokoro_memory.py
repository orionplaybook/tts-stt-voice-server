"""Kokoro's text readers are made once and used again, however often it is loaded (engines._keep_readers)."""
import pytest

from voiceserver import engines


def test_each_reader_is_made_once(monkeypatch):
    en, espeak = pytest.importorskip("misaki.en"), pytest.importorskip("misaki.espeak")
    made = []

    def fake(name):
        def __init__(self, **kw):
            made.append((name, tuple(sorted(kw.items()))))
        return type(name, (), {"__init__": __init__})
    for module, name in ((espeak, "EspeakFallback"), (espeak, "EspeakG2P"), (en, "G2P")):
        assert callable(getattr(module, name)), f"misaki has no {name} any more: see engines._keep_readers"
        monkeypatch.setattr(module, name, fake(name))
    engines._keep_readers()
    engines._keep_readers()  # each load calls it: it must not wrap twice
    for _ in range(3):  # as KokoroPipeline does for American, British and French
        for british in (False, True):
            en.G2P(trf=False, british=british, fallback=espeak.EspeakFallback(british=british), unk="")
        espeak.EspeakG2P(language="fr-fr")
    assert [n for n, _ in made].count("G2P") == 2 and [n for n, _ in made].count("EspeakFallback") == 2
    assert [n for n, _ in made].count("EspeakG2P") == 1


def test_the_pipeline_still_makes_its_readers_through_misaki():
    """The names are replaced in misaki's modules, so mlx-audio has to look them up there each time."""
    import inspect
    pipeline = pytest.importorskip("mlx_audio.tts.models.kokoro.pipeline")
    source = inspect.getsource(pipeline.KokoroPipeline.__init__)
    assert all(call in source for call in ("espeak.EspeakFallback(", "en.G2P(", "espeak.EspeakG2P("))


def test_only_kokoro_asks_for_it(monkeypatch):
    utils = pytest.importorskip("mlx_audio.tts.utils")
    calls = []
    monkeypatch.setattr(utils, "load_model", lambda repo, **kw: repo)
    monkeypatch.setattr(engines, "_keep_readers", lambda: calls.append(1))
    engines.load_tts("x/chatterbox")
    assert calls == []
    engines.load_tts("x/Kokoro-82M")
    assert calls == [1]
