"""Test fixtures: a config and fake models, so the HTTP layer is tested without MLX or downloads."""

from __future__ import annotations

import ctypes
import platform
import textwrap
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient


def _graphics_chip() -> bool:
    """MLX aborts the whole process (a crash report, no Python error) if it finds no Metal device."""
    if platform.system() != "Darwin":
        return True
    find = ctypes.CDLL("/System/Library/Frameworks/Metal.framework/Metal").MTLCreateSystemDefaultDevice
    find.restype = ctypes.c_void_p
    return bool(find())


if not _graphics_chip():
    pytest.exit("No access to the graphics chip, which MLX needs: run the tests outside the sandbox.", returncode=3)

from voiceserver import engines
from voiceserver.app import create_app
from voiceserver.config import load_config
from voiceserver.tokens import TokenStore

CONFIG = """
[server]
tokens_file = "{tokens}"
log_dir = "{tmp}/logs"
max_upload_mb = 1
max_input_chars = 200

[stt]
default = "whisper-turbo"
[stt.aliases]
"whisper-1" = "whisper-turbo"
"gpt-live-transcribe" = "whisper-turbo"
[stt.models.whisper-turbo]
repo = "fake/whisper-large-v3-turbo"
[stt.models.parakeet]
repo = "fake/parakeet-tdt"
preload = false

[tts]
default = "quality"
[tts.aliases]
"tts-1" = "fast"
"tts-1-hd" = "quality"
[tts.voice_aliases]
alloy = "default"
nova = "bright"

[tts.models.fast]
repo = "fake/Kokoro-82M"
languages = ["en", "fr"]
fallback = "quality"
default_voice = "default"
max_queue = 2
[tts.models.fast.voices.default]
en = {{ speaker = "af_heart" }}
fr = {{ speaker = "ff_siwis" }}
[tts.models.fast.voices.bright]
"*" = {{ speaker = "af_bella" }}

[tts.models.quality]
repo = "fake/chatterbox"
languages = ["en", "fr", "de"]
default_voice = "default"
[tts.models.quality.voices.default]
"*" = {{}}
"""


class FakeSTT:
    pass


class FakeTTS:
    sample_rate = 24000


@pytest.fixture
def calls():
    return []


@pytest.fixture
def fake_engines(monkeypatch, calls):
    def transcribe(model, repo, audio, *, language=None, prompt=None, temperature=None, want_segments=False,
                   want_words=False):
        calls.append(("stt", repo, language, prompt, audio.size))
        segs = [{"id": 0, "start": 0.0, "end": 1.5, "text": "hello there"},
                {"id": 1, "start": 1.5, "end": 3.25, "text": "general"}] if want_segments else []
        return engines.Transcript(text="hello there general", language=language or "en",
                                  duration=audio.size / 16000, segments=segs)

    def synthesize(model, repo, text, *, voice, language=None, speed=1.0, instructions=None, stream=False,
                   streaming_interval=0.6):
        calls.append(("tts", repo, text, voice.speaker, language, speed))
        if "explode" in text:
            raise ValueError("unknown voice")
        for _ in range(2):
            yield np.sin(np.linspace(0, 200, 2400)).astype(np.float32) * 0.3, 24000

    monkeypatch.setattr(engines, "load_stt", lambda repo, revision=None: FakeSTT())
    monkeypatch.setattr(engines, "load_tts", lambda repo, revision=None: FakeTTS())
    monkeypatch.setattr(engines, "transcribe", transcribe)
    monkeypatch.setattr(engines, "synthesize", synthesize)
    monkeypatch.setattr(engines, "release", lambda: None)


@pytest.fixture
def cfg(tmp_path: Path):
    tokens = tmp_path / "private" / "tokens.json"
    path = tmp_path / "config.toml"
    path.write_text(textwrap.dedent(CONFIG.format(tokens=tokens, tmp=tmp_path)))
    return load_config(path)


@pytest.fixture
def token(cfg):
    return TokenStore(cfg.server.tokens_file).add("tester")


@pytest.fixture
def client(cfg, token, fake_engines):
    with TestClient(create_app(cfg)) as c:
        c.headers["Authorization"] = f"Bearer {token}"
        yield c


@pytest.fixture
def wav_bytes():
    import subprocess
    out = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                          "sine=frequency=440:duration=2", "-ac", "1", "-ar", "16000", "-f", "wav", "pipe:1"],
                         capture_output=True, check=True).stdout
    return out


@pytest.fixture
def ogg_bytes():
    import subprocess
    return subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
                           "sine=frequency=300:duration=2", "-ac", "1", "-ar", "48000", "-c:a", "libopus",
                           "-f", "ogg", "pipe:1"], capture_output=True, check=True).stdout


# --- this machine's own files -------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _own_model_lock(tmp_path_factory, monkeypatch):
    """The pins and the list of downloads are this machine's state: every test gets its own."""
    from voiceserver import modellock
    folder = tmp_path_factory.mktemp("machine")
    monkeypatch.setattr(modellock, "LOCK_PATH", folder / "models.lock.json")
    monkeypatch.setattr(modellock, "REGISTRY", folder / "downloaded.json")


@pytest.fixture(autouse=True, scope="session")
def _real_files_stay_as_they_are():
    """Fails the run if a test changed a file of the installed server."""
    root = Path(__file__).resolve().parents[1]
    real = [root / n for n in ("models.lock.json", "runtime.lock", "uv.lock", "config.toml", "config.local.toml")]
    read = lambda: {p.name: p.read_bytes() if p.exists() else None for p in real}  # noqa: E731
    before = read()
    yield
    changed = [n for n, data in read().items() if data != before[n]]
    assert not changed, f"a test changed real files of this server: {changed}"


@pytest.fixture(autouse=True)
def _tests_stay_in_their_own_process(monkeypatch):
    """`logs` becomes its script; a test that gets there by mistake would end the whole run."""
    def refuse(path, args):
        raise AssertionError(f"a test tried to become {args}")
    monkeypatch.setattr("os.execv", refuse)
