"""Audio decoding and encoding through ffmpeg.

Every upload is decoded by ffmpeg (Ogg/Opus voice notes, m4a, mp3, wav, webm, flac...) to
mono float32 at the rate the model wants. Synthesized audio is encoded the same way. ffmpeg
runs as a subprocess. It reads its input from an open file, not a pipe: m4a and mp4 recordings often
keep their index at the end, and ffmpeg must seek to find it. An upload is therefore written to a
nameless temporary file that disappears when it is closed.
"""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import threading
from collections.abc import Iterator
from typing import BinaryIO

import numpy as np

# OpenAI speech response formats -> (ffmpeg output args, content type)
SPEECH_FORMATS: dict[str, tuple[list[str], str]] = {
    "mp3": (["-f", "mp3", "-c:a", "libmp3lame", "-b:a", "128k"], "audio/mpeg"),
    "opus": (["-f", "ogg", "-c:a", "libopus", "-b:a", "64k"], "audio/ogg"),
    "aac": (["-f", "adts", "-c:a", "aac", "-b:a", "128k"], "audio/aac"),
    "flac": (["-f", "flac", "-c:a", "flac"], "audio/flac"),
    "wav": (["-f", "wav", "-c:a", "pcm_s16le"], "audio/wav"),
    "pcm": (["-f", "s16le", "-c:a", "pcm_s16le"], "audio/pcm"),
}
# OpenAI's own pcm format is 24 kHz; Hermes expects that unless told otherwise.
PCM_RATE = 24000
OPUS_RATES = (8000, 12000, 16000, 24000, 48000)


class AudioError(ValueError):
    """The upload could not be decoded as audio."""


def ffmpeg_path() -> str:
    path = shutil.which("ffmpeg") or next(
        (p for p in ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg") if shutil.which(p)), None)
    if not path:
        raise RuntimeError("ffmpeg not found on PATH (install it, e.g. `brew install ffmpeg`)")
    return path


def decode(data: bytes, sample_rate: int = 16000, timeout: float = 60.0,
           max_seconds: float | None = 30 * 60) -> np.ndarray:
    """Any container/codec ffmpeg understands -> mono float32 at sample_rate. Decoding stops at
    max_seconds (+1 s to detect overruns): a small, highly compressed upload can otherwise expand
    to hours of samples, gigabytes in memory, before any queue limit applies."""
    with tempfile.TemporaryFile() as f:
        f.write(data)
        f.seek(0)
        proc = subprocess.run(_decoder_args(sample_rate, max_seconds), stdin=f, capture_output=True, timeout=timeout)
    if proc.returncode != 0 or not proc.stdout:
        raise _undecodable(proc.stderr)
    if max_seconds and len(proc.stdout) > max_seconds * sample_rate * 4:
        raise AudioError(f"audio longer than {max_seconds / 60:g} minutes")
    return np.frombuffer(proc.stdout, dtype=np.float32)  # read-only view, no second copy


def _decoder_args(sample_rate: int, max_seconds: float | None) -> list[str]:
    limit = ["-t", f"{max_seconds + 1:g}"] if max_seconds else []
    # The whitelist keeps a crafted playlist from making ffmpeg open other files or URLs.
    return [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin", "-protocol_whitelist", "fd",
            "-fd", "0", "-i", "fd:", "-vn", "-ac", "1", "-ar", str(sample_rate), *limit, "-f", "f32le", "pipe:1"]


def _undecodable(stderr: bytes) -> AudioError:
    reason = stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["no audio stream"]
    return AudioError(f"could not decode audio: {reason[0]}")


def iter_pieces(f: BinaryIO, *, max_seconds: float, sample_rate: int = 16000, piece_s: float = 10.0,
                search_s: float = 4.0) -> Iterator[tuple[float, np.ndarray]]:
    """Decode an open file piece by piece: (start in seconds, samples), each at most piece_s long and
    cut at the quietest moment of its last search_s seconds. ffmpeg waits while a piece is being
    transcribed, so memory stays flat however long the recording is. 10 s, as in engines.split_at_pauses:
    on 6 minutes of joined English clips Whisper turbo skipped sentences with 20 and 30 s pieces (14% and
    7% of words wrong, against 4%). Cohere Transcribe 2 does as well with any of these lengths."""
    f.seek(0)
    want, search, frame = int(piece_s * sample_rate), int(search_s * sample_rate), int(0.03 * sample_rate)
    buf, start = np.empty(0, dtype=np.float32), 0
    with tempfile.TemporaryFile() as err:
        proc = subprocess.Popen(_decoder_args(sample_rate, max_seconds), stdin=f, stdout=subprocess.PIPE, stderr=err)
        try:
            assert proc.stdout is not None
            while True:
                data = proc.stdout.read((want - buf.size) * 4)
                if len(data) < 4:
                    break
                buf = np.concatenate([buf, np.frombuffer(data[:len(data) // 4 * 4], dtype=np.float32)])
                if buf.size < want:
                    break
                tail = buf[want - search:].astype(np.float64) ** 2
                cut = want - search + int(np.argmin(np.convolve(tail, np.ones(frame) / frame, mode="valid"))) + frame // 2
                yield start / sample_rate, buf[:cut]
                start, buf = start + cut, buf[cut:]
                if start > max_seconds * sample_rate:
                    break
            if start + buf.size > max_seconds * sample_rate:
                raise AudioError(f"audio longer than {max_seconds / 60:g} minutes")
            if proc.wait(timeout=30) != 0 or start + buf.size == 0:
                err.seek(0)
                raise _undecodable(err.read())
            if buf.size:
                yield start / sample_rate, buf
        finally:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
            if proc.stdout:
                proc.stdout.close()


def is_silent(samples: np.ndarray, threshold: float = 0.001) -> bool:
    """Nothing above about -60 dBFS."""
    return not samples.size or float(np.abs(samples).max()) < threshold


def _out_rate(fmt: str, sample_rate: int) -> int:
    if fmt == "pcm":
        return PCM_RATE
    if fmt == "opus" and sample_rate not in OPUS_RATES:
        return 48000
    return sample_rate


def output_rate(fmt: str, sample_rate: int) -> int:
    """Sample rate of the encoded output for a model producing sample_rate."""
    return _out_rate(fmt, sample_rate)


def _encoder_args(fmt: str, sample_rate: int) -> list[str]:
    args, _ = SPEECH_FORMATS[fmt]
    return [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-nostdin",
            "-f", "f32le", "-ar", str(sample_rate), "-ac", "1", "-i", "pipe:0",
            "-ar", str(_out_rate(fmt, sample_rate)), "-ac", "1", *args, "pipe:1"]


def encode(samples: np.ndarray, sample_rate: int, fmt: str, timeout: float = 120.0) -> bytes:
    proc = subprocess.run(_encoder_args(fmt, sample_rate), input=_f32(samples).tobytes(),
                          capture_output=True, timeout=timeout)
    if proc.returncode != 0:
        raise RuntimeError("ffmpeg encode failed: " + proc.stderr.decode("utf-8", "replace")[-300:])
    return proc.stdout


def pcm16(samples: np.ndarray, sample_rate: int, target_rate: int = PCM_RATE) -> bytes:
    """Raw little-endian int16 mono, resampled in numpy (cheap enough for speech, no ffmpeg hop)."""
    x = _f32(samples)
    if sample_rate != target_rate and x.size:
        n = int(round(x.size * target_rate / sample_rate))
        x = np.interp(np.linspace(0, x.size - 1, n), np.arange(x.size), x).astype(np.float32)
    return (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2").tobytes()


def _f32(samples: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(samples, dtype=np.float32).reshape(-1))


class StreamEncoder:
    """Feed float32 chunks in, read encoded bytes out while synthesis is still running."""

    def __init__(self, fmt: str, sample_rate: int):
        self._proc = subprocess.Popen(_encoder_args(fmt, sample_rate), stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._out: list[bytes] = []
        self._lock = threading.Lock()
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def _read(self) -> None:
        assert self._proc.stdout is not None
        while chunk := self._proc.stdout.read1(65536):
            with self._lock:
                self._out.append(chunk)

    def feed(self, samples: np.ndarray) -> bytes:
        assert self._proc.stdin is not None
        self._proc.stdin.write(_f32(samples).tobytes())
        self._proc.stdin.flush()
        return self.take()

    def take(self) -> bytes:
        with self._lock:
            out, self._out = b"".join(self._out), []
        return out

    def close(self) -> bytes:
        if self._proc.stdin and not self._proc.stdin.closed:
            self._proc.stdin.close()
        self._reader.join(timeout=30)
        self._proc.wait(timeout=30)
        return self.take()

    def kill(self) -> None:
        if self._proc.poll() is None:
            self._proc.kill()
        self._proc.wait(timeout=5)


def iter_chunks(samples: np.ndarray, size: int) -> Iterator[np.ndarray]:
    for i in range(0, samples.size, size):
        yield samples[i:i + size]
