"""Transcribing whole files for agents: where a file may come from, and long-running jobs.

A file reaches the server in one of two ways:
  - a path, if it lies in a folder listed in [mcp].audio_dirs (or mapped in [mcp.path_map], for
    clients in a container whose paths differ from this Mac's); a consumer with an entry in
    [mcp.consumers] has the folders named there instead;
  - an upload: the client asks for a one-time link, PUTs the bytes there, then names "upload:<id>".

A recording is decoded and transcribed piece by piece (at most 10 s each, cut at pauses), so an hour
of audio never sits in memory and a live voice request gets the model between two pieces. With a
[speakers] model, the same pieces also go through it, and the two results are joined at the end:
who speaks, and where nobody does (see pauses.py).
Transcripts are kept in memory only, for [mcp].keep_minutes, and belong to the consumer that asked.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import logging
import os
import secrets
import shutil
import stat
import tempfile
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from . import audio, engines, pauses, speakers
from .config import McpConfig, ModelConfig
from .runtime import Busy, QueueTimeout, Runtime

log = logging.getLogger("voiceserver")
UPLOAD_PREFIX = "upload:"
MAX_OPEN_UPLOADS = 8   # per consumer
MAX_ACTIVE_JOBS = 8    # per consumer
MAX_SCANNED = 20_000   # directory entries looked at for one listing
MEDIA = frozenset(".aac .aif .aifc .aiff .amr .avi .caf .flac .m4a .m4b .m4v .mka .mkv .mov .mp3 .mp4 .mpeg .mpg "
                  ".oga .ogg .opus .wav .webm .wma .wmv .3gp".split())


class FileError(Exception):
    """A problem the agent can act on; `code` is shown in brackets in front of the message."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@dataclass
class Upload:
    id: str
    consumer: str
    name: str
    path: Path
    expires: float
    state: str = "waiting"             # waiting -> receiving -> ready


@dataclass
class Job:
    id: str
    secret: str                        # names the transcript's download link
    consumer: str
    source: str                        # file name only, for display
    model: str
    pause_s: float = 0                 # silences to note, as asked for in transcribe_file
    expires: float = float("inf")
    status: str = "queued"             # queued -> running -> done | failed
    error: FileError | None = None
    texts: list[str] = field(default_factory=list)
    segments: list[dict[str, Any]] = field(default_factory=list)
    labelled: list[dict[str, Any]] = field(default_factory=list)  # with speakers; empty if one voice
    speaker_note: str = ""             # why there are no labels, if that needs saying
    languages: Counter = field(default_factory=Counter)
    audio_s: float = 0.0               # transcribed so far
    finished: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None

    @property
    def text(self) -> str:
        return " ".join(self.texts)

    @property
    def language(self) -> str | None:
        return self.languages.most_common(1)[0][0] if self.languages else None

    @property
    def speakers(self) -> int:
        return len({s["speaker"] for s in self.labelled})


class FileJobs:
    def __init__(self, cfg: McpConfig, runtime: Runtime):
        self.cfg, self.runtime = cfg, runtime
        self.uploads: dict[str, Upload] = {}
        self.jobs: dict[str, Job] = {}
        self._one_at_a_time = asyncio.Semaphore(1)
        self._spool: Path | None = None
        self._reaper: asyncio.Task | None = None

    async def start(self) -> None:
        self._spool = Path(tempfile.mkdtemp(prefix="voice-server-"))  # mode 700
        self._reaper = asyncio.create_task(self._reap())

    async def stop(self) -> None:
        tasks = [t for t in (self._reaper, *(j.task for j in self.jobs.values())) if t and not t.done()]
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if self._spool:
            shutil.rmtree(self._spool, ignore_errors=True)

    async def _reap(self) -> None:
        while True:
            await asyncio.sleep(30)
            self.expire()

    def expire(self, now: float | None = None) -> None:
        now = now or time.monotonic()
        for u in [u for u in self.uploads.values() if u.expires < now and u.state != "receiving"]:
            del self.uploads[u.id]
            u.path.unlink(missing_ok=True)  # a job already reading it keeps its open file
        for j in [j for j in self.jobs.values() if j.expires < now]:
            del self.jobs[j.id]

    def _ttl(self) -> float:
        return time.monotonic() + self.cfg.keep_minutes * 60

    # --- uploads ------------------------------------------------------------------------

    def new_upload(self, consumer: str, name: str) -> Upload:
        self.expire()
        if sum(u.consumer == consumer for u in self.uploads.values()) >= MAX_OPEN_UPLOADS:
            raise FileError("too_many_uploads", f"{MAX_OPEN_UPLOADS} uploads are already open; use one of "
                                                f"them, or wait (they expire after {self.cfg.keep_minutes:g} minutes)")
        uid = secrets.token_urlsafe(24)
        assert self._spool is not None
        u = Upload(uid, consumer, Path(name).name[:200] or "audio", self._spool / uid, self._ttl())
        self.uploads[uid] = u
        return u

    async def receive(self, uid: str, chunks) -> int:
        """Store the body of one PUT. The link works once; a failed transfer can be retried."""
        self.expire()
        u = self.uploads.get(uid)
        if u is None:
            raise FileError("unknown_upload", "unknown or expired upload link")
        if u.state != "waiting":
            raise FileError("upload_used", "this upload link was already used")
        u.state, size = "receiving", 0
        limit = int(self.cfg.max_file_mb * 2**20)
        try:
            fd = os.open(u.path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                async for chunk in chunks:
                    size += len(chunk)
                    if size > limit:
                        raise FileError("file_too_large", f"file larger than {self.cfg.max_file_mb:g} MB")
                    await asyncio.to_thread(f.write, chunk)
            if not size:
                raise FileError("empty_file", "the upload was empty")
            u.state, u.expires = "ready", self._ttl()
            return size
        finally:
            if u.state != "ready":
                u.path.unlink(missing_ok=True)
                u.state = "waiting"

    # --- opening a file -----------------------------------------------------------------

    def open(self, file: str, consumer: str) -> tuple[BinaryIO, str]:
        """(open file, display name) for "upload:<id>" or a path in an allowed folder."""
        file = file.strip()
        if file.startswith(UPLOAD_PREFIX):
            u = self.uploads.get(file[len(UPLOAD_PREFIX):])
            if u is None or u.consumer != consumer:
                raise FileError("unknown_upload", "unknown or expired upload; call prepare_upload again")
            if u.state != "ready":
                raise FileError("upload_missing", "nothing was uploaded yet: send the file to the upload_url first")
            return u.path.open("rb"), u.name
        real = self._allowed(file, consumer)
        try:
            # O_NONBLOCK: a named pipe must not hang the open; fstat below refuses it.
            fd = os.open(real, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
        except FileNotFoundError:
            raise FileError("file_not_found", f"no such file: {file}") from None
        except OSError as e:
            raise FileError("file_unreadable", f"the server may not read {file} ({e.strerror}). macOS restricts some "
                            "folders for background services; use prepare_upload instead") from None
        f = os.fdopen(fd, "rb")
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            f.close()
            raise FileError("not_a_file", f"not a regular file: {file}")
        if st.st_size > self.cfg.max_file_mb * 2**20:
            f.close()
            raise FileError("file_too_large", f"file larger than {self.cfg.max_file_mb:g} MB")
        return f, real.name

    def _allowed(self, file: str, consumer: str) -> Path:
        folders = self.cfg.folders(consumer)
        path = Path(file)
        # The longest mapped prefix wins: "/data/audio" before "/data".
        for prefix in sorted(folders.path_map, key=len, reverse=True):
            if path.is_relative_to(prefix):
                path = folders.path_map[prefix] / path.relative_to(prefix)
                break
        else:
            path = path.expanduser() if file.startswith("~/") else path
        roots = [Path(os.path.realpath(r)) for r in (*folders.audio_dirs, *folders.path_map.values())]
        real = Path(os.path.realpath(path))  # follows links and "..": what counts is where the file is
        if not path.is_absolute() or not any(real.is_relative_to(r) for r in roots):
            # Same answer whether or not the file exists: no probing of other folders.
            raise FileError("path_not_allowed", "the server reads paths only in its configured audio folders, and "
                            "this is not one of them. Call prepare_upload and send the file instead")
        return real

    def recordings(self, consumer: str, name: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
        """Audio and video files in the consumer's folders, newest first, each under the path the client
        uses for it; and the folders that could not be read."""
        folders = self.cfg.folders(consumer)
        found: dict[str, tuple[float, dict[str, Any]]] = {}
        unreadable: list[str] = []
        scanned = 0
        for shown, root in [(d, d) for d in folders.audio_dirs] + [(Path(k), v) for k, v in folders.path_map.items()]:
            top = os.path.realpath(root)
            for folder, subfolders, files in os.walk(top, onerror=lambda e: unreadable.append(
                    str(shown / os.path.relpath(e.filename, top)))):
                subfolders[:] = sorted(d for d in subfolders if not d.startswith("."))
                scanned += len(files) + len(subfolders)
                for f in files:
                    path = os.path.join(folder, f)
                    if f.startswith(".") or os.path.splitext(f)[1].lower() not in MEDIA or path in found \
                            or (name and name.lower() not in f.lower()):
                        continue
                    try:
                        st = os.lstat(path)
                    except OSError:
                        continue  # gone since the folder was read
                    if stat.S_ISREG(st.st_mode):  # a link could point outside the folder
                        found[path] = (st.st_mtime, {
                            "file": str(shown / os.path.relpath(path, top)), "size_mb": round(st.st_size / 2**20, 1),
                            "modified": dt.datetime.fromtimestamp(st.st_mtime).astimezone().isoformat(timespec="minutes")})
                if scanned > MAX_SCANNED:
                    break
        return [r for _, r in sorted(found.values(), key=lambda x: x[0], reverse=True)], unreadable

    # --- jobs ---------------------------------------------------------------------------

    def submit(self, f: BinaryIO, source: str, consumer: str, model: ModelConfig, *, language: str | None,
               prompt: str | None, label_speakers: bool = True, pause_s: float = 0) -> Job:
        self.expire()
        if sum(j.consumer == consumer and not j.finished.is_set() for j in self.jobs.values()) >= MAX_ACTIVE_JOBS:
            f.close()
            raise FileError("busy", f"{MAX_ACTIVE_JOBS} transcriptions are already waiting; collect those first")
        job = Job(secrets.token_hex(6), secrets.token_urlsafe(24), consumer, source, model.name, pause_s)
        self.jobs[job.id] = job
        job.task = asyncio.create_task(self._run(job, f, model, language, prompt, label_speakers))
        job.task.add_done_callback(lambda _t: f.close())
        return job

    def get(self, job_id: str, consumer: str) -> Job:
        self.expire()
        job = self.jobs.get(job_id.strip())
        if job is None or job.consumer != consumer:
            raise FileError("unknown_job", "unknown or expired job_id; call transcribe_file again")
        return job

    def by_secret(self, secret: str) -> Job | None:
        self.expire()
        return next((j for j in self.jobs.values() if secrets.compare_digest(j.secret.encode(), secret.encode())
                     and j.status == "done"), None)

    async def _run(self, job: Job, f: BinaryIO, model: ModelConfig, language: str | None, prompt: str | None,
                   label_speakers: bool) -> None:
        started = time.perf_counter()
        voices = _Voices(self, job, label_speakers) if self.runtime.cfg.speaker_model else None
        try:
            async with self._one_at_a_time:
                job.status = "running"
                pieces = audio.iter_pieces(f, max_seconds=self.cfg.max_audio_minutes * 60)
                try:
                    while (piece := await asyncio.to_thread(next, pieces, None)) is not None:
                        await self._piece(job, model, *piece, language, prompt)
                        if voices:
                            await voices.hear(piece[1])
                    if voices:
                        await voices.finish()
                finally:
                    with contextlib.suppress(ValueError):  # cancelled while it was still decoding
                        pieces.close()
            job.status = "done"
        except FileError as e:
            job.error = e
        except audio.AudioError as e:
            job.error = FileError("bad_audio", str(e))
        except asyncio.TimeoutError:
            job.error = FileError("timeout", "the model took too long")
        except Exception as e:  # noqa: BLE001 - reported to the agent, not lost in a task
            log.exception("file transcription failed model=%s", model.name)
            job.error = FileError("transcription_failed", type(e).__name__)
        finally:
            if job.status != "done":
                job.status = "failed"
                job.error = job.error or FileError("cancelled", "the server is stopping")
            job.expires = self._ttl()
            job.finished.set()
            log.info("file job=%s consumer=%s model=%s status=%s audio_s=%.1f speakers=%s took=%.1fs%s", job.id,
                     job.consumer, job.model, job.status, job.audio_s, job.speakers or "-", time.perf_counter() - started,
                     f" error={job.error.code}" if job.error else "")

    async def _piece(self, job: Job, model: ModelConfig, start_s: float, pcm, language, prompt) -> None:
        end_s = start_s + pcm.size / engines.STT_RATE
        if not audio.is_silent(pcm):  # models invent words for silence
            r = await self._patiently(model, lambda m: engines.transcribe(
                m, model.repo, pcm, language=language, prompt=prompt, want_segments=True, want_words=True))
            if r.text:
                job.texts.append(r.text)
                if r.language:
                    job.languages[r.language] += pcm.size
                timed = [s for s in r.segments if s["end"] > s["start"]]
                for s in timed or [{"start": 0.0, "end": end_s - start_s, "text": r.text}]:
                    job.segments.append({"id": len(job.segments), "start": round(start_s + s["start"], 2),
                                         "end": round(min(start_s + s["end"], end_s), 2), "text": s["text"]})
                    if s.get("words"):
                        job.segments[-1]["words"] = [(start_s + a, start_s + b, at) for a, b, at in s["words"]]
        job.audio_s = end_s

    async def _patiently(self, model: ModelConfig, fn):
        while True:
            try:
                return await self.runtime.run(model, fn)
            except (Busy, QueueTimeout):  # live requests come first; a file can wait
                await asyncio.sleep(0.5)


class _Voices:
    """Follows who speaks through one recording. A failure here costs the labels, not the transcript."""

    def __init__(self, jobs: FileJobs, job: Job, label: bool):
        self.label = label
        self.jobs, self.job, self.model = jobs, job, jobs.runtime.cfg.speaker_model
        self.state: Any = None
        self.rows: list[np.ndarray] = []
        self.failed = False

    async def hear(self, pcm: np.ndarray, final: bool = False) -> None:
        if self.failed:
            return
        try:
            rows, self.state = await self.jobs._patiently(
                self.model, lambda m: engines.speaker_activity(m, self.state, pcm, final))
            self.rows.append(rows)
        except Exception:  # noqa: BLE001
            log.exception("speaker labels failed job=%s", self.job.id)
            self.failed, self.state, self.rows = True, None, []
            if self.label:
                self.job.speaker_note = "Speakers could not be labelled this time (see the server's log)."

    async def finish(self) -> None:
        await self.hear(np.empty(0, dtype=np.float32), final=True)
        if self.rows:
            await asyncio.to_thread(self._apply, np.concatenate(self.rows))

    def _apply(self, activity: np.ndarray) -> None:
        pauses.narrow(self.job.segments, activity)
        if self.label:
            self.job.labelled = speakers.label(self.job.segments, activity)
