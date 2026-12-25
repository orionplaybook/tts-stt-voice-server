"""voicectl: one command for everything you can do with voice-server.

  voicectl status                      is it running, which models are loaded
  voicectl version                     this tool's version
  voicectl say "Bonjour !"             speak text (plays it; -o file.mp3 saves it)
  voicectl transcribe note.m4a         print the transcript of an audio file
  voicectl tokens add|list|revoke      manage consumer tokens
  voicectl connect claude-code         give Claude Code the file transcription tools (MCP)
  voicectl voices | config            what is configured
  voicectl models [discover|add|remove|load|unload|delete|clean]   list, find, add, remove, load, unload
  voicectl bench stt|tts|memory|report benchmark models
  voicectl selftest                    live round trip in every language
  voicectl update [--check]            update packages and models (tested, rolled back on failure)
  voicectl autoupdate enable|disable|status   weekly automatic update
  voicectl start|stop|restart|logs|check|install|upgrade|uninstall

Run `voicectl <command> --help` for the options of each command.

Talking to the service needs a token. voicectl uses, in order: --token, $VOICE_SERVER_TOKEN, or
its own token, which it creates on first use (consumer "voicectl") and keeps next to the token
store, readable by you only. The server address comes from the config, or --url /
$VOICE_SERVER_URL (for example http://other-mac:8100).

With --json, `version`, `status`, `config`, `tokens add|list` and `models list|discover|add` print
one JSON object on stdout (the Orion Playbook tool contract, version 1), messages on stderr, and on
failure {"error": {"code", "message"}} with exit code 1.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import mimetypes
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path

from . import __version__
from .config import PROJECT_DIR, load_config
from .tokens import NAME_RE, TokenStore

CLI_CONSUMER = "voicectl"
SCRIPTS = PROJECT_DIR / "scripts"
TOOL_ID = "voice"      # the id in orion-tool.json
CONTRACT = 1           # the Orion Playbook tool contract version this voicectl follows


class CliError(Exception):
    """A failure to report: `code` is the short, stable code of the --json error object."""

    def __init__(self, message: str, code: str = "failed"):
        super().__init__(message)
        self.code = code


def _json(args) -> bool:
    return bool(getattr(args, "json", False))


# --- HTTP ---------------------------------------------------------------------------------

class Client:
    """Minimal HTTP client on the standard library (the service environment has no extras)."""

    def __init__(self, base_url: str, token: str | None, timeout: float = 300, cafile: str | None = None):
        self.base_url, self.token, self.timeout = base_url.rstrip("/"), token, timeout
        self.tls = None
        if self.base_url.startswith("https://") and cafile:
            import ssl
            # Trust the server's own (possibly self-signed) certificate; on loopback its name
            # will not match 127.0.0.1, which is fine for a connection that never leaves the Mac.
            self.tls = ssl.create_default_context(cafile=cafile)
            if urllib.parse.urlsplit(self.base_url).hostname in ("127.0.0.1", "::1", "localhost"):
                self.tls.check_hostname = False

    def request(self, method: str, path: str, body: bytes | None = None,
                headers: dict[str, str] | None = None) -> tuple[int, dict[str, str], bytes]:
        h = dict(headers or {})
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(self.base_url + path, data=body, method=method, headers=h)
        try:
            with urllib.request.urlopen(req, timeout=self.timeout, context=self.tls) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise CliError(f"cannot reach voice-server at {self.base_url}: {getattr(e, 'reason', e)}\n"
                           f"  Is it running?  voicectl status") from None

    def json(self, method: str, path: str, payload: dict | None = None) -> dict:
        body = json.dumps(payload).encode() if payload is not None else None
        status, _, data = self.request(method, path, body, {"Content-Type": "application/json"} if body else None)
        check(status, data)
        return json.loads(data)


def check(status: int, data: bytes) -> None:
    if status < 400:
        return
    try:
        message = json.loads(data)["error"]["message"]
    except Exception:
        message = data.decode("utf-8", "replace")[:300]
    hint = {401: "\n  The token was refused. Check --token / $VOICE_SERVER_TOKEN, or remove the saved "
                 "voicectl token so a new one is created."}.get(status, "")
    raise CliError(f"HTTP {status}: {message}{hint}")


def multipart(fields: dict[str, str], file_field: str, path: Path) -> tuple[bytes, str]:
    boundary = "----voicectl" + uuid.uuid4().hex
    parts = []
    for k, v in fields.items():
        parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
    ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="{file_field}"; filename="{path.name}"\r\n'
                 f"Content-Type: {ctype}\r\n\r\n".encode() + path.read_bytes() + b"\r\n")
    parts.append(f"--{boundary}--\r\n".encode())
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


# --- context ------------------------------------------------------------------------------

def base_url(args) -> str:
    if args.url or os.environ.get("VOICE_SERVER_URL"):
        url = (args.url or os.environ["VOICE_SERVER_URL"]).rstrip("/")
        return url[:-3] if url.endswith("/v1") else url
    from .config import base_url as config_base_url
    return config_base_url(load_config(args.config).server)


def saved_token_path(args) -> Path:
    return load_config(args.config).server.tokens_file.with_name("voicectl.token")


def token_for(args) -> str:
    if args.token:
        return args.token
    if os.environ.get("VOICE_SERVER_TOKEN"):
        return os.environ["VOICE_SERVER_TOKEN"]
    path = saved_token_path(args)
    if path.exists():
        return path.read_text().strip()
    # First use on this Mac: create the CLI's own consumer token and keep it, private.
    store = TokenStore(load_config(args.config).server.tokens_file)
    if any(e["name"] == CLI_CONSUMER for e in store.names()):
        store.revoke(CLI_CONSUMER)  # its saved copy is gone: replace it
    token = store.add(CLI_CONSUMER)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token + "\n")
    print(f"(created voicectl's own token, consumer {CLI_CONSUMER!r}, saved in {path})", file=sys.stderr)
    return token


def client(args, auth: bool = True) -> Client:
    return Client(base_url(args), token_for(args) if auth else None, timeout=args.timeout, cafile=_cafile(args))


def _cafile(args) -> str | None:
    if args.url or os.environ.get("VOICE_SERVER_URL"):
        return None  # another server: the system's trust store
    return load_config(args.config).server.tls_cert or None


def run_script(name: str, *extra: str) -> int:
    command = ["/bin/bash", str(SCRIPTS / name), *extra]
    if "logs" in extra:  # becomes the script, so that stopping this command stops the log too
        sys.stdout.flush()
        os.execv(command[0], command)
    return subprocess.call(command)


# --- commands -----------------------------------------------------------------------------

def _launchd_agent(label: str) -> dict | None:
    """The launchd agent's top-level fields (state, pid, runs...), {} if launchd has no such agent,
    None if launchd cannot be asked."""
    try:
        out = subprocess.run(["launchctl", "print", f"gui/{os.getuid()}/{label}"], capture_output=True,
                             text=True, timeout=5)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return {}
    return {k.strip(): v.strip() for line in out.stdout.splitlines()
            if line.startswith("\t") and not line.startswith("\t\t") and " = " in line
            for k, v in [line.split(" = ", 1)]} or {"state": "?"}


def _health(args, url: str) -> tuple[int | None, dict]:
    """(HTTP status, body) of /health, or (None, {}) when nothing answers."""
    try:
        status, _, data = Client(url, None, timeout=5, cafile=_cafile(args)).request("GET", "/health")
    except CliError:
        return None, {}
    try:
        return status, (json.loads(data) if status == 200 else {})
    except ValueError:
        return status, {}


def _processes(agent: dict | None) -> list[dict]:
    """The server's process as `status --json` lists it, from launchd's `pid = N`; [] when launchd
    gives no process id (stopped, or a pid it does not report). Never found by process name."""
    try:
        pid = int((agent or {}).get("pid", ""))
    except ValueError:
        return []
    return [{"name": "voice server", "pid": pid, "role": "tool"}] if pid > 0 else []


def _ffmpeg_version() -> str | None:
    """Of the ffmpeg you installed (Homebrew, for example); no update here moves it."""
    try:
        out = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    m = re.match(r"ffmpeg version (\S+)", out)
    return m[1] if m else None


def cmd_status(args) -> int:
    url = base_url(args)
    label = os.environ.get("VOICE_SERVER_LABEL", "local.voice-server")
    agent = _launchd_agent(label)
    status, health = _health(args, url)
    if _json(args):
        from . import versions
        running = status == 200
        loaded = list(health.get("models", [])) if running else []
        if running:
            message = f"Running, {len(loaded)} model{'' if len(loaded) == 1 else 's'} in memory."
        elif status is None:
            message = f"Stopped: nothing answers on {url}." + ("" if agent else " Start it with: voicectl start")
        else:
            message = f"Not working: {url}/health answers HTTP {status}. See: voicectl logs"
        details = {"launchd_label": label}
        if agent:
            details.update({k: agent[k] for k in ("state", "pid", "runs") if k in agent})
        if health.get("version"):
            details["server_version"] = health["version"]
            details["running_version"] = str(health["version"]).split()[0]  # the server's own, without its packages
        result = {"installed": (PROJECT_DIR / ".venv" / "bin" / "python").exists(), "running": running,
                  "url": url, "service": "unknown" if agent is None else ("loaded" if agent else "not_loaded"),
                  "version": __version__, "loaded_models": [{"name": n, "memory_gb": None} for n in loaded],
                  "message": message, "details": details,
                  "runs_on": versions.runs_on(("mlx-audio", versions.installed("mlx-audio")),
                                              ("MLX", versions.installed("mlx")), ("ffmpeg", _ffmpeg_version()))}
        processes = _processes(agent)
        if processes:
            result["processes"] = processes
        args.emit(result)
        return 0
    if agent:
        print(f"launchd agent {label}: {agent.get('state', '?')}"
              + (f", pid {agent['pid']}" if "pid" in agent else "")
              + (f", started {agent.get('runs', '?')} time(s)" if "runs" in agent else ""))
    else:
        print(f"launchd agent {label}: not loaded (voicectl install, or voicectl start)")
    if status is None:
        print(f"service: not answering on {url}")
        return 0  # stopped is a state, not a failure (`voicectl check` is the monitoring command)
    print(f"service: {url}  {health.get('status', f'HTTP {status}')}, loaded: "
          f"{', '.join(health.get('models', [])) or 'none'}")
    return 0 if status == 200 else 1


def cmd_version(args) -> int:
    if _json(args):
        args.emit({"tool": TOOL_ID, "version": __version__, "contract": CONTRACT})
    else:
        print(f"voicectl {__version__} (Orion Playbook tool contract {CONTRACT})")
    return 0


def cmd_say(args) -> int:
    text = args.text
    if args.file:
        text = Path(args.file).read_text()
    elif text in (None, "-"):
        text = sys.stdin.read()
    text = (text or "").strip()
    if not text:
        raise CliError("nothing to say: give TEXT, --file, or pipe text in")
    fmt = args.format or (Path(args.output).suffix.lstrip(".").replace("ogg", "opus") if args.output else "mp3")
    payload = {"input": text, "response_format": fmt, "speed": args.speed}
    for key in ("model", "voice", "language", "instructions"):
        if getattr(args, key):
            payload[key] = getattr(args, key)
    c = client(args)
    t = time.perf_counter()
    status, headers, data = c.request("POST", "/v1/audio/speech", json.dumps(payload).encode(),
                                      {"Content-Type": "application/json"})
    check(status, data)
    took = time.perf_counter() - t
    if args.output:
        Path(args.output).write_bytes(data)
        print(f"saved {args.output} ({len(data) / 1024:.0f} KB, {fmt}, {took:.1f} s)", file=sys.stderr)
    if not args.output or args.play:
        if fmt == "pcm":
            raise CliError("pcm cannot be played directly; use -o file.pcm or another --format")
        player = shutil.which("afplay")
        if not player:
            raise CliError("no audio player (afplay) found; use -o FILE to save the audio")
        with tempfile.NamedTemporaryFile(suffix="." + ("ogg" if fmt == "opus" else fmt)) as f:
            f.write(data)
            f.flush()
            played = subprocess.run([player, f.name], check=False, capture_output=True, text=True)
        if played.returncode:
            why = (played.stderr or played.stdout).strip().splitlines()
            raise CliError(f"the audio could not be played ({why[-1] if why else f'afplay ended with {played.returncode}'}); "
                           "use -o FILE to save it")
    if args.verbose:
        print(f"{len(text)} characters, {took:.2f} s, {headers.get('x-audio-sample-rate', '?')} Hz", file=sys.stderr)
    return 0


def cmd_transcribe(args) -> int:
    c = client(args)
    rc = 0
    for name in args.files:
        path = Path(name)
        if not path.is_file():
            print(f"error: {name}: no such file", file=sys.stderr)
            rc = 1
            continue
        fields = {"response_format": args.format}
        for key in ("model", "language", "prompt"):
            if getattr(args, key):
                fields[key] = getattr(args, key)
        body, ctype = multipart(fields, "file", path)
        t = time.perf_counter()
        status, _, data = c.request("POST", "/v1/audio/transcriptions", body, {"Content-Type": ctype})
        check(status, data)
        took = time.perf_counter() - t
        out = data.decode("utf-8")
        if args.format == "json":
            out = json.loads(out)["text"] + "\n"
        elif args.format == "verbose_json":
            out = json.dumps(json.loads(out), ensure_ascii=False, indent=1) + "\n"
        if args.output:
            target = Path(args.output) if len(args.files) == 1 else Path(args.output) / (path.stem + _ext(args.format))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(out)
            print(f"{name} -> {target} ({took:.1f} s)", file=sys.stderr)
        else:
            if len(args.files) > 1:
                print(f"== {name}")
            sys.stdout.write(out if out.endswith("\n") else out + "\n")
        if args.verbose:
            print(f"({took:.2f} s)", file=sys.stderr)
    return rc


def _ext(fmt: str) -> str:
    return {"srt": ".srt", "vtt": ".vtt", "verbose_json": ".json"}.get(fmt, ".txt")


def cmd_voices(args) -> int:
    data = client(args).json("GET", "/v1/audio/voices" + (f"?model={args.model}" if args.model else ""))["data"]
    for m in data:
        print(f"{m['model']}  (requested as: {', '.join([m['model']] + m['aliases'])})")
        print(f"  languages: {', '.join(m['languages']) or 'any'}"
              + (f"; other languages go to {m['fallback']}" if m.get("fallback") else ""))
        for v, per_lang in m["voices"].items():
            mark = " (default)" if v == m["default_voice"] else ""
            print(f"  voice {v}{mark}: " + ", ".join(f"{lang}={who}" for lang, who in per_lang.items()))
        if m["openai_voice_names"]:
            print(f"  OpenAI names that map to these: {', '.join(m['openai_voice_names'])}")
        if m["native_voices"] and (args.all or len(m["native_voices"]) <= 12):
            print(f"  its own voices ({len(m['native_voices'])}): {', '.join(m['native_voices'])}")
        elif m["native_voices"]:
            print(f"  its own voices: {len(m['native_voices'])} (voicectl voices --all lists them)")
    return 0


def cmd_models(args) -> int:
    return {"list": models_list, "discover": models_discover, "add": models_add, "remove": models_remove,
            "load": models_load, "unload": models_unload, "rename": models_rename,
            "default": models_default, "delete": models_delete, "clean": models_clean}[args.models_cmd or "list"](args)


def _loaded_models(args) -> set[str] | None:
    """Names of the models in memory, or None when the service does not answer."""
    try:
        return set(json.loads(Client(base_url(args), None, timeout=5, cafile=_cafile(args)).request("GET", "/health")[2])["models"])
    except (CliError, ValueError, KeyError, TypeError):
        return None


# The MCP tools and the actions (orion-tool.json) that take a model of each kind.
USED_BY = {"stt": ["transcribe_file"], "tts": ["say", "voices"]}


# What the default model of each kind is used for.
WHAT = {"stt": "transcription", "tts": "speech"}


def _voice_choices(m) -> dict:
    """The voices the app offers for a text to speech model: those named in the settings, then the
    model's own. "default" is what no voice at all gives, so it is not listed."""
    from . import engines
    named = [v for v in m.voices if not v == m.default_voice == "default"]
    return {"voice": {"named": named, "own": [v for v in engines.native_voices(m.repo) if v not in named]}}


def _model_entries(args) -> list[dict]:
    """The configured models, as `models list --json` gives them."""
    from . import modellock, modelset
    cfg = load_config(args.config)
    loaded = _loaded_models(args)
    sizes = modellock.cached_repos()
    pins = modellock.load()
    local = modelset.read(_local_config(args))
    entries = []
    for m in cfg.models.values():
        pin = pins.get(m.repo, {})
        size = sum(sizes.get(r, 0) for r in [m.repo, *m.extra_repos])
        entry = {"name": m.name, "kind": m.kind, "repo": m.repo, "revision": pin.get("revision"),
                 "default": m.name in (cfg.stt_default, cfg.tts_default) and m.kind != "speakers",
                 "loaded": None if loaded is None else m.name in loaded,
                 "size_gb": round(size / 1e9, 2) if size else None,
                 "aliases": sorted(a for a, t in cfg.aliases.items() if t == m.name),
                 "removable": _why_not_removable(cfg, m.name) is None,
                 "renamable": modelset.has_block(local, m.name),
                 "can_default": [{"title": WHAT[m.kind]}] if m.kind in WHAT and m.name not in (cfg.stt_default, cfg.tts_default) else [],
                 "used_by": USED_BY.get(m.kind, []),
                 "default_for": {cfg.stt_default: ["transcribe_file"], cfg.tts_default: ["say"]}.get(m.name, []),
                 "default_titles": [WHAT[m.kind]] if m.name in (cfg.stt_default, cfg.tts_default) else [],
                 "details": {"preload": m.preload, "idle_unload_s": m.idle_unload_s, "languages": m.languages,
                             "fallback": m.fallback or None, "extra_repos": m.extra_repos,
                             "pinned_on": pin.get("date")}}
        if m.kind == "tts":
            entry["details"]["choices"] = _voice_choices(m)
        if m.notes:
            entry["description"] = m.notes
        entries.append(entry)
    return entries


def _available(args) -> list[dict]:
    """The models that come with the server and are off: `models add` turns them on."""
    cfg = load_config(args.config)
    return [{"name": n, "repo": repo, "kind": about["kind"], "size_gb": about.get("disk_gb"), "note": about.get("notes") or None}
            for n, (_, repo) in cfg.off.items() for about in [cfg.off_about[n]]]


def _unused(cfg) -> dict[str, int]:
    """Downloads of this tool that no configured model uses (repo -> bytes): what `models clean` deletes."""
    from . import modellock
    sizes, needed = modellock.cached_repos(), modellock.required_repos(cfg)
    return {r: sizes[r] for r in sorted(modellock.downloaded() & set(sizes)) if r not in needed}


def models_list(args) -> int:
    from . import modellock
    if _json(args):
        args.emit({"models": _model_entries(args), "available": _available(args), "unused": [
            {"repo": r, "size_gb": round(size / 1e9, 2)} for r, size in _unused(load_config(args.config)).items()]})
        return 0
    cfg = load_config(args.config)
    loaded = _loaded_models(args)
    if loaded is not None:
        state_of = lambda n: "loaded" if n in loaded else "not loaded"  # noqa: E731
    else:
        state_of = lambda n: "service not running"  # noqa: E731
    sizes = modellock.cached_repos()
    pins = modellock.load()
    for kind in ("stt", "tts"):
        default = cfg.stt_default if kind == "stt" else cfg.tts_default
        for m in (m for m in cfg.models.values() if m.kind == kind):
            names = ", ".join([a for a, t in cfg.aliases.items() if t == m.name]) or "-"
            pin = pins.get(m.repo, {})
            size = sum(sizes.get(r, 0) for r in [m.repo, *m.extra_repos]) / 1e9
            when = "preloaded" if m.preload else (f"on demand, unloads after {m.idle_unload_s:g} s" if m.idle_unload_s else "on demand")
            print(f"{kind.upper()} {m.name}{' (default)' if m.name == default else ''}  [{state_of(m.name)}]")
            print(f"    {m.repo} @ {pin.get('revision', 'not pinned')[:10]} ({pin.get('date', '?')}), {size:.1f} GB, {when}")
            print(f"    also answers to: {names}" + (f"; speaks {', '.join(m.languages)}" if m.languages else "")
                  + (f"; other languages -> {m.fallback}" if m.fallback else ""))
    if sp := cfg.speaker_model:
        pin = pins.get(sp.repo, {})
        print(f"SPEAKERS (labels who speaks in file transcriptions)  [{state_of(sp.name)}]\n    {sp.repo} @ "
              f"{pin.get('revision', 'not pinned')[:10]} ({pin.get('date', '?')}), {sizes.get(sp.repo, 0) / 1e9:.1f} GB, "
              + ("preloaded" if sp.preload else f"on demand, unloads after {sp.idle_unload_s:g} s"))
    extra = sorted(r for r in modellock.downloaded() & set(sizes) if r not in modellock.required_repos(cfg))
    if extra:
        total = sum(sizes[r] for r in extra) / 1e9
        print(f"\nDownloaded but not used ({total:.1f} GB): {', '.join(extra)}\n    remove with: voicectl models clean")
    return 0


SPEECH_TASKS = {"automatic-speech-recognition": "stt", "text-to-speech": "tts", "text-to-audio": "tts"}


def models_discover(args) -> int:
    """Recent MLX speech models on Hugging Face, newest first."""
    from huggingface_hub import HfApi

    from . import modellock
    cfg = load_config(args.config)
    configured = {m.repo for m in cfg.models.values()}
    cached = modellock.cached_repos()
    cutoff = time.time() - args.days * 86400
    seen = 0
    candidates = []
    print(f"MLX speech models from {args.author} updated in the last {args.days:g} days"
          + (f" matching {args.search!r}" if args.search else "") + ":")
    for m in HfApi().list_models(author=args.author, search=args.search, sort="last_modified", limit=args.scan,
                                 expand=["lastModified", "downloads", "pipeline_tag", "tags"]):
        kind = SPEECH_TASKS.get(m.pipeline_tag or "")
        if not kind or (args.kind and kind != args.kind) or m.last_modified.timestamp() < cutoff:
            continue
        if m.pipeline_tag == "text-to-audio" and not args.include_audio:
            continue  # mostly music generation and codecs, not speech
        lic = next((t.split(":", 1)[1] for t in (m.tags or []) if t.startswith("license:")), "?")
        flag = " CHECK LICENCE" if lic in ("?", "other") or "nc" in lic.lower() else ""
        mark = " [configured]" if m.id in configured else (" [downloaded]" if m.id in cached else "")
        music = " (text-to-audio: often music, not speech)" if m.pipeline_tag == "text-to-audio" else ""
        off = next((n for n, (_, r) in cfg.off.items() if r == m.id), None)
        candidates.append({
            "repo": m.id, "kind": kind, "updated": m.last_modified.isoformat(),
            "licence": None if lic == "?" else lic, "size_gb": None, "supported": None,
            "note": "; ".join(x for x in (
                "already configured" if m.id in configured else f"came with voicectl as {off!r}, turned off" if off
                else ("downloaded" if m.id in cached else ""),
                "check the licence" if flag else "", music.strip(" ()")) if x) or None,
            "details": {"downloads": m.downloads or 0, "pipeline_tag": m.pipeline_tag,
                        "configured": m.id in configured, "downloaded": m.id in cached}})
        print(f"  {m.last_modified:%Y-%m-%d}  {kind.upper()}  {m.id}{mark}  {m.downloads or 0} downloads, "
              f"licence {lic}{flag}{music}")
        seen += 1
    if not seen:
        print("  none")
    if _json(args):
        from . import modelset
        for repo, size in modelset.sizes_of([c["repo"] for c in candidates]).items():
            next(c for c in candidates if c["repo"] == repo)["size_gb"] = round(size / 1e9, 2) if size else None
        args.emit({"candidates": candidates})
        return 0
    print("\nTry one:  voicectl bench stt REPO   or   voicectl bench tts REPO [--voice NAME]")
    print("Use one:  voicectl models add NAME REPO   (then voicectl restart)")
    return 0


def _local_config(args) -> Path:
    cfg = load_config(args.config)
    return cfg.source[0].with_name("config.local.toml")


def _refuse(e) -> CliError:
    return CliError(str(e), e.code)


def _download(args, cfg, repo: str) -> None:
    """Download and pin; a stop ends the command here, with nothing changed."""
    from . import modelset

    def stopped() -> None:
        message = "Stopped: the model was not added. Adding it again continues the download."
        print(f"\nerror: {message}", file=sys.stderr)
        if _json(args):
            args.emit({"error": {"code": "interrupted", "message": message}})
    try:
        modelset.download(cfg, repo, stopped)
    except modelset.Refused as e:
        raise CliError(f"{e}; the model was not added", e.code) from None


def _try_config(args, text: str):
    try:
        return load_config(args.config, local_text=text)
    except Exception as e:  # noqa: BLE001
        raise CliError(f"the new config would be invalid ({e}); nothing changed", "invalid_config") from None


def _turn_on(args, name: str, table: str, repo: str) -> int:
    """A model that came with the tool and was removed: back under its own name and settings."""
    from . import modelset
    path = _local_config(args)
    on = lambda: modelset.with_enabled(modelset.read(path), table, True)  # noqa: E731
    cfg = _try_config(args, on())
    if name not in cfg.models:
        raise CliError(f"{name!r} is turned off in another settings file; turn it on there", "set_elsewhere")
    print(f"{name!r} came with voicectl: turning it on again; downloading and pinning {repo}:", flush=True)
    _download(args, cfg, repo)
    modelset.write(path, on())
    if _json(args):
        args.emit(next(e for e in _model_entries(args) if e["name"] == name))
    print(f"added {name!r}\nNext: voicectl restart")
    return 0


def models_add(args) -> int:
    from . import modelset
    name, repo = args.name, args.repo
    cfg = load_config(args.config)
    if name in cfg.models or name in cfg.aliases:
        raise CliError(f"{name!r} is already a model or alias name (voicectl models)", "exists")
    known = next((n for n, (_, r) in cfg.off.items() if r == repo or (n == name and repo is None)), None)
    if known:
        return _turn_on(args, known, *cfg.off[known])
    if repo is None:
        raise CliError("name the Hugging Face repo too: voicectl models add NAME REPO", "usage")
    if name in cfg.off:
        raise CliError(f"{name!r} is the name of a model that came with voicectl and is turned off; choose another name", "exists")
    if not modelset.NAME.fullmatch(name):
        raise CliError("a model name has letters, digits, '-' and '_', at most 64", "invalid_name")
    if not modelset.REPO.fullmatch(repo):
        raise CliError(f"{repo!r} is not a Hugging Face repo (ACCOUNT/MODEL)", "not_found")
    if used := next((m.name for m in cfg.models.values() if m.repo == repo), None):
        raise CliError(f"{repo} is already there, as {used!r}", "exists")
    kind = args.kind
    try:
        from huggingface_hub import HfApi
        info = HfApi().model_info(repo, expand=["pipeline_tag", "tags"])
        kind = kind or SPEECH_TASKS.get(info.pipeline_tag or "")
        lic = next((t.split(":", 1)[1] for t in (info.tags or []) if t.startswith("license:")), "?")
    except Exception as e:  # noqa: BLE001
        raise _refuse(modelset.explain(repo, e)) from None
    if kind not in ("stt", "tts"):
        raise CliError("cannot tell whether this is speech-to-text or text-to-speech; add --kind stt|tts",
                       "kind_needed")
    langs = [x.strip() for x in (args.languages or "").split(",") if x.strip()]
    lines = [f"[{kind}.models.{name}]", f'repo = "{repo}"',
             f"preload = {'true' if args.preload else 'false'}",
             f"idle_unload_s = {0 if args.preload else 600}", "max_queue = 8"]
    if args.extra_repo:
        lines.append("extra_repos = [" + ", ".join(json.dumps(r) for r in args.extra_repo) + "]")
    if kind == "tts":
        lines += [f"languages = [{', '.join(json.dumps(x) for x in langs)}]", 'default_voice = "default"',
                  f"[tts.models.{name}.voices.default]",
                  '"*" = { speaker = %s }' % json.dumps(args.voice) if args.voice else '"*" = {}']
    path = _local_config(args)
    # Built again from the file after the download: it may have been edited meanwhile.
    text = lambda: modelset.with_block(modelset.read(path), name, f"{time.strftime('%Y-%m-%d')}, licence: {lic}", lines)  # noqa: E731
    cfg = _try_config(args, text())
    modelset.warn_licence(repo, lic)
    print(f"downloading and pinning {repo}:", flush=True)
    _download(args, cfg, repo)
    _try_config(args, text())
    modelset.write(path, text())
    print(f"added {kind.upper()} model {name!r} ({repo}) to {path.name}")
    if _json(args):
        args.emit(next(e for e in _model_entries(args) if e["name"] == name))
    print(f"\nNext: voicectl restart, then e.g. voicectl "
          + (f'transcribe FILE --model {name}' if kind == "stt" else f'say "Hello" --model {name}')
          + f"\nRemove it again with: voicectl models remove {name}")
    return 0


def _confirm(args, question: str) -> bool:
    if args.yes:
        return True
    if not sys.stdin.isatty():
        raise CliError("needs confirmation; add --yes", "confirm")
    return input(f"{question} [y/N] ").strip().lower() in ("y", "yes")


def _unpin_unused(cfg) -> list[str]:
    from . import modellock
    pins = modellock.load()
    gone = [r for r in pins if r not in modellock.required_repos(cfg)]
    for r in gone:
        pins.pop(r)
    modellock.save(pins)
    return gone


def _why_not_removable(cfg, name: str) -> tuple[str, str] | None:
    """(code, sentence) when `models remove` refuses this model. The default is never removed."""
    for kind, default in (("stt", cfg.stt_default), ("tts", cfg.tts_default)):
        if name == default:
            return "default_model", (f"{name!r} is the default {WHAT[kind]} model, which cannot be removed. Make another "
                                     "model the default first: voicectl models default NAME")
    if cfg.models[name].kind == "speakers":
        return "in_use", (f"{name!r} tells the speakers of a recording apart, and there is no other model for that. To do "
                          "without it, set enabled = false under [speakers] in config.local.toml")
    users = [f"the name {a!r}" for a, t in cfg.aliases.items() if t == name]
    users += [f"{m.name!r}, for the languages it does not speak" for m in cfg.models.values() if m.fallback == name]
    if users:
        return "in_use", f"{name!r} is still used by {' and '.join(users)}; point that to another model first"
    return None


# What must stay free next to a model that is loaded, and what one takes beyond its files.
LOAD_KEEPS_FREE_GB, LOAD_EXTRA_GB = 2.0, 0.6


def _change_memory(args, loading: bool) -> int:
    """models load and models unload: put a model in the running service's memory, or take it out."""
    name, cfg = args.name, load_config(args.config)
    if name not in cfg.models:
        raise CliError(f"no model named {name!r} (voicectl models)", "not_found")
    loaded = _loaded_models(args)
    if loaded is None:
        raise CliError("voice-server is not running" + ("" if loading else ", so no model is in memory"), "not_running")
    if (name in loaded) == loading:
        print(f"{name} is already in memory" if loading else f"{name} is not in memory")
        return 0
    if loading and not (args.url or os.environ.get("VOICE_SERVER_URL")):
        _check_room(cfg.models[name])
    status, _, data = client(args).request("POST", f"/v1/models/{name}/{'load' if loading else 'unload'}")
    if status == 404:  # a service started before this command existed
        raise CliError("the running service is an older version. Restart it first: voicectl restart", "restart_needed")
    if status in (409, 500):
        try:
            why = json.loads(data)["error"]["message"]
        except (ValueError, KeyError, TypeError):
            why = f"voice-server could not do it (HTTP {status}); see voicectl logs"
        raise CliError(why, "busy" if status == 409 else "failed")
    check(status, data)
    idle = cfg.models[name].idle_unload_s
    print((f"{name} is in memory" + (f"; it leaves after {idle:g} s without use" if idle else "")) if loading
          else f"{name} left memory; its next request loads it again")
    return 0


def _unload_removed(args, name: str) -> None:
    """Take a model out of the running service's memory before its files go. A service that is stopped,
    on another machine, or from before `unload` existed has nothing to give back here."""
    if args.url or os.environ.get("VOICE_SERVER_URL") or name not in (_loaded_models(args) or ()):
        return
    status, _, data = client(args).request("POST", f"/v1/models/{name}/unload")
    if status == 409:
        raise CliError(f"{name} is working now. Remove it when it is done", "busy")
    if status != 404:
        check(status, data)
        print(f"{name} left memory")


def _check_room(m) -> None:
    from . import modellock
    sizes = modellock.cached_repos()
    if m.repo not in sizes:
        raise CliError(f"{m.name} is not downloaded; run: voicectl upgrade", "not_downloaded")
    need = sum(sizes.get(r, 0) for r in [m.repo, *m.extra_repos]) / 1e9 + LOAD_EXTRA_GB
    try:
        free = _available_memory_gb()
    except (OSError, ValueError, IndexError):
        return  # macOS does not say: as for any request, the model is loaded
    if free < need + LOAD_KEEPS_FREE_GB:
        raise CliError(f"{m.name} takes about {need:.1f} GB, {LOAD_KEEPS_FREE_GB:g} GB must stay free, and this Mac has "
                       f"{free:.1f} GB free. Nothing was loaded", "memory_short")


def models_load(args) -> int:
    return _change_memory(args, True)


def models_unload(args) -> int:
    return _change_memory(args, False)


def models_remove(args) -> int:
    from . import modellock, modelset, stopping
    name = args.name
    cfg = load_config(args.config)
    if name not in cfg.models:
        raise CliError(f"no model named {name!r} (voicectl models)", "not_found")
    if why := _why_not_removable(cfg, name):
        raise CliError(why[1], why[0])
    path = _local_config(args)
    model = cfg.models[name]
    repo = model.repo

    def text() -> str:
        now = modelset.read(path)
        return modelset.without_block(now, name) if modelset.has_block(now, name) \
            else modelset.with_enabled(now, f"{model.kind}.models.{name}", False)
    if name in _try_config(args, text()).models:
        raise CliError(f"{name!r} is set in another settings file; take it out there", "set_elsewhere")
    if not _confirm(args, f"Remove model {name!r} ({repo})"
                    + ("" if args.keep_files else " and delete its downloaded files") + "?"):
        return 1
    with stopping.exclusive(modellock.LOCK_PATH.parent) as mine:
        if not mine:
            raise CliError("an update or a download is running; try again when it has finished", "busy")
        _unload_removed(args, name)
        modelset.write(path, text())
        cfg = load_config(args.config)
        _unpin_unused(cfg)
        print(f"removed {name!r}" + (f"; add it back with: voicectl models add {name}" if name in cfg.off else ""))
        if not args.keep_files:
            if repo not in modellock.required_repos(cfg):  # another model may use the same repo
                print(f"deleted {repo} ({modellock.delete_cached(repo) / 1e9:.1f} GB)")
            # Helper repos (extra_repos) may be shared; `voicectl models clean` removes them once unused.
    print("restart to apply: voicectl restart")
    return 0


def _write_settings(args, text, applied) -> None:
    """Write `text()` to config.local.toml, unless `applied(config)` says another file overrules it."""
    from . import modellock, modelset, stopping
    with stopping.exclusive(modellock.LOCK_PATH.parent) as mine:
        if not mine:
            raise CliError("an update or a download is running; try again when it has finished", "busy")
        new = text()
        if not applied(_try_config(args, new)):
            raise CliError("another settings file sets this; change it there", "set_elsewhere")
        modelset.write(_local_config(args), new)


def models_default(args) -> int:
    """Use a model when none is named, for its kind. The names of other programs' models (tts-1...)
    that meant the old default follow, so that the old one can then be removed."""
    from . import modelset
    name, cfg = args.name, load_config(args.config)
    if name not in cfg.models:
        raise CliError(f"no model named {name!r} (voicectl models)", "not_found")
    kind = cfg.models[name].kind
    if kind not in WHAT:
        raise CliError(f"{name!r} is not a model for transcription or speech", "unsupported")
    old = cfg.stt_default if kind == "stt" else cfg.tts_default
    if name == old:
        print(f"{name} is already the default for {WHAT[kind]}")
        return 0
    follow = [a for a, t in cfg.aliases.items() if t == old]

    def text() -> str:
        now = modelset.with_setting(modelset.read(_local_config(args)), kind, "default", name)
        for a in follow:
            now = modelset.with_setting(now, f"{kind}.aliases", a, name)
        return now
    _write_settings(args, text, lambda c: name == (c.stt_default if kind == "stt" else c.tts_default)
                    and all(c.aliases[a] == name for a in follow))
    print(f"{name} is now the default for {WHAT[kind]}, instead of {old}\nrestart to apply: voicectl restart")
    return 0


def models_rename(args) -> int:
    """Another name for a model that was added here. What the settings say about it follows."""
    from . import modelset
    name, new, cfg = args.name, args.new_name, load_config(args.config)
    if name not in cfg.models:
        raise CliError(f"no model named {name!r} (voicectl models)", "not_found")
    if not modelset.has_block(modelset.read(_local_config(args)), name):
        raise CliError(f"{name!r} keeps its name: only a model added with `voicectl models add` can be renamed", "unsupported")
    if not modelset.NAME.fullmatch(new):
        raise CliError("a model name has letters, digits, '-' and '_', at most 64", "invalid_name")
    if new in cfg.models or new in cfg.aliases or new in cfg.off:
        raise CliError(f"{new!r} is already a model or alias name (voicectl models)", "exists")
    kind = cfg.models[name].kind

    def text() -> str:
        now = modelset.renamed_block(modelset.read(_local_config(args)), name, new)
        if name in (cfg.stt_default, cfg.tts_default):
            now = modelset.with_setting(now, kind, "default", new)
        for a in (a for a, t in cfg.aliases.items() if t == name):
            now = modelset.with_setting(now, f"{kind}.aliases", a, new)
        for m in (m for m in cfg.models.values() if m.fallback == name):
            now = modelset.with_setting(now, f"tts.models.{m.name}", "fallback", new)
        return now
    _write_settings(args, text, lambda c: new in c.models and name not in c.models)
    print(f"renamed {name!r} to {new!r}; programs that ask for {name!r} must now ask for {new!r}\n"
          "restart to apply: voicectl restart")
    return 0


def models_delete(args) -> int:
    from . import modellock
    cfg = load_config(args.config)
    repo = args.repo
    if repo in modellock.required_repos(cfg):
        raise CliError(f"{repo} is used by the configuration; remove the model first (voicectl models remove NAME)")
    size = modellock.cached_repos().get(repo)
    if size is None:
        raise CliError(f"{repo} is not in the Hugging Face cache")
    if not _confirm(args, f"Delete {repo} ({size / 1e9:.1f} GB) from the Hugging Face cache?"):
        return 1
    print(f"deleted {repo} ({modellock.delete_cached(repo) / 1e9:.1f} GB freed)")
    return 0


def models_clean(args) -> int:
    from . import modellock
    cfg = load_config(args.config)
    sizes = modellock.cached_repos()
    unused = sorted(r for r in modellock.downloaded() & set(sizes) if r not in modellock.required_repos(cfg))
    if not unused:
        print("nothing to clean: every model downloaded for voice-server is in use")
        return 0
    for r in unused:
        print(f"  {sizes[r] / 1e9:5.2f} GB  {r}")
    total = sum(sizes[r] for r in unused) / 1e9
    if not _confirm(args, f"Delete these {len(unused)} unused models ({total:.1f} GB)?"):
        return 1
    for r in unused:
        modellock.delete_cached(r)
    print(f"freed {total:.1f} GB (only models downloaded by voice-server or its benchmarks are ever cleaned)")
    return 0


def cmd_bench(args) -> int:
    """Run the benchmark scripts (bench/), guarded against memory pressure."""
    bench = PROJECT_DIR / "bench"
    py = sys.executable
    if args.bench_cmd == "report":
        return subprocess.call([py, str(bench / "report.py")])
    avail = _available_memory_gb()
    if avail < args.min_free_gb and not args.force:
        raise CliError(f"only {avail:.0f} GB of memory available (need {args.min_free_gb:g} GB so a benchmark cannot "
                       "push the Mac into swap). Close something, or --force.")
    if args.bench_cmd in ("stt", "tts") and not (bench / "data" / "clips" / "clips.json").exists():
        print("fetching the public test audio first (FLEURS, ~40 MB)")
        if subprocess.call([py, str(bench / "fetch_data.py")]):
            return 1
    if args.bench_cmd == "stt":
        cfg = load_config(args.config)
        repos = args.repos or [m.repo for m in cfg.models.values() if m.kind == "stt"]
        rc = subprocess.call([py, str(bench / "stt_bench.py"), "--models", *repos])
    elif args.bench_cmd == "tts":
        rc = subprocess.call([py, str(bench / "tts_bench.py"), "--repo", args.repo, "--languages", args.languages,
                              *(["--voice", args.voice] if args.voice else [])])
        if rc == 0:
            rc = subprocess.call([py, str(bench / "tts_intelligibility.py")])
            print(f"\nListening samples: {PROJECT_DIR / 'samples'} (letters; key in samples/KEY.md)")
    else:  # memory
        rc = subprocess.call([py, str(bench / "memory_bench.py"), *[a for g in args.llm_gb for a in ("--llm-gb", str(g))]])
    if rc == 0 and args.bench_cmd != "memory":
        print("\nSummary tables: voicectl bench report   (BENCHMARKS.md is written by hand from them)")
    return rc


def _available_memory_gb() -> float:
    vm = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    page = int(vm.split("page size of ")[1].split()[0])
    pages = {ln.split(":")[0].strip(): int(ln.split(":")[1].strip().rstrip(".")) for ln in vm.splitlines()[1:]
             if ":" in ln and ln.split(":")[1].strip().rstrip(".").isdigit()}
    return sum(pages.get(k, 0) for k in ("Pages free", "Pages inactive", "Pages speculative", "Pages purgeable")) * page / 1e9


def cmd_tokens(args) -> int:
    store = TokenStore(load_config(args.config).server.tokens_file)
    if args.tokens_cmd == "add":
        if any(e["name"] == args.name for e in store.names()):
            raise CliError(f"a token named {args.name!r} already exists; revoke it first to replace it", "exists")
        if not NAME_RE.match(args.name):
            raise CliError("the name may hold lowercase letters, digits, '.', '_' or '-', at most 64 "
                           "characters", "invalid_name")
        try:
            token = store.add(args.name)
        except ValueError as e:
            raise CliError(str(e)) from None
        print(f"Token for {args.name!r} (shown once; store it with that program):", file=sys.stderr)
        if _json(args):
            args.emit({"name": args.name, "token": token})
        else:
            print(token)
    elif args.tokens_cmd == "list":
        names = store.names()
        if _json(args):
            args.emit({"tokens": [{"name": e["name"], "created": e["created"] or None} for e in names]})
        else:
            for e in names:
                print(f"{e['name']:30} created {e['created']}")
            if not names:
                print(f"no tokens yet ({store.path})")
    elif args.tokens_cmd == "revoke":
        if not store.revoke(args.name):
            raise CliError(f"no token named {args.name!r} (voicectl tokens list)")
        if args.name == CLI_CONSUMER:
            saved_token_path(args).unlink(missing_ok=True)
        print(f"revoked {args.name!r}; it stops working immediately")
    if warning := store.check_permissions():
        print(f"warning: {warning}", file=sys.stderr)
    return 0


def cmd_connect(args) -> int:
    """Register the MCP tools with Claude Code at user scope, with a token of its own."""
    from .config import base_url as config_base_url
    cfg = load_config(args.config)
    claude = shutil.which("claude")
    if not claude:
        raise CliError("the `claude` command is not on PATH")
    if not cfg.mcp.enabled:
        raise CliError("the MCP tools are off ([mcp] enabled = false)")
    store, name, server = TokenStore(cfg.server.tokens_file), args.token_name, args.server_name

    def mcp(*a: str) -> subprocess.CompletedProcess:
        try:
            return subprocess.run([claude, "mcp", *a], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            raise CliError(f"`claude mcp {a[0]}` did not finish within 60 s") from None

    registered = mcp("get", server).returncode == 0
    has_token = any(e["name"] == name for e in store.names())
    if (registered or has_token) and not args.replace_token:
        what = " and ".join(x for x, y in ((f"Claude Code already has a server named {server!r}", registered),
                                           (f"a token named {name!r} exists", has_token)) if y)
        raise CliError(f"{what}; nothing was changed. Add --replace-token to replace what is there")
    if registered:
        # Checked after removal: an entry at local or project scope would win over the new one.
        if mcp("remove", "--scope", "user", server).returncode != 0 or mcp("get", server).returncode == 0:
            raise CliError(f"Claude Code still has a server named {server!r}, perhaps at local or project scope "
                           f"(claude mcp get {server}). Remove it, then run this again")
    if has_token:
        store.revoke(name)
    token = store.add(name)
    url = config_base_url(cfg.server) + "/mcp"
    p = mcp("add", "--scope", "user", "--transport", "http", server, url, "--header", f"Authorization: Bearer {token}")
    if p.returncode != 0:
        store.revoke(name)
        raise CliError("claude mcp add failed, so Claude Code has no such server now: "
                       + (p.stderr or p.stdout).strip().replace(token, "<token>"))
    print(f"registered {server!r} with Claude Code (user scope) at {url}, token {name!r}")
    print(f"new Claude Code sessions have the tools; check with:  claude mcp get {server}")
    return 0


# --- folders ------------------------------------------------------------------------------

def _short(path: Path) -> str:
    """As people write it: ~/Recordings."""
    home = Path.home()
    return f"~/{path.relative_to(home)}" if path != home and path.is_relative_to(home) else str(path)


def _folder_note(path: Path) -> str | None:
    home = Path.home()
    kept = [home / d for d in ("Desktop", "Documents", "Downloads", "Library")]  # iCloud Drive is in Library
    if not path.is_dir():
        return "This folder is not there."
    if any(path.is_relative_to(k) for k in kept):
        return "macOS may keep a background service from reading this folder."
    return None


def _folders_seen(cfg, client: str) -> dict:
    """What `folders list --json` prints: the client's own entry, or the folders shared by all."""
    f = cfg.mcp.folders(client)
    out = [{"path": str(d), "removable": True, "note": _folder_note(d)} for d in f.audio_dirs]
    out += [{"path": str(d), "removable": False, "note": _folder_note(d) or f"Its programs know it as {seen}."}
            for seen, d in f.path_map.items()]
    return {"folders": out, "shared": client not in cfg.mcp.consumers, "used_by": "list_recordings"}


def cmd_folders(args) -> int:
    from . import modelset
    client, action = args.client, getattr(args, "folders_cmd", None) or "list"
    cfg = load_config(args.config)
    changed = False
    if action != "list":
        path = Path(os.path.normpath(Path(args.path).expanduser()))
        if not path.is_absolute():
            raise CliError("name the folder by its whole path, or start with ~", "invalid_folder")
        now = cfg.mcp.folders(client).audio_dirs
        if action == "add":
            if not path.is_dir():
                raise CliError(f"no such folder: {path}", "not_found")
            # As the server sees it, links followed: the home folder holds far more than recordings.
            real, home = Path(os.path.realpath(path)), Path(os.path.realpath(Path.home()))
            # Compared on disk, not as text: letter case and macOS's second path to the same disk name it too.
            twin = Path("/System/Volumes/Data", *home.parts[1:])
            if any(p.exists() and os.path.samefile(real, p) for h in (home, twin) for p in (h, *h.parents)):
                raise CliError("that would share your whole home folder; choose a folder inside it", "too_wide")
            holder = next((d for d in now if real.is_relative_to(os.path.realpath(d))), None)
            new = now if holder else [*now, path]
        else:
            holder, new = None, [d for d in now if Path(os.path.normpath(d)) != path]
            if new == now:
                raise CliError(f"{path} is not in the list (voicectl folders)", "not_found")
        changed = new != now
        if changed:
            table = f"mcp.consumers.{client}" if client in cfg.mcp.consumers else "mcp"
            _write_settings(args, lambda: modelset.with_setting(modelset.read(_local_config(args)), table, "audio_dirs",
                                                                [_short(d) for d in new]),
                            lambda c: c.mcp.folders(client).audio_dirs == new)
            cfg = load_config(args.config)
        if not _json(args):
            print(f"{path} is already covered by {holder}" if holder else
                  f"{'added' if action == 'add' else 'removed'} {path}\nrestart to apply: voicectl restart")
            return 0
    seen = _folders_seen(cfg, client)
    if _json(args):
        args.emit(seen | ({"changed": changed} if action != "list" else {}))
        return 0
    print(("folders every client may read, except those with folders of their own:" if seen["shared"]
           else f"folders only for {client}:") if seen["folders"] else "no folder: recordings are sent instead")
    for f in seen["folders"]:
        print(f"  {f['path']}" + (f"   ({f['note']})" if f["note"] else ""))
    return 0


def _settings(cfg) -> dict:
    """The effective configuration for `config --json`: plain values, paths as text, and for
    anything secret-like only whether it is set. (The config holds no secrets: tokens live hashed
    in tokens_file; the TLS key is a file whose path is not shown.)"""
    s = cfg.server
    server = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(s).items() if k not in ("tls_cert", "tls_key")}
    server["tls_cert"] = "set" if s.tls_cert else "not set"
    server["tls_key"] = "set" if s.tls_key else "not set"

    def folders(f) -> dict:
        return {"audio_dirs": [str(d) for d in f.audio_dirs], "path_map": {k: str(v) for k, v in f.path_map.items()}}
    mcp = {"enabled": cfg.mcp.enabled, **folders(cfg.mcp), "max_file_mb": cfg.mcp.max_file_mb,
           "max_audio_minutes": cfg.mcp.max_audio_minutes, "keep_minutes": cfg.mcp.keep_minutes,
           "pause_s": cfg.mcp.pause_s, "consumers": {n: folders(f) for n, f in cfg.mcp.consumers.items()}}
    models = {m.name: {"kind": m.kind, "repo": m.repo, "preload": m.preload, "idle_unload_s": m.idle_unload_s,
                       "max_queue": m.max_queue, "languages": m.languages, "default_voice": m.default_voice or None,
                       "voices": sorted(m.voices), "fallback": m.fallback or None, "extra_repos": m.extra_repos}
              for m in cfg.models.values()}
    return {"server": server, "mcp": mcp, "stt": {"default": cfg.stt_default}, "tts": {"default": cfg.tts_default},
            "aliases": dict(cfg.aliases), "voice_aliases": dict(cfg.voice_aliases), "models": models}


def cmd_config(args) -> int:
    from .config import base_url as config_base_url
    cfg = load_config(args.config)
    if _json(args):
        url = base_url(args)
        args.emit({"url": url, "mcp_url": url + "/mcp", "files": [str(p.resolve()) for p in cfg.source],
                   "settings": _settings(cfg),
                   "details": {"local_url": config_base_url(cfg.server), "mcp_enabled": cfg.mcp.enabled}})
        return 0
    print("config files: " + ", ".join(str(p) for p in cfg.source))
    s = cfg.server
    print(f"listens on:   {s.host}:{s.port}")
    print(f"tokens:       {s.tokens_file}")
    print(f"logs:         {s.log_dir}{'  (content logging ON)' if s.log_content else ''}")
    print(f"limits:       upload {s.max_upload_mb:g} MB, speech input {s.max_input_chars} chars, "
          f"queue wait {s.queue_timeout_s:g} s")
    if cfg.mcp.enabled:
        def listed(f) -> str:
            return ", ".join([str(d) for d in f.audio_dirs] + [f"{k} -> {v}" for k, v in f.path_map.items()]) \
                or "none (uploads only)"
        print(f"MCP tools:    /mcp, files up to {cfg.mcp.max_file_mb:g} MB and {cfg.mcp.max_audio_minutes:g} minutes; "
              f"readable folders: {listed(cfg.mcp)}")
        for name, folders in cfg.mcp.consumers.items():
            print(f"  only for {name}: {listed(folders)}")
    else:
        print("MCP tools:    off")
    for kind in ("stt", "tts"):
        default = cfg.stt_default if kind == "stt" else cfg.tts_default
        for m in (m for m in cfg.models.values() if m.kind == kind):
            names = [a for a, t in cfg.aliases.items() if t == m.name]
            extra = []
            if m.preload:
                extra.append("preloaded")
            if m.idle_unload_s:
                extra.append(f"unloads after {m.idle_unload_s:g} s idle")
            if m.languages:
                extra.append("speaks " + "/".join(m.languages))
            if m.fallback:
                extra.append(f"fallback {m.fallback}")
            print(f"{kind.upper()} {m.name}{' (default)' if m.name == default else ''}: {m.repo}"
                  f"\n      names: {', '.join([m.name] + names)}; {', '.join(extra) or 'loads on demand'}")
    print(f"SPEAKERS {cfg.speaker_model.repo if cfg.speaker_model else 'not labelled'}")
    print("edit config.toml (or config.local.toml), then: voicectl restart")
    return 0


def cmd_script(args) -> int:
    mapping = {"start": ("voice-server.sh", ["start"]), "stop": ("voice-server.sh", ["stop"]),
               "restart": ("voice-server.sh", ["restart"]), "check": ("health-check.sh", []),
               "install": ("install.sh", []), "uninstall": ("uninstall.sh", []), "upgrade": ("upgrade.sh", []),
               "logs": ("voice-server.sh", ["logs", str(getattr(args, "lines", 50))])}
    script, extra = mapping[args.cmd]
    if args.cmd == "install" and args.no_start:
        extra = ["--no-start"]
    if args.cmd == "uninstall" and args.purge:
        extra = ["--purge"]
    if args.cmd == "upgrade" and args.check:
        extra = ["--check"]
    return run_script(script, *extra)


def _mcp_call(c: Client, tool: str, arguments: dict) -> dict:
    """One MCP tool call as plain JSON-RPC (the server keeps no sessions)."""
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": tool, "arguments": arguments}}
    status, _, data = c.request("POST", "/mcp", json.dumps(body).encode(), {
        "Content-Type": "application/json", "Accept": "application/json, text/event-stream"})
    check(status, data)
    reply = json.loads(data)
    if "error" in reply:
        raise CliError(reply["error"].get("message", "MCP error"))
    if reply["result"].get("isError"):
        raise CliError(reply["result"]["content"][0]["text"])
    return reply["result"]["structuredContent"]


SELFTEST_TEXT = {"en": "The weather is lovely today, let us go for a walk in the park.",
                 "fr": "Il fait très beau aujourd'hui, allons nous promener dans le parc.",
                 "de": "Das Wetter ist heute schön, lass uns im Park spazieren gehen."}


def _words(s: str) -> set[str]:
    return {w.strip(".,!?;:'\"«»").lower() for w in s.split()} - {""}


def cmd_selftest(args) -> int:
    """Live check of the running service: health, auth, and for every language the default
    voice speaks (fallback included) a round trip text -> speech -> text."""
    url = base_url(args)
    ok = True

    def report(good: bool, name: str, detail: str) -> None:
        nonlocal ok
        ok &= good
        print(f"{'ok  ' if good else 'FAIL'} {name}: {detail}")

    status, _, data = Client(url, None, timeout=10, cafile=_cafile(args)).request("GET", "/health")
    report(status == 200, "health", data.decode()[:120] if status == 200 else f"HTTP {status}")
    status, _, _ = Client(url, None, timeout=10, cafile=_cafile(args)).request("GET", "/v1/models")
    report(status == 401, "token required", f"HTTP {status} without a token")
    c = client(args)
    voices = c.json("GET", "/v1/audio/voices")["data"]
    default = next((m for m in voices if "tts-1-hd" in m["aliases"]), voices[0])
    langs = list(default["languages"])
    fb = next((m for m in voices if m["model"] == default.get("fallback")), None)
    langs += [x for x in (fb["languages"] if fb else []) if x not in langs and x in SELFTEST_TEXT]
    for lang in [x for x in langs if x in SELFTEST_TEXT]:
        text = SELFTEST_TEXT[lang]
        t = time.perf_counter()
        status, _, audio = c.request("POST", "/v1/audio/speech", json.dumps(
            {"model": "tts-1-hd", "voice": "alloy", "input": text, "response_format": "opus", "language": lang}).encode(),
            {"Content-Type": "application/json"})
        if status != 200:
            report(False, f"speech {lang}", f"HTTP {status}: {audio[:150]!r}")
            continue
        tts_s = time.perf_counter() - t
        with tempfile.NamedTemporaryFile(suffix=".ogg") as f:
            f.write(audio)
            f.flush()
            body, ctype = multipart({"model": "whisper-1", "language": lang, "response_format": "text"}, "file", Path(f.name))
        t = time.perf_counter()
        status, _, heard = c.request("POST", "/v1/audio/transcriptions", body, {"Content-Type": ctype})
        stt_s = time.perf_counter() - t
        heard_text = heard.decode("utf-8", "replace").strip()
        overlap = len(_words(heard_text) & _words(text)) / len(_words(text))
        report(status == 200 and overlap >= 0.6, f"round trip {lang}",
               f"speech {tts_s:.2f} s, transcription {stt_s:.2f} s, {overlap:.0%} of words back")
        if lang == "en" and load_config(args.config).mcp.enabled:
            try:
                up = _mcp_call(c, "prepare_upload", {"path": "selftest.ogg"})
                status, _, data = c.request("PUT", urllib.parse.urlsplit(up["upload_url"]).path, audio)
                check(status, data)
                got = _mcp_call(c, "transcribe_file", {"file": up["file"], "language": lang})
                overlap = len(_words(got.get("transcript", "")) & _words(text)) / len(_words(text))
                report(got["status"] == "done" and overlap >= 0.6, "mcp file transcription",
                       f"{got['status']}, {overlap:.0%} of words back")
            except CliError as e:
                report(False, "mcp file transcription", str(e))
    print("self-test passed" if ok else "self-test FAILED")
    return 0 if ok else 1


def cmd_update(args) -> int:
    from .updater import StepFailed, Updater, changes_json
    as_json = getattr(args, "json", False)
    if as_json and not args.check:
        raise CliError("--json goes with --check only", code="usage")
    u = Updater(args.config, cooldown_days=args.cooldown_days,
                log=lambda m: print(m, file=sys.stderr if as_json else sys.stdout, flush=True))
    if args.back or args.cleanup:
        status = u.go_back(restart=not args.no_restart) if args.back else u.cleanup()
        return 0 if status["result"] in ("went-back", "cleaned") else 1
    if args.check:
        try:
            changes = u.check()
        except StepFailed as e:
            raise CliError(f"could not work out the update: {e.reason()}") from None
        if as_json:
            return args.emit(changes_json(changes)) or 0
        for r in changes["runtime"]:
            print(f"{r['name']}: {r['old']} -> {r['new']} (released {r['released']})")
        for p in changes["packages"]:
            print(f"package {p['name']}: {p['old'] or '-'} -> {p['new'] or 'removed'}"
                  + (f" (released {p['released']})" if p.get("released") else ""))
        for m in changes["models"]:
            print(f"model {m['repo']}: {(m['old'] or '-')[:10]} -> {m['new'][:10]} ({m['date']})")
        for w in changes["waiting"]:
            print(f"waiting (released {w['released']}; younger than {args.cooldown_days:g} days, or tied to one that is): "
                  f"{w['name']} {w['old']} -> {w['new']}")
        if not changes["runtime"] and not changes["packages"] and not changes["models"]:
            print(f"up to date (counting releases at least {args.cooldown_days:g} days old)")
        for h in changes["held"]:
            print(f"not updated automatically: {h['name']} {h['available']} is available (now {h['current']})")
        return 0
    status = u.apply(restart=not args.no_restart)
    return 0 if status["result"] in ("updated", "up-to-date") else 1


def cmd_autoupdate(args) -> int:
    from . import updater
    if getattr(args, "json", False):
        if args.action != "status":
            raise CliError("--json goes with status only", code="usage")
        return args.emit(updater.schedule_json(load_config(args.config).server.log_dir)) or 0
    if args.action == "enable":
        when = updater.enable_schedule(args.weekday, args.time, args.cooldown_days, load_config(args.config).server.log_dir)
        print(f"automatic updates on: {when}, releases at least {args.cooldown_days:g} days old.")
        print("results: voicectl autoupdate status")
    elif args.action == "disable":
        print("automatic updates off" if updater.disable_schedule() else "automatic updates were not on")
    else:
        desc = updater.schedule_description()
        print(f"automatic updates: {desc or 'off (voicectl autoupdate enable)'}")
        path = load_config(args.config).server.log_dir / "update-status.json"
        if path.exists():
            st = json.loads(path.read_text())
            print(f"last run: {st.get('finished', '?')}: {st.get('result')}"
                  + "".join(f", {r['name']} {r['new']}" for r in st.get("runtime", []) if st.get("result") == "updated")
                  + (f", {len(st['packages'])} package(s), {len(st['models'])} model(s) changed"
                     if st.get("result") in ("updated", "rolled-back") else ""))
            if st.get("error"):
                print("  error: " + st["error"].splitlines()[0][:200])
        else:
            print("last run: never")
    return 0


# --- argument parsing ---------------------------------------------------------------------

def _common(top: bool) -> argparse.ArgumentParser:
    """Global options, accepted before or after the command. On subcommands they default to
    SUPPRESS so they do not overwrite a value given before the command."""
    p = argparse.ArgumentParser(add_help=False)
    d = (lambda v: v) if top else (lambda v: argparse.SUPPRESS)
    p.add_argument("--url", default=d(None), help="server address, e.g. http://127.0.0.1:8100 (default: from the config)")
    p.add_argument("--token", default=d(None), help="API token (default: $VOICE_SERVER_TOKEN, else voicectl's own)")
    p.add_argument("--config", default=d(None), help="config file (default: config.toml in the project)")
    p.add_argument("--timeout", type=float, default=d(300.0), help="seconds to wait for the server (default 300)")
    p.add_argument("-v", "--verbose", action="store_true", default=d(False), help="also print timings")
    return p


def _json_flag(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--json", action="store_true", default=False,
                   help="print one JSON object on stdout (messages go to stderr)")
    return p


def build_parser() -> argparse.ArgumentParser:
    common = _common(top=False)
    ap = argparse.ArgumentParser(
        prog="voicectl", parents=[_common(top=True)], formatter_class=argparse.RawDescriptionHelpFormatter,
        description="Control and use the local voice-server (speech to text and text to speech).",
        epilog="""examples:
  voicectl status
  voicectl say "Hello, this is a test."
  voicectl say "Bonjour ! Ça marche." --voice ff_siwis -o bonjour.mp3
  echo "Long text..." | voicectl say - --model chatterbox
  voicectl transcribe voice-note.ogg
  voicectl transcribe meeting.m4a --language fr --format srt -o meeting.srt
  voicectl tokens add n8n
  voicectl voices
  voicectl selftest
  voicectl models discover --kind tts --days 30
  voicectl bench tts mlx-community/SOME-NEW-TTS --languages en,fr
  voicectl models add parakeet mlx-community/parakeet-tdt-0.6b-v3
  voicectl models clean
  voicectl update --check
  voicectl autoupdate enable --weekday sun --time 02:30
  voicectl logs""")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="command")

    p = sub.add_parser("status", parents=[common], help="is the service running, which models are loaded")
    _json_flag(p).set_defaults(func=cmd_status)

    p = sub.add_parser("version", parents=[common], help="this tool's version and contract version")
    _json_flag(p).set_defaults(func=cmd_version)

    p = sub.add_parser("say", parents=[common], help="speak text: play it, or save it with -o",
                       description="Turn text into speech. Plays it through the speakers unless -o is given.")
    p.add_argument("text", nargs="?", help='text to speak; "-" or nothing reads it from stdin')
    p.add_argument("-f", "--file", help="read the text from this file")
    p.add_argument("-o", "--output", help="save the audio here (format from the extension: .mp3 .ogg .wav .flac .aac)")
    p.add_argument("--play", action="store_true", help="play it even when saving with -o")
    p.add_argument("-m", "--model", help="tts-1, tts-1-hd, kokoro, chatterbox... (default: the configured default)")
    p.add_argument("--voice", help="alloy, nova... or a model's own voice such as af_bella (see: voicectl voices)")
    p.add_argument("-l", "--language", help="en, fr, de... (default: detected from the text)")
    p.add_argument("--speed", type=float, default=1.0, help="0.25 to 4 (default 1)")
    p.add_argument("--format", choices=["mp3", "opus", "aac", "flac", "wav", "pcm"], help="audio format (default mp3)")
    p.add_argument("--instructions", help="style instruction, for models that take one")
    p.set_defaults(func=cmd_say)

    p = sub.add_parser("transcribe", parents=[common], help="audio file(s) to text",
                       description="Transcribe audio files (ogg/opus voice notes, m4a, mp3, wav, webm, flac...).")
    p.add_argument("files", nargs="+", help="audio files")
    p.add_argument("-l", "--language", help="en, fr, de... (default: detected per file)")
    p.add_argument("-m", "--model", help="whisper-1 or a configured STT model (default: the configured default)")
    p.add_argument("--prompt", help="words to expect (names, jargon): improves spelling")
    p.add_argument("--format", default="text", choices=["text", "json", "verbose_json", "srt", "vtt"],
                   help="output: text (default), json, verbose_json (with segments), srt or vtt subtitles")
    p.add_argument("-o", "--output", help="write here instead of printing (a folder when several files)")
    p.set_defaults(func=cmd_transcribe)

    p = sub.add_parser("voices", parents=[common], help="voices per TTS model and how to ask for them")
    p.add_argument("-m", "--model", help="only this model")
    p.add_argument("--all", action="store_true", help="list every native voice name")
    p.set_defaults(func=cmd_voices)

    p = sub.add_parser("models", parents=[common], help="list, discover, add, remove, rename, load, unload or clean up models, or set the default",
                       description="Without an action: list the configured models.")
    _json_flag(p).set_defaults(func=cmd_models, models_cmd=None)
    msub = p.add_subparsers(dest="models_cmd", metavar="action")
    _json_flag(msub.add_parser("list", parents=[common], help="configured models: names, pinned version, size, loaded or not"))
    q = _json_flag(msub.add_parser("discover", parents=[common], help="recent MLX speech models on Hugging Face"))
    q.add_argument("--kind", choices=["stt", "tts"])
    q.add_argument("--days", type=float, default=90, help="updated within this many days (default 90)")
    q.add_argument("--search", help="text in the repo name, e.g. whisper, kokoro")
    q.add_argument("--author", default="mlx-community", help="Hugging Face account (default mlx-community)")
    q.add_argument("--scan", type=int, default=500, help="how many recent repos to look through (default 500)")
    q.add_argument("--include-audio", action="store_true", help="also list text-to-audio repos (mostly music)")
    q = _json_flag(msub.add_parser("add", parents=[common], help="add a model to config.local.toml, download and pin it",
                        description="Adds an on-demand model (loads on first use, unloads after 10 idle minutes) "
                                    "to config.local.toml. Use it by name, e.g. voicectl say --model NAME."))
    q.add_argument("name", help="short name to request it by, e.g. parakeet")
    q.add_argument("repo", nargs="?", help="Hugging Face repo, e.g. mlx-community/parakeet-tdt-0.6b-v3 (not needed "
                   "for a model that came with voicectl and was removed)")
    q.add_argument("--kind", choices=["stt", "tts"], help="default: from the repo's task on Hugging Face")
    q.add_argument("--languages", help="TTS: comma-separated languages it should speak, e.g. en,fr,de")
    q.add_argument("--voice", help="TTS: the model's speaker name to use by default, if it has named voices")
    q.add_argument("--preload", action="store_true", help="load at start and keep loaded (uses memory all the time)")
    q.add_argument("--extra-repo", action="append", help="helper repo the model loads by name (repeatable)")
    q = msub.add_parser("remove", parents=[common], help="remove a model and its files (never the default one)")
    q.add_argument("name")
    q.add_argument("--keep-files", action="store_true", help="keep the downloaded files")
    q.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    q = msub.add_parser("load", parents=[common], help="put a model in memory now, so its next request does not wait")
    q.add_argument("name")
    q = msub.add_parser("unload", parents=[common], help="give a model's memory back now; its next request loads it again")
    q.add_argument("name")
    q = msub.add_parser("default", parents=[common], help="use this model when none is named, for its kind")
    q.add_argument("name")
    q = msub.add_parser("rename", parents=[common], help="give a model you added another name")
    q.add_argument("name")
    q.add_argument("new_name")
    q = msub.add_parser("delete", parents=[common], help="delete one downloaded model that is not in use")
    q.add_argument("repo")
    q.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")
    q = msub.add_parser("clean", parents=[common], help="delete every downloaded model that is not in use")
    q.add_argument("-y", "--yes", action="store_true", help="do not ask for confirmation")

    p = sub.add_parser("bench", parents=[common], help="benchmark models: stt, tts, memory, report",
                       description="Benchmarks run each model in its own process, aborting it above 12 GB, and "
                                   "refuse to start when memory is short. Results go to bench/results/.")
    bsub = p.add_subparsers(dest="bench_cmd", required=True, metavar="what")
    q = bsub.add_parser("stt", parents=[common], help="accuracy (EN/FR/DE), speed and memory of STT models")
    q.add_argument("repos", nargs="*", help="Hugging Face repos (default: the configured STT models)")
    q = bsub.add_parser("tts", parents=[common], help="speed, memory, intelligibility and listening samples of a TTS model")
    q.add_argument("repo")
    q.add_argument("--voice", help="the model's speaker name, if it has named voices")
    q.add_argument("--languages", default="en,fr", help="comma-separated (default en,fr)")
    q = bsub.add_parser("memory", parents=[common], help="memory of the whole service (default config) under load")
    q.add_argument("--llm-gb", type=float, action="append", default=[], help="add an LLM's peak to the budget (repeatable)")
    bsub.add_parser("report", parents=[common], help="print the result tables")
    for q in bsub.choices.values():
        q.add_argument("--min-free-gb", type=float, default=14, help="refuse to start below this much free memory (default 14)")
        q.add_argument("--force", action="store_true", help="start even when memory is short")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("tokens", parents=[common], help="manage consumer tokens (one per program)",
                       description="Tokens are stored hashed; a new token is shown once. Changes apply at once.")
    tsub = p.add_subparsers(dest="tokens_cmd", required=True, metavar="action")
    _json_flag(tsub.add_parser("add", parents=[common], help="create a token for a consumer, print it once")).add_argument("name")
    _json_flag(tsub.add_parser("list", parents=[common], help="consumer names and creation dates (never the tokens)"))
    tsub.add_parser("revoke", parents=[common], help="delete a consumer's token").add_argument("name")
    p.set_defaults(func=cmd_tokens)

    p = sub.add_parser("connect", parents=[common], help="give an agent the file transcription tools (MCP)",
                       description="Register the MCP tools with Claude Code for this user, with a token of their own.")
    p.add_argument("client", choices=["claude-code"])
    p.add_argument("--server-name", default="transcribe", help="name in Claude Code (default transcribe)")
    p.add_argument("--token-name", default="claude-code", help="consumer name of its token (default claude-code)")
    p.add_argument("--replace-token", action="store_true", help="replace an existing registration and token")
    p.set_defaults(func=cmd_connect)

    p = sub.add_parser("folders", parents=[common], help="the folders whose recordings clients may list and name: list, add, remove")
    # The actions below leave it out when it is not given, or their default would undo one given before them.
    _client = lambda q, default=argparse.SUPPRESS: q.add_argument(  # noqa: E731
        "--client", metavar="NAME", default=default, help="as this client (a token name) sees them; default: the shared folders")
    _client(_json_flag(p), "voicectl"); p.set_defaults(func=cmd_folders, folders_cmd=None)
    fsub = p.add_subparsers(dest="folders_cmd", metavar="COMMAND")
    _client(_json_flag(fsub.add_parser("list", parents=[common], help="the folders (the default)")))
    for name, text in (("add", "let clients read one more folder"), ("remove", "take a folder out of the list; its files stay")):
        q = _json_flag(fsub.add_parser(name, parents=[common], help=text))
        _client(q); q.add_argument("path", metavar="FOLDER")

    p = sub.add_parser("config", parents=[common], help="show the effective configuration")
    _json_flag(p).set_defaults(func=cmd_config)

    p = sub.add_parser("selftest", parents=[common], help="live round trip (speak, then transcribe) in every language")
    p.set_defaults(func=cmd_selftest)

    p = sub.add_parser("update", parents=[common], help="update packages and models, test, roll back on failure",
                       description="Move Python packages (uv.lock) and models (models.lock.json) to their newest "
                                   "versions released at least --cooldown-days ago, run the tests, restart, "
                                   "self-test; restore the previous versions if anything fails.")
    what = p.add_mutually_exclusive_group()
    what.add_argument("--check", action="store_true", help="only show what would change")
    what.add_argument("--back", action="store_true",
                      help="return to the version before the last update, and turn automatic updates off")
    what.add_argument("--cleanup", action="store_true",
                      help="only remove old downloads; this version and the previous one stay")
    p.add_argument("--cooldown-days", type=float, default=7, help="ignore releases younger than this (default 7)")
    p.add_argument("--no-restart", action="store_true", help="update files but do not restart or self-test")
    p.add_argument("--json", action="store_true", default=False,
                   help="with --check: one JSON object on standard output (for programs)")
    p.set_defaults(func=cmd_update)

    p = sub.add_parser("autoupdate", parents=[common], help="weekly automatic update: enable, disable, status")
    p.add_argument("action", choices=["enable", "disable", "status"])
    p.add_argument("--weekday", default="sun", choices=["sun", "mon", "tue", "wed", "thu", "fri", "sat"],
                   help="day of the week (default sun)")
    p.add_argument("--time", default="02:30", help="HH:MM, local time (default 02:30)")
    p.add_argument("--cooldown-days", type=float, default=7, help="ignore releases younger than this (default 7)")
    p.add_argument("--json", action="store_true", default=False,
                   help="with status: one JSON object on standard output (for programs)")
    p.set_defaults(func=cmd_autoupdate)

    for name, text in (("start", "start the launchd agent"), ("stop", "stop it"),
                       ("restart", "restart it (after a config change)"),
                       ("check", "health 200 and 401 without a token; exit code for monitoring")):
        sub.add_parser(name, parents=[common], help=text).set_defaults(func=cmd_script)
    p = sub.add_parser("logs", parents=[common], help="follow the service log (Ctrl-C to stop)")
    p.add_argument("-n", "--lines", type=int, default=50)
    p.set_defaults(func=cmd_script)
    p = sub.add_parser("install", parents=[common], help="set up the environment and launchd agent (scripts/install.sh)")
    p.add_argument("--no-start", action="store_true")
    p.set_defaults(func=cmd_script)
    p = sub.add_parser("upgrade", parents=[common], help="apply uv.lock, fetch models, restart (scripts/upgrade.sh)")
    p.add_argument("--check", action="store_true", help="only list newer versions of the pinned packages")
    p.set_defaults(func=cmd_script)
    p = sub.add_parser("uninstall", parents=[common], help="remove the launchd agent (scripts/uninstall.sh)")
    p.add_argument("--purge", action="store_true", help="also remove environment, logs, tokens and models")
    p.set_defaults(func=cmd_script)
    return ap


def _main_json(args) -> int:
    """Run a command with --json: its one object on stdout, everything else it prints on stderr,
    and any failure as {"error": {"code", "message"}} with exit code 1."""
    out = sys.stdout

    def emit(obj: dict) -> None:
        out.write(json.dumps(obj, ensure_ascii=False) + "\n")
        out.flush()
    args.emit = emit
    try:
        with contextlib.redirect_stdout(sys.stderr):
            return args.func(args) or 0
    except CliError as e:
        error = {"code": e.code, "message": _sentence(str(e))}
    except KeyboardInterrupt:
        error = {"code": "interrupted", "message": "Stopped before it finished."}
    except Exception as e:  # noqa: BLE001  (a broken config, say: still one object, exit 1)
        error = {"code": "failed", "message": _sentence(f"{type(e).__name__}: {e}")}
    print(f"error: {error['message']}", file=sys.stderr)
    emit({"error": error})
    return 1


def _sentence(text: str) -> str:
    text = " ".join(text.split()) or "Failed."
    text = text[0].upper() + text[1:]
    return text if text.endswith((".", "!", "?")) else text + "."


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if _json(args):
        return _main_json(args)
    try:
        return args.func(args) or 0
    except CliError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    sys.exit(main())
