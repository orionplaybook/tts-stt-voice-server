"""Configuration: config.toml in the project folder, optionally overlaid by config.local.toml
(machine-specific settings such as the token file path; never committed to a public copy).
VOICE_SERVER_CONFIG points at another base file. No secrets live in either file."""

from __future__ import annotations

import os
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .engines import VoiceSpec
from .hosts import check_names

PROJECT_DIR = Path(__file__).resolve().parents[2]


@dataclass
class ServerConfig:
    host: str = "127.0.0.1"
    port: int = 8100
    tokens_file: Path = Path("~/.config/voice-server/tokens.json")
    log_dir: Path = Path("~/Library/Logs/voice-server")
    log_content: bool = False          # debug only: log transcripts and TTS input
    max_upload_mb: float = 25
    max_audio_minutes: float = 30      # longest audio accepted (decoded length), uploads and realtime
    max_input_chars: int = 4096
    queue_timeout_s: float = 30        # waiting for a free slot
    request_timeout_s: float = 180     # one inference job
    mlx_cache_limit_gb: float = 0.25   # MLX keeps freed GPU buffers up to this much
    release_after_request: bool = True # give freed GPU buffers back after every job
    tls_cert: str = ""                 # PEM certificate and key: serve HTTPS (required off loopback)
    tls_key: str = ""
    allow_plain_http_remote: bool = False  # explicit opt-in to plain HTTP on a non-loopback address
    allowed_hosts: list[str] = field(default_factory=list)  # more names a request may use (see hosts.py)


@dataclass
class Folders:
    """What a client may name by path."""
    audio_dirs: list[Path] = field(default_factory=list)
    path_map: dict[str, Path] = field(default_factory=dict)   # the client's folder -> the same one here


@dataclass
class McpConfig:
    """File transcription for agents: the MCP tools at /mcp and their upload and download links."""
    enabled: bool = True
    audio_dirs: list[Path] = field(default_factory=list)      # folders readable by path
    path_map: dict[str, Path] = field(default_factory=dict)   # a client's folder -> the same one here
    consumers: dict[str, Folders] = field(default_factory=dict)  # token name -> its folders, instead of the above
    max_file_mb: float = 1024
    max_audio_minutes: float = 240
    keep_minutes: float = 60           # uploads and finished transcripts
    pause_s: float = 4                 # silences noted in transcripts unless the client says otherwise; 0 = none

    def folders(self, consumer: str) -> Folders:
        """The consumer's own entry, even an empty one; without an entry, the lists shared by all."""
        own = self.consumers.get(consumer)
        return Folders(self.audio_dirs, self.path_map) if own is None else own


@dataclass
class ModelConfig:
    name: str
    kind: str                          # "stt", "tts" or "speakers" (who speaks when)
    repo: str
    preload: bool = True
    idle_unload_s: float = 0           # 0 = keep loaded
    max_queue: int = 8                 # requests waiting or running for this model
    languages: list[str] = field(default_factory=list)
    default_voice: str = ""
    voices: dict[str, dict[str, VoiceSpec]] = field(default_factory=dict)  # voice -> lang|"*" -> spec
    fallback: str = ""                 # TTS model used for languages this one does not speak
    extra_repos: list[str] = field(default_factory=list)  # helper repos the model loads by name
    notes: str = ""


@dataclass
class Config:
    server: ServerConfig
    stt_default: str
    tts_default: str
    models: dict[str, ModelConfig]
    aliases: dict[str, str]            # alias -> model name (both kinds)
    voice_aliases: dict[str, str]      # e.g. OpenAI "nova" -> configured voice name
    source: list[Path]
    mcp: McpConfig = field(default_factory=McpConfig)
    unknown: list[str] = field(default_factory=list)   # [mcp] settings nothing reads: probably typos
    off: dict[str, tuple[str, str]] = field(default_factory=dict)  # models with enabled = false: (table, repo)
    off_about: dict[str, dict] = field(default_factory=dict)  # what their tables say of them

    @property
    def speaker_model(self) -> ModelConfig | None:
        return next((m for m in self.models.values() if m.kind == "speakers"), None)

    def resolve(self, name: str | None, kind: str) -> ModelConfig | None:
        if not name:
            name = self.stt_default if kind == "stt" else self.tts_default
        name = self.aliases.get(name, name)
        model = self.models.get(name)
        if model is None:  # also accept the Hugging Face repo id itself, if configured
            model = next((m for m in self.models.values() if m.repo == name), None)
        return model if model and model.kind == kind else None


LOOPBACK = {"127.0.0.1", "::1", "localhost"}


def is_loopback(host: str) -> bool:
    return host in LOOPBACK or host.startswith("127.")


def base_url(server: "ServerConfig") -> str:
    """URL a local client uses to reach this server (loopback when it listens everywhere)."""
    scheme = "https" if server.tls_cert and server.tls_key else "http"
    host = "127.0.0.1" if server.host in ("0.0.0.0", "::", "") else server.host
    return f"{scheme}://{host}:{server.port}"


def _folder(value: str, setting: str) -> Path:
    path = Path(value).expanduser()
    if not path.is_absolute() or path == Path("/"):
        raise ValueError(f"[mcp] {setting}: {value!r} must be an absolute folder (or start with ~), not /")
    return path


def _folders(raw: dict[str, Any], where: str) -> Folders:
    """audio_dirs and path_map of one table: `where` is "" for [mcp], or "consumers.<name>."."""
    if not isinstance(raw, dict):
        raise ValueError(f"[mcp] {where.rstrip('.')}: must be a table with audio_dirs and path_map")
    dirs, mapped = raw.get("audio_dirs", []), raw.get("path_map", {})
    if not isinstance(dirs, list) or not isinstance(mapped, dict):
        raise ValueError(f"[mcp] {where}audio_dirs must be a list of folders, {where}path_map a table")
    for prefix in mapped:
        if not prefix.startswith("/") or prefix == "/":
            raise ValueError(f"[mcp] {where}path_map {prefix!r}: the client's folder must be an absolute path, not /")
    return Folders([_folder(d, where + "audio_dirs") for d in dirs],
                   {k: _folder(v, where + "path_map") for k, v in mapped.items()})


def mcp_warnings(cfg: Config, tokens: set[str]) -> list[str]:
    """Folder settings that are valid but probably not what was meant. A consumer entry under a
    wrong name matters: the real consumer then gets the shared folders."""
    out = [f"{u}: unknown setting, ignored" for u in cfg.unknown]
    shared = Folders(cfg.mcp.audio_dirs, cfg.mcp.path_map)
    for where, folders in [("[mcp]", shared)] + [(f"[mcp.consumers.{n!r}]", f) for n, f in cfg.mcp.consumers.items()]:
        for d in (*folders.audio_dirs, *folders.path_map.values()):
            if not d.is_dir():
                out.append(f"{where}: no such folder: {d}")
    out += [f"[mcp.consumers.{n!r}]: no token has this name (see voicectl tokens list)"
            for n in cfg.mcp.consumers if n not in tokens]
    return out


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in over.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def _voice_table(raw: dict[str, Any], model_dir: Path) -> dict[str, dict[str, VoiceSpec]]:
    voices: dict[str, dict[str, VoiceSpec]] = {}
    for vname, spec in raw.items():
        per_lang = spec if any(isinstance(v, dict) for v in spec.values()) else {"*": spec}
        voices[vname] = {}
        for lang, s in per_lang.items():
            ref = s.get("ref_audio")
            ref_path = str((model_dir / ref).resolve()) if ref else None
            ref_text = s.get("ref_text")
            if not ref_text and s.get("ref_text_file"):
                ref_text = (model_dir / s["ref_text_file"]).read_text().strip()
            voices[vname][lang] = VoiceSpec(speaker=s.get("speaker"), ref_audio=ref_path,
                                            ref_text=ref_text, instruct=s.get("instruct"))
    return voices


def load_config(path: str | os.PathLike | None = None, local_text: str | None = None) -> Config:
    """`local_text` stands in for config.local.toml: a change can be tried before it is written."""
    base = Path(path or os.environ.get("VOICE_SERVER_CONFIG") or PROJECT_DIR / "config.toml")
    data = tomllib.loads(base.read_text())
    sources = [base]
    local = base.with_name("config.local.toml")
    if local_text is not None or local.exists():
        data = _merge(data, tomllib.loads(local.read_text() if local_text is None else local_text))
        sources.append(local)

    s = data.get("server", {})
    server = ServerConfig(**{k: v for k, v in s.items() if k in ServerConfig.__dataclass_fields__})
    server.tokens_file = Path(str(server.tokens_file)).expanduser()
    server.log_dir = Path(str(server.log_dir)).expanduser()
    for attr in ("tls_cert", "tls_key"):
        if getattr(server, attr):
            setattr(server, attr, str(Path(getattr(server, attr)).expanduser()))
    server.allowed_hosts = check_names(server.allowed_hosts)

    raw = data.get("mcp", {})
    mcp = McpConfig(**{k: v for k, v in raw.items() if k in McpConfig.__dataclass_fields__})
    if isinstance(mcp.pause_s, bool) or not isinstance(mcp.pause_s, (int, float)) or not 0 <= mcp.pause_s <= 3600:
        raise ValueError("[mcp] pause_s: must be a number of seconds from 0 (off) to 3600")
    shared = _folders(raw, "")
    mcp.audio_dirs, mcp.path_map = shared.audio_dirs, shared.path_map
    consumers = raw.get("consumers", {})
    if not isinstance(consumers, dict):
        raise ValueError("[mcp] consumers: must hold one table per token name")
    mcp.consumers = {name: _folders(c, f"consumers.{name}.") for name, c in consumers.items()}
    unknown = [f"[mcp] {k}" for k in raw if k not in McpConfig.__dataclass_fields__]
    unknown += [f"[mcp.consumers.{n!r}] {k}" for n, c in consumers.items() for k in c
                if k not in Folders.__dataclass_fields__]

    models: dict[str, ModelConfig] = {}
    aliases: dict[str, str] = {}
    off: dict[str, tuple[str, str]] = {}
    off_about: dict[str, dict] = {}
    for kind in ("stt", "tts"):
        section = data.get(kind, {})
        for name, m in section.get("models", {}).items():
            if name in models:
                raise ValueError(f"model name {name!r} is used for both STT and TTS")
            if m.get("enabled", True) is False:
                off[name] = (f"{kind}.models.{name}", m["repo"])
                off_about[name] = {**m, "kind": kind}
                continue
            models[name] = ModelConfig(
                name=name, kind=kind, repo=m["repo"], preload=m.get("preload", True),
                idle_unload_s=float(m.get("idle_unload_s", 0)), max_queue=int(m.get("max_queue", 8)),
                languages=list(m.get("languages", [])), default_voice=m.get("default_voice", ""),
                voices=_voice_table(m.get("voices", {}), base.parent), notes=m.get("notes", ""),
                fallback=m.get("fallback", ""), extra_repos=list(m.get("extra_repos", [])))
        aliases.update(section.get("aliases", {}))
    sp = data.get("speakers", {})
    if sp.get("repo") and sp.get("enabled", True):
        if "speakers" in models:
            raise ValueError("the model name 'speakers' is reserved for [speakers]")
        models["speakers"] = ModelConfig(name="speakers", kind="speakers", repo=sp["repo"],
                                         preload=sp.get("preload", False),
                                         idle_unload_s=float(sp.get("idle_unload_s", 600)))
    stt_default = data.get("stt", {}).get("default", "")
    tts_default = data.get("tts", {}).get("default", "")
    for alias, target in aliases.items():
        if target not in models:
            raise ValueError(f"alias {alias!r} points at unknown model {target!r}")
    for m in models.values():
        if m.fallback and (m.fallback not in models or models[m.fallback].kind != m.kind or m.fallback == m.name):
            raise ValueError(f"model {m.name!r}: fallback {m.fallback!r} is not another configured {m.kind} model")
    for kind, default in (("stt", stt_default), ("tts", tts_default)):
        if default not in models or models[default].kind != kind:
            raise ValueError(f"[{kind}] default {default!r} is not a configured {kind} model")
    return Config(server=server, stt_default=stt_default, tts_default=tts_default, models=models,
                  aliases=aliases, voice_aliases=dict(data.get("tts", {}).get("voice_aliases", {})),
                  source=sources, mcp=mcp, unknown=unknown, off=off, off_about=off_about)
