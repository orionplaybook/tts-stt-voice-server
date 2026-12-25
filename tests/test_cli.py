"""voicectl against the in-process app (fake models): commands, token handling, errors."""

import json
import os
import stat
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from voiceserver import cli
from voiceserver.app import create_app
from voiceserver.config import load_config
from voiceserver.tokens import TokenStore


@pytest.fixture(autouse=True)
def isolated_models(monkeypatch, tmp_path):
    """Never touch the real Hugging Face cache, download registry or models.lock.json."""
    from voiceserver import modellock
    state = {"cache": {"fake/old-candidate": 2_000_000_000, "fake/whisper-large-v3-turbo": 1_000_000_000},
             "deleted": [], "synced": 0}
    monkeypatch.setattr(modellock, "REGISTRY", tmp_path / "downloaded.json")
    monkeypatch.setattr(modellock, "LOCK_PATH", tmp_path / "models.lock.json")
    monkeypatch.setattr(modellock, "load", lambda path=None: {})
    monkeypatch.setattr(modellock, "save", lambda repos, path=None: None)
    monkeypatch.setattr(modellock, "cached_repos", lambda: dict(state["cache"]))
    monkeypatch.setattr(modellock, "delete_cached", lambda r: state["deleted"].append(r) or state["cache"].pop(r, 0))
    monkeypatch.setattr(modellock, "sync", lambda cfg, **kw: state.__setitem__("synced", state["synced"] + 1) or [])
    for r in state["cache"]:
        modellock.record_download(r)
    return state


@pytest.fixture
def run(cfg, fake_engines, monkeypatch, capsys):
    """voicectl main() with HTTP routed into a TestClient instead of the network."""
    with TestClient(create_app(cfg)) as tc:
        class InProcess(cli.Client):
            def request(self, method, path, body=None, headers=None):
                h = dict(headers or {})
                if self.token:
                    h["Authorization"] = f"Bearer {self.token}"
                r = tc.request(method, path, content=body, headers=h)
                return r.status_code, {k.lower(): v for k, v in r.headers.items()}, r.content
        monkeypatch.setattr(cli, "Client", InProcess)
        monkeypatch.delenv("VOICE_SERVER_TOKEN", raising=False)
        monkeypatch.delenv("VOICE_SERVER_URL", raising=False)

        def go(*argv):
            code = cli.main([*argv, "--config", str(cfg.source[0])])
            out, err = capsys.readouterr()
            return code, out, err
        yield go


def test_first_use_creates_private_cli_token(run, cfg):
    code, out, err = run("voices")
    assert code == 0 and "fast" in out and "created voicectl's own token" in err
    saved = cfg.server.tokens_file.with_name("voicectl.token")
    assert stat.S_IMODE(saved.stat().st_mode) == 0o600
    assert TokenStore(cfg.server.tokens_file).consumer(saved.read_text().strip()) == "voicectl"
    code, _, err = run("voices")
    assert code == 0 and "created" not in err  # reused, not recreated


def test_say_saves_audio(run, tmp_path):
    target = tmp_path / "hello.ogg"
    code, _, err = run("say", "Hello there, this is a test.", "-o", str(target))
    assert code == 0 and target.read_bytes()[:4] == b"OggS" and "saved" in err


def test_say_reports_a_failed_player(run, tmp_path, monkeypatch):
    player = tmp_path / "afplay"
    monkeypatch.setattr("voiceserver.cli.shutil.which", lambda name: str(player))
    for script, code in (("exit 0", 0), ("echo 'no output device' >&2; exit 1", 1)):
        player.write_text(f"#!/bin/sh\n{script}\n")
        player.chmod(0o755)
        got, _, err = run("say", "Hello there.")
        assert (got == 0) == (code == 0) and ("no output device" in err) == (code == 1)


def test_say_reads_file(run, tmp_path, calls):
    src = tmp_path / "reply.txt"
    src.write_text("Bonjour, ceci est un test de la ligne de commande.")
    code, _, _ = run("say", "-f", str(src), "-o", str(tmp_path / "r.mp3"), "--model", "tts-1")
    assert code == 0 and calls[-1][1] == "fake/Kokoro-82M" and calls[-1][4] == "fr"


def test_transcribe_formats(run, tmp_path, wav_bytes, ogg_bytes):
    a, b = tmp_path / "a.wav", tmp_path / "b.ogg"
    a.write_bytes(wav_bytes)
    b.write_bytes(ogg_bytes)
    code, out, _ = run("transcribe", str(a))
    assert code == 0 and out == "hello there general\n"
    code, out, _ = run("transcribe", str(a), str(b), "--format", "srt", "--language", "fr")
    assert code == 0 and out.count("00:00:00,000 --> 00:00:01,500") == 2 and f"== {b}" in out
    outdir = tmp_path / "out"
    code, _, _ = run("transcribe", str(a), str(b), "-o", str(outdir), "--format", "vtt")
    assert (outdir / "a.vtt").read_text().startswith("WEBVTT") and (outdir / "b.vtt").exists()


def test_transcribe_missing_file(run, tmp_path):
    code, _, err = run("transcribe", str(tmp_path / "nope.ogg"))
    assert code == 1 and "no such file" in err


def test_tokens_lifecycle(run, cfg):
    code, out, _ = run("tokens", "add", "n8n")
    token = out.strip()
    assert code == 0 and token.startswith("vs-")
    code, out, _ = run("tokens", "list")
    assert "n8n" in out and token not in out
    code, _, err = run("tokens", "add", "n8n")
    assert code == 1 and "already exists" in err
    assert run("tokens", "revoke", "n8n")[0] == 0
    assert TokenStore(cfg.server.tokens_file).consumer(token) is None


def test_bad_token_is_explained(run):
    code, _, err = run("--token", "vs-wrong", "voices")
    assert code == 1 and "HTTP 401" in err and "token was refused" in err


def test_voices_and_config(run):
    code, out, _ = run("voices")
    assert code == 0 and "other languages go to quality" in out and "en=af_heart" in out
    code, out, _ = run("config")
    assert code == 0 and "TTS fast" in out and "fallback quality" in out


def test_models_list_shows_unused_downloads(run):
    code, out, _ = run("models")
    assert code == 0 and "STT whisper-turbo (default)  [loaded]" in out
    assert "Downloaded but not used" in out and "fake/old-candidate" in out


def test_models_add_and_remove(run, cfg, monkeypatch, isolated_models):
    import huggingface_hub
    from types import SimpleNamespace
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=lambda repo, expand=None: SimpleNamespace(
        pipeline_tag="text-to-speech", tags=["license:mit"])))
    code, out, _ = run("models", "add", "newvoice", "fake/new-tts", "--languages", "en,fr", "--voice", "anna")
    assert code == 0 and isolated_models["synced"] == 1
    local = cfg.source[0].with_name("config.local.toml").read_text()
    assert "[tts.models.newvoice]" in local and 'speaker = "anna"' in local and "licence: mit" in local
    m = load_config(cfg.source[0]).models["newvoice"]
    assert m.languages == ["en", "fr"] and not m.preload and m.idle_unload_s == 600
    code, _, err = run("models", "add", "newvoice", "fake/other")
    assert code == 1 and "already" in err
    code, out, _ = run("models", "remove", "newvoice", "--yes")
    assert code == 0 and not cfg.source[0].with_name("config.local.toml").exists()  # there was none before


def test_models_remove_never_the_default_nor_one_in_use(run, cfg, isolated_models):
    for argv in (("whisper-turbo",), ("quality",), ("whisper-turbo", "--yes", "--keep-files")):
        code, _, err = run("models", "remove", *argv, "--yes")
        assert code == 1 and "is the default" in err and "cannot be removed" in err
    code, _, err = run("models", "remove", "fast", "--yes")  # "tts-1" points at it
    assert code == 1 and "still used by the name 'tts-1'" in err
    assert not cfg.source[0].with_name("config.local.toml").exists() and isolated_models["deleted"] == []


def test_models_that_came_with_the_tool_are_turned_off_and_back_on(run, cfg, isolated_models):
    local = cfg.source[0].with_name("config.local.toml")
    local.write_text("# mine\n[stt.models.parakeet]  # note\nidle_unload_s = 60\n")
    isolated_models["cache"]["fake/parakeet-tdt"] = 1
    code, out, _ = run("models", "remove", "parakeet", "--yes")
    assert code == 0 and "add it back with" in out and isolated_models["deleted"] == ["fake/parakeet-tdt"]
    assert local.read_text() == "# mine\n[stt.models.parakeet]  # note\nenabled = false\nidle_unload_s = 60\n"
    assert "parakeet" not in load_config(cfg.source[0]).models
    # By name alone, or as any other model by its repo (what the app does): its own settings come back.
    for argv in (("parakeet",), ("something", "fake/parakeet-tdt")):
        local.write_text(local.read_text().replace("true", "false"))
        code, out, _ = run("models", "add", *argv)
        assert code == 0 and "enabled = true" in local.read_text()
        assert load_config(cfg.source[0]).models["parakeet"].idle_unload_s == 60


def test_models_delete_and_clean(run, isolated_models):
    code, _, err = run("models", "delete", "fake/whisper-large-v3-turbo", "--yes")
    assert code == 1 and "used by the configuration" in err
    code, out, _ = run("models", "clean", "--yes")
    assert code == 0 and isolated_models["deleted"] == ["fake/old-candidate"] and "freed 2.0 GB" in out
    code, out, _ = run("models", "clean", "--yes")
    assert "nothing to clean" in out


@pytest.mark.parametrize("argv,script,extra", [
    (["start"], "voice-server.sh", ["start"]), (["stop"], "voice-server.sh", ["stop"]),
    (["restart"], "voice-server.sh", ["restart"]), (["check"], "health-check.sh", []),
    (["logs"], "voice-server.sh", ["logs", "50"]), (["logs", "-n", "200"], "voice-server.sh", ["logs", "200"]),
    (["install", "--no-start"], "install.sh", ["--no-start"]), (["upgrade", "--check"], "upgrade.sh", ["--check"]),
    (["uninstall", "--purge"], "uninstall.sh", ["--purge"]), (["uninstall"], "uninstall.sh", []),
])
def test_service_commands_call_their_scripts(monkeypatch, cfg, argv, script, extra):
    calls = []
    monkeypatch.setattr(cli, "run_script", lambda name, *a: calls.append((name, list(a))) or 0)
    assert cli.main([*argv, "--config", str(cfg.source[0])]) == 0
    assert calls == [(script, extra)]


def test_update_and_autoupdate_status_say_nothing_about_git(run, cfg, monkeypatch):
    """The lock files are machine-local: no "commit them" / "not yet committed" notes."""
    import json
    from voiceserver import updater
    monkeypatch.setattr(updater.Updater, "apply", lambda self, restart=True: {
        "result": "updated", "packages": [{"name": "a", "old": "1", "new": "2"}], "models": []})
    code, out, _ = run("update", "--no-restart")
    assert code == 0 and "commit" not in out
    # A status file written by an older version still carries the field; it is not shown.
    cfg.server.log_dir.mkdir(parents=True, exist_ok=True)
    (cfg.server.log_dir / "update-status.json").write_text(json.dumps({
        "finished": "2026-11-15T02:31:00", "result": "updated", "packages": [{}], "models": [],
        "git_uncommitted": ["uv.lock"]}))
    monkeypatch.setattr(updater, "schedule_description", lambda: None)
    code, out, _ = run("autoupdate", "status")
    assert code == 0 and "last run: 2026-11-15T02:31:00: updated" in out
    assert "commit" not in out and "uv.lock" not in out


# --- Orion Playbook tool contract (version 1): --json output ---------------------------------------

from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]


def one_object(out: str) -> dict:
    """--json prints exactly one JSON object on stdout and nothing else."""
    obj, end = json.JSONDecoder().raw_decode(out.strip())
    assert end == len(out.strip()) and isinstance(obj, dict)
    return obj


@pytest.fixture
def stopped(monkeypatch):
    """The service is not running and its launchd agent is not loaded."""
    monkeypatch.setattr(cli, "_launchd_agent", lambda label: {})
    monkeypatch.setattr(cli, "_health", lambda args, url: (None, {}))


def test_manifest_and_version_agree():
    manifest = json.loads((PROJECT / "orion-tool.json").read_text())
    assert manifest["contract"] == cli.CONTRACT and manifest["id"] == cli.TOOL_ID and manifest["kind"] == "server"
    assert {"status", "config"} <= set(manifest["features"]) and manifest["mcp"]["path"] == "/mcp"
    assert (PROJECT / manifest["ctl"]).is_file() and (PROJECT / manifest["install"]["script"]).is_file()


def test_version_json(run):
    code, out, _ = run("version", "--json")
    assert code == 0 and one_object(out) == {"tool": "voice", "version": cli.__version__, "contract": 1}
    code, out, _ = run("version")
    assert code == 0 and "contract 1" in out


def test_help_names_every_promised_command(capsys):
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    out = capsys.readouterr().out
    assert e.value.code == 0
    for word in ("version", "status", "config", "tokens", "models", "start", "stop", "restart", "selftest",
                 "update", "autoupdate", "logs"):
        assert f"\n    {word} " in out, word


def test_status_json_running(run, monkeypatch):
    monkeypatch.setattr(cli, "_launchd_agent", lambda label: {"state": "running", "pid": "123"})
    code, out, _ = run("status", "--json")
    s = one_object(out)
    assert code == 0 and s["running"] is True and s["installed"] is True and s["service"] == "loaded"
    assert s["url"] == "http://127.0.0.1:8100" and s["version"] == cli.__version__
    assert {m["name"] for m in s["loaded_models"]} == {"fast", "quality", "whisper-turbo"}
    assert s["message"].startswith("Running, 3 models") and s["details"]["pid"] == "123"
    assert s["details"]["running_version"] == cli.__version__
    assert set(s) <= {"installed", "running", "url", "service", "version", "memory_gb", "loaded_models",
                      "processes", "message", "details", "runs_on"}
    assert [x["name"] for x in s["runs_on"]][:3] == ["Python", "mlx-audio", "MLX"]
    assert s["processes"] == [{"name": "voice server", "pid": 123, "role": "tool"}]  # pid from launchctl


@pytest.fixture
def home(monkeypatch, tmp_path):
    """The process tests below read nothing from HOME; point it at a temp folder anyway."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


@pytest.mark.parametrize("agent", [{"state": "running"}, {"state": "running", "pid": "not-a-number"},
                                   {"state": "running", "pid": "0"}, None])
def test_status_json_running_without_a_pid_lists_no_process(run, monkeypatch, agent, home):
    monkeypatch.setattr(cli, "_launchd_agent", lambda label: agent)
    code, out, _ = run("status", "--json")
    s = one_object(out)
    assert code == 0 and s["running"] is True and s.get("processes", []) == []


def test_status_json_stopped_lists_no_process(run, stopped, home):
    code, out, _ = run("status", "--json")
    s = one_object(out)
    assert code == 0 and s["running"] is False and s.get("processes", []) == []


def test_status_plain_text_is_unchanged_by_processes(run, monkeypatch, home):
    monkeypatch.delenv("VOICE_SERVER_LABEL", raising=False)
    monkeypatch.setattr(cli, "_launchd_agent", lambda label: {"state": "running", "pid": "123", "runs": "2"})
    code, out, _ = run("status")
    assert code == 0 and out.splitlines()[0] == "launchd agent local.voice-server: running, pid 123, started 2 time(s)"
    assert "processes" not in out and "voice server" not in out


def test_status_stopped_is_not_a_failure(run, stopped):
    code, out, _ = run("status", "--json")
    s = one_object(out)
    assert code == 0 and s["running"] is False and s["service"] == "not_loaded" and s["loaded_models"] == []
    assert "voicectl start" in s["message"]
    code, out, _ = run("status")  # the plain form too: stopped is a state (`voicectl check` is for monitoring)
    assert code == 0 and "not answering" in out


def test_config_json_has_addresses_and_no_secret(run, cfg):
    token = TokenStore(cfg.server.tokens_file).add("secret-holder")
    code, out, _ = run("config", "--json")
    c = one_object(out)
    assert code == 0 and c["url"] == "http://127.0.0.1:8100" and c["mcp_url"] == "http://127.0.0.1:8100/mcp"
    assert c["files"] == [str(cfg.source[0].resolve())] and all(f.startswith("/") for f in c["files"])
    assert c["settings"]["models"]["fast"]["fallback"] == "quality" and c["settings"]["server"]["tls_key"] == "not set"
    assert token not in out and "sha256" not in out
    assert set(c) <= {"url", "mcp_url", "files", "settings", "details"}


def test_config_json_shows_only_whether_tls_key_is_set(run, cfg):
    local = cfg.source[0].with_name("config.local.toml")
    local.write_text('[server]\ntls_cert = "/nowhere/cert.pem"\ntls_key = "/nowhere/key.pem"\n')
    code, out, _ = run("config", "--json")
    c = one_object(out)
    assert code == 0 and c["settings"]["server"]["tls_key"] == "set" and "key.pem" not in out
    assert c["url"].startswith("https://") and c["files"][1] == str(local.resolve())


def test_tokens_json(run, cfg):
    code, out, _ = run("tokens", "add", "orion-toolkit", "--json")
    t = one_object(out)
    assert code == 0 and t["name"] == "orion-toolkit" and TokenStore(cfg.server.tokens_file).consumer(t["token"]) == "orion-toolkit"
    code, out, _ = run("tokens", "list", "--json")
    listed = one_object(out)
    assert code == 0 and [e["name"] for e in listed["tokens"]] == ["orion-toolkit"] and t["token"] not in out
    assert listed["tokens"][0]["created"].endswith("Z")
    code, out, err = run("tokens", "add", "orion-toolkit", "--json")
    assert code == 1 and one_object(out)["error"]["code"] == "exists" and "already exists" in err
    code, out, _ = run("tokens", "add", "Bad Name", "--json")
    assert code == 1 and one_object(out)["error"]["code"] == "invalid_name"


def test_tokens_list_json_when_empty_and_stopped(run, stopped):
    code, out, _ = run("tokens", "list", "--json")
    assert code == 0 and one_object(out) == {"tokens": []}


def test_models_list_json(run, isolated_models):
    code, out, _ = run("models", "list", "--json")
    models = {m["name"]: m for m in one_object(out)["models"]}
    assert code == 0 and set(models) == {"whisper-turbo", "parakeet", "fast", "quality"}
    w = models["whisper-turbo"]
    assert w["kind"] == "stt" and w["default"] is True and w["loaded"] is True and w["size_gb"] == 1.0
    assert w["aliases"] == ["gpt-live-transcribe", "whisper-1"] and w["removable"] is False
    assert w["default_for"] == ["transcribe_file"] and models["parakeet"]["default_for"] == []
    assert w["default_titles"] == ["transcription"] and models["parakeet"]["default_titles"] == []
    assert one_object(out)["available"] == []
    assert w["used_by"] == ["transcribe_file"] and models["quality"]["used_by"] == ["say", "voices"]
    assert models["parakeet"]["default"] is False and models["parakeet"]["loaded"] is False
    code, out2, _ = run("models", "--json")  # `voicectl models` is the same listing
    assert code == 0 and one_object(out2) == one_object(out)


def test_models_list_gives_the_voices_to_choose_from(run, isolated_models, monkeypatch):
    """Those named in the settings, then the model's own; "default" is what no voice gives."""
    from voiceserver import engines
    monkeypatch.setattr(engines, "native_voices", lambda repo: ["af_bella", "bright"] if "Kokoro" in repo else [])
    models = {m["name"]: m["details"] for m in one_object(run("models", "list", "--json")[1])["models"]}
    assert models["fast"]["choices"] == {"voice": {"named": ["bright"], "own": ["af_bella"]}}
    assert models["quality"]["choices"] == {"voice": {"named": [], "own": []}}
    assert "choices" not in models["parakeet"]


def test_models_list_json_when_stopped(run, monkeypatch):
    monkeypatch.setattr(cli, "_loaded_models", lambda args: None)
    code, out, _ = run("models", "list", "--json")
    assert code == 0 and all(m["loaded"] is None for m in one_object(out)["models"])


def test_models_discover_json(run, monkeypatch):
    import datetime as dt
    from types import SimpleNamespace

    import huggingface_hub
    now = dt.datetime.now(dt.timezone.utc)
    found = [SimpleNamespace(id="mlx-community/new-tts", pipeline_tag="text-to-speech", last_modified=now,
                             downloads=12, tags=["license:apache-2.0"]),
             SimpleNamespace(id="mlx-community/some-llm", pipeline_tag="text-generation", last_modified=now,
                             downloads=5, tags=[]),
             SimpleNamespace(id="fake/whisper-large-v3-turbo", pipeline_tag="automatic-speech-recognition",
                             last_modified=now, downloads=1, tags=[])]
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(list_models=lambda **kw: found))
    code, out, err = run("models", "discover", "--json", "--days", "30")
    c = one_object(out)["candidates"]
    assert code == 0 and [x["repo"] for x in c] == ["mlx-community/new-tts", "fake/whisper-large-v3-turbo"]
    assert c[0]["kind"] == "tts" and c[0]["licence"] == "apache-2.0" and c[0]["updated"] == now.isoformat()
    assert c[1]["note"].startswith("already configured") and c[1]["details"]["configured"] is True
    assert "MLX speech models" in err  # the human text went to stderr


def test_models_removable_says_what_remove_does(run):
    code, out, _ = run("models", "list", "--json")
    assert {m["name"] for m in one_object(out)["models"] if m["removable"]} == {"parakeet"}


def test_models_add_refusals_change_nothing(run, cfg, monkeypatch, isolated_models):
    import huggingface_hub
    from types import SimpleNamespace

    from voiceserver import modellock, stopping
    info = SimpleNamespace(pipeline_tag="text-to-speech", tags=["license:mit"])
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=lambda repo, expand=None: info))
    local = cfg.source[0].with_name("config.local.toml")

    def refused(*argv):
        code, out, _ = run("models", "add", *argv, "--json")
        assert code == 1 and not local.exists()
        return one_object(out)["error"]["code"]
    assert refused("a.b", "fake/x") == "invalid_name" and refused("x", "../../etc") == "not_found"
    assert refused("x", "fake/parakeet-tdt") == "exists" and refused("x") == "usage"
    with stopping.exclusive(modellock.LOCK_PATH.parent):
        assert refused("x", "fake/x") == "busy"

    def broken(cfg, **kw):
        raise OSError("network is down")
    monkeypatch.setattr(modellock, "sync", broken)
    assert refused("x", "fake/x") == "download_failed"
    info.pipeline_tag = None
    assert refused("x", "fake/x") == "kind_needed"


def test_models_add_json(run, cfg, monkeypatch, isolated_models):
    import huggingface_hub
    from types import SimpleNamespace
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=lambda repo, expand=None: SimpleNamespace(
        pipeline_tag="automatic-speech-recognition", tags=["license:mit"])))
    code, out, err = run("models", "add", "newstt", "fake/new-stt", "--json")
    m = one_object(out)
    assert code == 0 and isolated_models["synced"] == 1 and "added STT model" in err
    assert m["name"] == "newstt" and m["kind"] == "stt" and m["repo"] == "fake/new-stt" and m["removable"] is True
    code, out, _ = run("models", "add", "newstt", "fake/other", "--json")
    assert code == 1 and one_object(out)["error"]["code"] == "exists"


def test_json_error_on_a_broken_config(capsys, tmp_path):
    bad = tmp_path / "config.toml"
    bad.write_text("[stt\n")
    code = cli.main(["config", "--json", "--config", str(bad)])
    out, err = capsys.readouterr()
    e = one_object(out)["error"]
    assert code == 1 and e["code"] == "failed" and e["message"].endswith(".") and "error:" in err


def test_logs_becomes_its_script_so_stopping_it_leaves_nothing(monkeypatch):
    from voiceserver import cli as command
    seen = {}
    monkeypatch.setattr("os.execv", lambda path, cmd: seen.update(cmd=cmd))
    monkeypatch.setattr(command.subprocess, "call", lambda cmd, **k: 0)
    command.run_script("any.sh", "logs", "100")
    assert seen["cmd"][0] == "/bin/bash" and seen["cmd"][2:] == ["logs", "100"]


def test_the_version_is_the_same_everywhere():
    import tomllib
    from pathlib import Path

    from voiceserver import __version__
    root = Path(__file__).parents[1]
    assert tomllib.loads((root / "pyproject.toml").read_text())["project"]["version"] == __version__
    # Not uv.lock: it is this machine's own, and may still hold the version of before.


def test_models_unload(run, monkeypatch):
    code, out, _ = run("models", "unload", "fast")
    assert code == 0 and "left memory" in out
    code, out, _ = run("models", "unload", "fast")
    assert code == 0 and "is not in memory" in out
    assert "no model named" in run("models", "unload", "nope")[2]
    real = cli.Client.request
    monkeypatch.setattr(cli.Client, "request", lambda self, method, path, *a, **kw: (404, {}, b"{}")
                        if path.endswith("/unload") else real(self, method, path, *a, **kw))
    code, _, err = run("models", "unload", "quality")  # the running service is from before this command
    assert code == 1 and "Restart it first" in err


def test_models_load(run, monkeypatch, isolated_models):
    monkeypatch.setattr(cli, "_available_memory_gb", lambda: 3.0)
    code, _, err = run("models", "load", "parakeet")
    assert code == 1 and "not downloaded" in err
    isolated_models["cache"]["fake/parakeet-tdt"] = 2_500_000_000
    code, _, err = run("models", "load", "parakeet")
    assert code == 1 and "Nothing was loaded" in err and "3.0 GB free" in err
    assert "is not in memory" in run("models", "unload", "parakeet")[1]
    monkeypatch.setattr(cli, "_available_memory_gb", lambda: 20.0)
    code, out, _ = run("models", "load", "parakeet")
    assert code == 0 and "parakeet is in memory" in out
    assert "already in memory" in run("models", "load", "parakeet")[1]


@pytest.fixture
def added(run, cfg, monkeypatch):
    """A text to speech model the user added, and config.local.toml."""
    from types import SimpleNamespace

    import huggingface_hub
    monkeypatch.setattr(huggingface_hub, "HfApi", lambda: SimpleNamespace(model_info=lambda repo, expand=None: SimpleNamespace(
        pipeline_tag="text-to-speech", tags=["license:mit"])))
    local = cfg.source[0].with_name("config.local.toml")
    local.write_text("# mine\n[tts]\n# a note\n")
    assert run("models", "add", "newvoice", "fake/new-tts", "--voice", "anna")[0] == 0
    return local


def test_models_default_then_the_old_one_can_go(run, cfg, added, isolated_models):
    entry = lambda n: next(m for m in json.loads(run("models", "--json")[1])["models"] if m["name"] == n)  # noqa: E731
    assert entry("newvoice")["can_default"] == [{"title": "speech"}] and entry("quality")["can_default"] == []
    code, out, _ = run("models", "default", "newvoice")
    now = load_config(cfg.source[0])
    assert code == 0 and "instead of quality" in out and now.tts_default == "newvoice" and now.stt_default == "whisper-turbo"
    assert now.aliases["tts-1-hd"] == "newvoice" and now.aliases["tts-1"] == "fast"  # only those that meant the old one
    assert added.read_text().startswith("# mine\n[tts]\n") and "# a note" in added.read_text()
    assert "already the default" in run("models", "default", "newvoice")[1]
    assert "cannot be removed" in run("models", "remove", "newvoice", "--yes")[2]
    assert "for the languages it does not speak" in run("models", "remove", "quality", "--yes")[2]  # fast needs it
    assert run("models", "default", "fast")[0] == 0 and run("models", "remove", "newvoice", "--yes")[0] == 0
    assert "no model named" in run("models", "default", "nope")[2]


def test_models_rename(run, cfg, added):
    entries = {m["name"]: m["renamable"] for m in json.loads(run("models", "--json")[1])["models"]}
    assert entries["newvoice"] is True and entries["fast"] is False
    run("models", "default", "newvoice")
    code, out, _ = run("models", "rename", "newvoice", "anna")
    now = load_config(cfg.source[0])
    assert code == 0 and "must now ask for 'anna'" in out and "newvoice" not in added.read_text()
    assert now.tts_default == "anna" and now.aliases["tts-1-hd"] == "anna" and now.models["anna"].repo == "fake/new-tts"
    assert now.models["anna"].voices["default"]["*"].speaker == "anna"
    before = added.read_text()
    for argv, why in ((("fast", "x"), "keeps its name"), (("anna", "fast"), "already"), (("anna", "tts-1"), "already"),
                      (("anna", "a b"), "letters"), (("nope", "x"), "no model named")):
        code, _, err = run("models", "rename", *argv)
        assert code == 1 and why in err and added.read_text() == before
    assert run("models", "default", "quality")[0] == 0 and run("models", "remove", "anna", "--yes")[0] == 0
    assert "anna" not in added.read_text()


def test_a_model_in_memory_leaves_it_before_it_is_removed(run, cfg, monkeypatch, isolated_models):
    isolated_models["cache"]["fake/parakeet-tdt"] = 1
    monkeypatch.setattr(cli, "_available_memory_gb", lambda: 20.0)
    assert run("models", "load", "parakeet")[0] == 0
    real, asked = cli.Client.request, []

    def request(self, method, path, *a, **kw):
        asked.append(path)
        return (409, {}, b"{}") if busy and path.endswith("/unload") else real(self, method, path, *a, **kw)
    monkeypatch.setattr(cli.Client, "request", request)
    busy = True
    code, _, err = run("models", "remove", "parakeet", "--yes")
    assert code == 1 and "is working now" in err and isolated_models["deleted"] == []
    assert not cfg.source[0].with_name("config.local.toml").exists()
    busy = False
    code, out, _ = run("models", "remove", "parakeet", "--yes")
    assert code == 0 and "parakeet left memory" in out and isolated_models["deleted"] == ["fake/parakeet-tdt"]
    assert "/v1/models/parakeet/unload" in asked


def test_qwen3_asr_is_not_installed_unless_asked_for():
    from voiceserver.config import PROJECT_DIR, load_config
    shipped = load_config(PROJECT_DIR / "config.toml", local_text="")
    assert "qwen3-asr" in shipped.off and "qwen3-asr" not in shipped.models


@pytest.fixture
def home_dir(monkeypatch, tmp_path):
    h = tmp_path / "home"
    for d in ("Rec/sub", "Other", "Desktop"):
        (h / d).mkdir(parents=True)
    monkeypatch.setenv("HOME", str(h))
    return h


def folders(run, *argv):
    code, out, _ = run("folders", *argv, "--json")
    return code, json.loads(out)


def test_folders_are_listed_added_and_removed(run, cfg, home_dir):
    local = cfg.source[0].with_name("config.local.toml")
    local.write_text('# mine\n[mcp]\naudio_dirs = [\n  "~/Rec",  # a note\n]\npause_s = 2\n')
    code, seen = folders(run, "list")
    assert code == 0 and seen == {"folders": [{"path": str(home_dir / "Rec"), "removable": True, "note": None}],
                                  "shared": True, "used_by": "list_recordings"}
    code, seen = folders(run, "add", str(home_dir / "Desktop"))
    assert code == 0 and seen["changed"] and "macOS" in seen["folders"][1]["note"]
    assert local.read_text() == '# mine\n[mcp]\naudio_dirs = ["~/Rec", "~/Desktop"]\npause_s = 2\n'
    before = local.read_text()
    assert folders(run, "add", str(home_dir / "Rec/sub"))[1]["changed"] is False and local.read_text() == before
    (home_dir / "Desktop").rmdir()
    assert "not there" in folders(run, "list")[1]["folders"][1]["note"]
    assert [f["path"] for f in folders(run, "remove", str(home_dir / "Desktop"))[1]["folders"]] == [str(home_dir / "Rec")]
    assert "restart to apply" in run("folders", "remove", "~/Rec")[1]
    assert load_config(cfg.source[0]).mcp.audio_dirs == [] and load_config(cfg.source[0]).mcp.pause_s == 2


def test_folders_too_wide_or_wrong_are_refused(run, cfg, home_dir):
    (home_dir / "up").symlink_to("/")
    for bad, code in ((str(home_dir), "too_wide"), ("/", "too_wide"), (str(home_dir.parent), "too_wide"), (str(home_dir / "up"), "too_wide"),
                      (str(home_dir / "gone"), "not_found"), ("Rec", "invalid_folder")):
        got, out = folders(run, "add", bad)
        assert got == 1 and out["error"]["code"] == code, bad
    assert folders(run, "remove", str(home_dir / "Rec"))[1]["error"]["code"] == "not_found"
    assert not cfg.source[0].with_name("config.local.toml").exists()


def test_folders_of_one_client_stay_its_own(run, cfg, home_dir):
    local = cfg.source[0].with_name("config.local.toml")
    local.write_text('[mcp]\naudio_dirs = ["~/Rec"]\n\n[mcp.consumers."app-1"]\naudio_dirs = []\npath_map = { "/data" = "~/Other" }\n')
    seen = folders(run, "list", "--client", "app-1")[1]
    assert not seen["shared"] and [(f["path"], f["removable"]) for f in seen["folders"]] == [(str(home_dir / "Other"), False)]
    (home_dir / "Mine").mkdir()
    assert folders(run, "add", str(home_dir / "Mine"), "--client", "app-1")[1]["changed"]
    now = load_config(cfg.source[0]).mcp
    assert now.audio_dirs == [home_dir / "Rec"] and now.consumers["app-1"].audio_dirs == [home_dir / "Mine"]
    assert now.consumers["app-1"].path_map == {"/data": home_dir / "Other"}


def test_a_client_named_before_the_action_counts(run, cfg, home_dir):
    cfg.source[0].with_name("config.local.toml").write_text('[mcp.consumers."app-1"]\naudio_dirs = []\n')
    assert run("folders", "--client", "app-1", "add", str(home_dir / "Rec"))[0] == 0
    now = load_config(cfg.source[0]).mcp
    assert now.audio_dirs == [] and now.consumers["app-1"].audio_dirs == [home_dir / "Rec"]


def test_the_home_folder_is_refused_however_it_is_spelled(run, cfg, home_dir):
    real = Path(os.path.realpath(home_dir))
    twin, other_case = Path("/System/Volumes/Data", *real.parts[1:]), real.with_name("HOME")
    tried = [p for p in (twin, twin.parent, other_case, Path("/System/Volumes/Data")) if p.exists()]
    assert tried
    for p in tried:
        assert folders(run, "add", str(p))[1]["error"]["code"] == "too_wide", p


def test_a_folder_written_the_long_way_can_be_removed(run, cfg, home_dir):
    cfg.source[0].with_name("config.local.toml").write_text('[mcp]\naudio_dirs = ["~/Rec/../Rec"]\n')
    assert folders(run, "remove", str(home_dir / "Rec"))[1]["changed"]


def test_a_model_that_is_off_is_offered(tmp_path):
    """The real config.toml, without this Mac's own settings."""
    base = tmp_path / "config.toml"
    base.write_text((Path(cli.__file__).parents[2] / "config.toml").read_text())
    offered, = cli._available(SimpleNamespace(config=base))
    assert (offered["name"], offered["kind"]) == ("qwen3-asr", "stt") and offered["size_gb"] > 1 and "Qwen3-ASR" in offered["note"]
