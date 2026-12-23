"""File transcription for agents: MCP tools, upload links, allowed folders, long recordings."""

import json
import os
import subprocess
import time
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pytest
from fastapi.testclient import TestClient

from voiceserver import audio, cli, engines
from voiceserver.__main__ import main as server_main
from voiceserver.app import create_app
from voiceserver.config import Folders, load_config
from voiceserver.tokens import TokenStore

HEADERS = {"Accept": "application/json, text/event-stream"}


def rpc(client, method, params=None, **headers):
    r = client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params or {}},
                    headers={**HEADERS, **headers})
    assert r.status_code == 200, r.text
    return r.json()["result"]


def call(client, tool, headers=None, **arguments):
    result = rpc(client, "tools/call", {"name": tool, "arguments": arguments}, **(headers or {}))
    if result.get("isError"):
        raise AssertionError(result["content"][0]["text"])
    return result["structuredContent"]


def error(client, tool, headers=None, **arguments):
    result = rpc(client, "tools/call", {"name": tool, "arguments": arguments}, **(headers or {}))
    assert result.get("isError"), result
    return result["content"][0]["text"]


@pytest.fixture
def folder(cfg, tmp_path, wav_bytes):
    d = tmp_path / "recordings"
    d.mkdir()
    (d / "note.wav").write_bytes(wav_bytes)
    cfg.mcp.audio_dirs = [d]
    return d


def tone(seconds, *codec, quiet_at=None):
    gate = f",volume=0:enable='between(t,{quiet_at},{quiet_at}+0.4)'" if quiet_at else ""
    return ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", f"sine=frequency=440:duration={seconds}",
            "-af", f"anull{gate}", "-ac", "1", "-ar", "16000", *codec]


def test_tools_need_a_token_and_are_listed(client):
    assert client.post("/mcp", json={}, headers={"Authorization": "Bearer nope"}).status_code == 401
    tools = {t["name"]: t for t in rpc(client, "tools/list")["tools"]}
    assert set(tools) == {"transcribe_file", "get_transcript", "prepare_upload", "list_recordings", "list_models"}
    assert all(len(t["description"]) > 80 for t in tools.values())
    # The app's field texts in orion-tool.json (mcp.help) are about fields that exist.
    mcp = json.loads((Path(__file__).parents[1] / "orion-tool.json").read_text())["mcp"]
    texts = mcp["help"]
    assert set(mcp["last"]) <= set(tools)
    fields = {f"{n}.{f}" for t, schema in ((n, t["inputSchema"]) for n, t in tools.items()) for n in (t, "*") for f in schema.get("properties", {})}
    assert set(texts) <= fields


def test_path_in_an_allowed_folder(client, folder, calls):
    r = call(client, "transcribe_file", file=str(folder / "note.wav"), language="fr", prompt="Acme")
    assert r["status"] == "done" and r["transcript"] == "hello there general"
    assert r["file"] == "note.wav" and r["language"] == "fr" and r["model"] == "whisper-turbo"
    assert [c for c in calls if c[3] == "Acme"] == [("stt", "fake/whisper-large-v3-turbo", "fr", "Acme", 32000)]
    srt = call(client, "get_transcript", job_id=r["job_id"], format="srt")["transcript"]
    assert "00:00:01,500 --> 00:00:02,000" in srt  # clamped to the 2 s there are


def test_other_paths_are_refused_alike(client, folder, tmp_path, wav_bytes):
    (tmp_path / "private.wav").write_bytes(wav_bytes)
    (folder / "link.wav").symlink_to(tmp_path / "private.wav")
    (tmp_path / "recordings-2").mkdir()
    (tmp_path / "recordings-2" / "x.wav").write_bytes(wav_bytes)
    answers = {error(client, "transcribe_file", file=str(p)) for p in (
        tmp_path / "private.wav", tmp_path / "missing.wav", folder / ".." / "private.wav", folder / "link.wav",
        tmp_path / "recordings-2" / "x.wav", "note.wav", "/etc/passwd")}
    assert len(answers) == 1 and "[path_not_allowed]" in answers.pop()
    assert "[file_not_found]" in error(client, "transcribe_file", file=str(folder / "missing.wav"))
    os.mkfifo(folder / "pipe.wav")
    assert "[not_a_file]" in error(client, "transcribe_file", file=str(folder / "pipe.wav"))
    (folder / "text.wav").write_text("not audio at all")
    assert "[bad_audio]" in error(client, "transcribe_file", file=str(folder / "text.wav"))
    assert "[unknown_model]" in error(client, "transcribe_file", file=str(folder / "note.wav"), model="fast")


def test_container_paths_are_mapped(client, cfg, folder):
    cfg.mcp.audio_dirs = []
    cfg.mcp.path_map = {"/data/audio": folder}
    assert call(client, "transcribe_file", file="/data/audio/note.wav")["status"] == "done"
    assert "[path_not_allowed]" in error(client, "transcribe_file", file="/data/audio/../../etc/passwd")
    assert "[path_not_allowed]" in error(client, "transcribe_file", file="/data/audio2/note.wav")


def test_recordings_are_listed_newest_first(client, cfg, folder, tmp_path, wav_bytes):
    (tmp_path / "private.wav").write_bytes(wav_bytes)
    (folder / "sub").mkdir()
    (folder / ".hidden").mkdir()
    for i, n in enumerate(("sub/Anna.M4A", "notes.txt", ".x.wav", ".hidden/y.wav")):
        (folder / n).write_bytes(wav_bytes)
        os.utime(folder / n, (2_000_000_000 + i,) * 2)
    (folder / "link.wav").symlink_to(tmp_path / "private.wav")
    r = call(client, "list_recordings")
    assert [x["file"] for x in r["recordings"]] == [str(folder / "sub/Anna.M4A"), str(folder / "note.wav")]
    assert r["recordings"][0]["modified"].startswith("2033-05-1") and r["total"] == 2
    assert call(client, "transcribe_file", file=r["recordings"][0]["file"])["status"] == "done"
    assert [x["file"] for x in call(client, "list_recordings", limit=1)["recordings"]] == [str(folder / "sub/Anna.M4A")]
    assert call(client, "list_recordings", name="NOTE")["total"] == 1
    cfg.mcp.audio_dirs, cfg.mcp.path_map = [], {"/data/audio": folder}  # a container sees its own paths
    files = [x["file"] for x in call(client, "list_recordings")["recordings"]]
    assert files == ["/data/audio/sub/Anna.M4A", "/data/audio/note.wav"]
    assert call(client, "transcribe_file", file=files[0])["status"] == "done"
    cfg.mcp.path_map = {"/data/audio": folder / "gone"}
    r = call(client, "list_recordings")
    assert r["total"] == 0 and len(r["unreadable_folders"]) == 1
    cfg.mcp.path_map = {}
    assert "prepare_upload" in call(client, "list_recordings")["note"]


@pytest.fixture
def two(cfg, client, tmp_path, wav_bytes):
    """Consumers anna and ben: the same client path, each mapped to a folder of their own."""
    heads = {}
    for name in ("anna", "ben"):
        d = tmp_path / name / "Recordings"
        d.mkdir(parents=True)
        (d / f"{name}.wav").write_bytes(wav_bytes)
        cfg.mcp.consumers[name] = Folders(path_map={"/data/Recordings": d})
        heads[name] = {"Authorization": "Bearer " + TokenStore(cfg.server.tokens_file).add(name)}
    return heads


def test_consumers_have_their_own_folders(client, folder, two):
    for name, other in (("anna", "ben"), ("ben", "anna")):
        h, mine = two[name], f"/data/Recordings/{name}.wav"
        assert [r["file"] for r in call(client, "list_recordings", h)["recordings"]] == [mine]
        assert call(client, "list_recordings", h, name=other)["total"] == 0
        assert call(client, "list_models", h)["readable_folders"] == ["/data/Recordings"]
        assert call(client, "transcribe_file", h, file=mine)["status"] == "done"
        # under the shared client path, the other's file is simply a file that does not exist
        theirs, missing = (error(client, "transcribe_file", h, file=f"/data/Recordings/{n}.wav") for n in (other, "x"))
        assert theirs.replace(other, "x") == missing and "[file_not_found]" in missing


def test_no_way_into_another_consumers_folder(client, folder, two, tmp_path):
    ben = tmp_path / "ben" / "Recordings"
    (tmp_path / "anna" / "Recordings" / "link.wav").symlink_to(ben / "ben.wav")
    (tmp_path / "anna" / "Recordings" / "dir").symlink_to(ben)
    answers = {error(client, "transcribe_file", two["anna"], file=str(p)) for p in (
        ben / "ben.wav", ben / "missing.wav", folder / "note.wav", folder / "missing.wav",
        "/data/Recordings/../../ben/Recordings/ben.wav", "/data/Recordings/../../ben/Recordings/missing.wav",
        "/data/Recordings/link.wav", "/data/Recordings/dir/ben.wav", "/data/Recordings/dir/missing.wav")}
    assert len(answers) == 1 and "[path_not_allowed]" in answers.pop()
    assert [r["file"] for r in call(client, "list_recordings", two["anna"])["recordings"]] == ["/data/Recordings/anna.wav"]


def test_consumer_without_an_entry_keeps_the_shared_folders(client, cfg, folder, two, tmp_path):
    assert [r["file"] for r in call(client, "list_recordings")["recordings"]] == [str(folder / "note.wav")]
    assert call(client, "list_models")["readable_folders"] == [str(folder)]
    assert call(client, "transcribe_file", file=str(folder / "note.wav"))["status"] == "done"
    assert "[path_not_allowed]" in error(client, "transcribe_file", file=str(tmp_path / "ben/Recordings/ben.wav"))
    assert "[path_not_allowed]" in error(client, "transcribe_file", file="/data/Recordings/ben.wav")
    cfg.mcp.consumers["tester"] = Folders()  # an empty entry: uploads only, not the shared folders
    assert "prepare_upload" in call(client, "list_recordings")["note"]
    assert "[path_not_allowed]" in error(client, "transcribe_file", file=str(folder / "note.wav"))
    del cfg.mcp.consumers["tester"]
    cfg.mcp.audio_dirs = []  # nothing shared: denied by default, while the entries still work
    assert "[path_not_allowed]" in error(client, "transcribe_file", file=str(folder / "note.wav"))
    assert call(client, "list_recordings", two["ben"])["total"] == 1


def test_consumer_folders_in_the_config(cfg, tmp_path, capsys):
    path = cfg.source[0]
    base = path.read_text()
    good = tmp_path / "shared"
    good.mkdir()
    TokenStore(cfg.server.tokens_file).add("anna")
    entry = f'\n[mcp.consumers."anna"]\naudio_dirs = []\npath_map = {{ "/data/Recordings" = "{good}" }}\n'
    path.write_text(base + entry)
    assert load_config(path).mcp.folders("anna").path_map == {"/data/Recordings": good}
    server_main(["--config", str(path), "--check-config"])
    assert "config OK" in (got := capsys.readouterr()).out and "warning" not in got.err
    path.write_text(base + entry + f'[mcp.consumers.bob]\naudio_dir = []\naudio_dirs = ["{tmp_path}/gone"]\n'
                    '[mcp.consumer.carl]\naudio_dirs = []\n')
    server_main(["--config", str(path), "--check-config"])  # warns, does not fail
    err = capsys.readouterr().err
    assert "'bob']: no token" in err and "no such folder" in err and "audio_dir: unknown" in err
    assert "[mcp] consumer: unknown" in err and "anna" not in err
    for bad in ('audio_dirs = ["relative"]', 'audio_dirs = ["/"]', 'audio_dirs = "~/x"', 'path_map = { "data" = "~/x" }',
                'path_map = { "/" = "~/x" }', 'path_map = { "/data" = "/" }'):
        path.write_text(base + f"\n[mcp.consumers.anna]\n{bad}\n")
        with pytest.raises(ValueError, match="consumers.anna"):
            load_config(path)


def test_playlist_cannot_open_other_files(client, folder):
    (folder / "list.m3u8").write_text(f"#EXTM3U\n#EXTINF:2,\nfile://{folder}/note.wav\n#EXT-X-ENDLIST\n")
    (folder / "list.ffconcat").write_text("ffconcat version 1.0\nfile note.wav\n")
    for name in ("list.m3u8", "list.ffconcat"):
        assert "[bad_audio]" in error(client, "transcribe_file", file=str(folder / name))


def test_upload_link_works_once_without_a_token(client, wav_bytes, caplog):
    caplog.set_level("INFO", logger="voiceserver")
    up = call(client, "prepare_upload", {"Host": "voice:8100"}, path="/data/it's here.wav")
    assert up["upload_url"].startswith("http://voice:8100/v1/uploads/")  # the name this client uses
    assert up["command"].startswith("curl -fsS -T '/data/it'\"'\"'s here.wav' http://voice:8100/")
    assert "[upload_missing]" in error(client, "transcribe_file", file=up["file"])
    path, anonymous = urlsplit(up["upload_url"]).path, {"Authorization": ""}
    assert client.put(path, content=b"", headers=anonymous).status_code == 400   # failed: may be retried
    assert client.put(path, content=b"x" * (3 * 2**20), headers=anonymous).status_code == 200  # over the API's 1 MB
    assert client.put(path, content=wav_bytes, headers=anonymous).status_code == 409
    assert client.put("/v1/uploads/guess", content=wav_bytes, headers=anonymous).status_code == 404
    assert path.rsplit("/", 1)[1] not in caplog.text
    up = call(client, "prepare_upload", path="a.wav")
    client.put(urlsplit(up["upload_url"]).path, content=wav_bytes, headers=anonymous)
    r = call(client, "transcribe_file", file=up["file"])
    assert r["status"] == "done" and r["file"] == "a.wav"
    got = client.get(urlsplit(r["download_url"]).path + "?format=vtt", headers=anonymous)
    assert got.status_code == 200 and got.text.startswith("WEBVTT")
    assert client.get("/v1/transcripts/guess", headers=anonymous).status_code == 404


def test_upload_limits(client, cfg):
    cfg.mcp.max_file_mb = 1
    up = call(client, "prepare_upload", path="big.wav")
    assert client.put(urlsplit(up["upload_url"]).path, content=b"x" * (2**20 + 1)).status_code == 413
    for _ in range(7):
        call(client, "prepare_upload", path="x.wav")
    assert "[too_many_uploads]" in error(client, "prepare_upload", path="x.wav")


def test_consumers_do_not_see_each_other(client, cfg, folder, wav_bytes):
    other = {"Authorization": "Bearer " + TokenStore(cfg.server.tokens_file).add("other")}
    r = call(client, "transcribe_file", file=str(folder / "note.wav"))
    assert "[unknown_job]" in error(client, "get_transcript", other, job_id=r["job_id"])
    up = call(client, "prepare_upload", path="a.wav")
    client.put(urlsplit(up["upload_url"]).path, content=wav_bytes)
    assert "[unknown_upload]" in error(client, "transcribe_file", other, file=up["file"])
    assert call(client, "transcribe_file", file=up["file"])["status"] == "done"


def test_long_recording_in_pieces_with_live_requests_between(client, folder, wav_bytes, calls, monkeypatch):
    subprocess.run([*tone(100, quiet_at=8), str(folder / "long.wav")], check=True)
    fake = engines.transcribe

    def slow(*a, **k):
        time.sleep(0.15)
        return fake(*a, **k)
    monkeypatch.setattr(engines, "transcribe", slow)
    calls.clear()
    r = call(client, "transcribe_file", file=str(folder / "long.wav"), wait_s=0)
    assert r["status"] in ("queued", "running") and "transcript" not in r
    live = client.post("/v1/audio/transcriptions", files={"file": ("a.wav", wav_bytes)}, data={"model": "whisper-1"})
    assert live.status_code == 200
    r = call(client, "get_transcript", job_id=r["job_id"], format="timestamps")
    sizes = [c[4] for c in calls]
    assert sizes.index(32000) < len(sizes) - 1                        # served before the file was finished
    pieces = [s for s in sizes if s != 32000]
    assert sum(pieces) == 100 * 16000 and max(pieces) <= 10 * 16000
    assert 8 <= pieces[0] / 16000 <= 8.4                            # cut inside the pause
    assert r["status"] == "done" and r["audio_seconds"] == 100
    assert r["transcript"].splitlines()[0].startswith("[00:00:00] hello") and "[00:00:08]" in r["transcript"]


def test_long_transcript_is_paged(client, folder, monkeypatch):
    monkeypatch.setattr(engines, "transcribe", lambda *a, **k: engines.Transcript(text="é" * 45_000, language="fr"))
    r = call(client, "transcribe_file", file=str(folder / "note.wav"))
    text = r["transcript"]
    while "next_offset" in r:
        r = call(client, "get_transcript", job_id=r["job_id"], offset=r["next_offset"])
        text += r["transcript"]
    assert text == "é" * 45_000 and r["total_chars"] == 45_000


def test_silence_is_not_sent_to_the_model(client, folder, calls):
    subprocess.run(["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i", "anullsrc=r=16000:cl=mono", "-t", "5",
                    str(folder / "silent.wav")], check=True)
    calls.clear()
    r = call(client, "transcribe_file", file=str(folder / "silent.wav"))
    assert r["status"] == "done" and r["transcript"] == "" and not calls


def test_too_long_and_expiry(client, cfg, folder):
    cfg.mcp.max_audio_minutes = 1 / 60
    assert "longer than" in error(client, "transcribe_file", file=str(folder / "note.wav"))
    cfg.mcp.max_audio_minutes, cfg.mcp.keep_minutes = 10, 0
    r = call(client, "transcribe_file", file=str(folder / "note.wav"))
    assert "[unknown_job]" in error(client, "get_transcript", job_id=r["job_id"])


def test_disabled(cfg, token, fake_engines):
    cfg.mcp.enabled = False
    with TestClient(create_app(cfg), headers={"Authorization": f"Bearer {token}"}) as c:
        assert c.post("/mcp", json={}).status_code == 404
        assert c.get("/v1/models").status_code == 200


def test_speech_still_works_before_the_mcp_package_is_installed(cfg, token, fake_engines, monkeypatch):
    import sys
    monkeypatch.delitem(sys.modules, "voiceserver.mcp_server", raising=False)
    monkeypatch.delattr("voiceserver.mcp_server", raising=False)
    monkeypatch.setitem(sys.modules, "mcp.server.mcpserver", None)
    with TestClient(create_app(cfg), headers={"Authorization": f"Bearer {token}"}) as c:
        assert c.get("/v1/models").status_code == 200 and c.post("/mcp", json={}).status_code == 404


def test_m4a_with_its_index_at_the_end_decodes_fully(tmp_path):
    subprocess.run([*tone(60, "-c:a", "aac"), str(tmp_path / "memo.m4a")], check=True)
    assert abs(audio.decode((tmp_path / "memo.m4a").read_bytes()).size / 16000 - 60) < 0.2


def test_pieces_join_up_to_the_original(tmp_path):
    subprocess.run([*tone(70), str(tmp_path / "a.wav")], check=True)
    with open(tmp_path / "a.wav", "rb") as f:
        pieces = list(audio.iter_pieces(f, max_seconds=600))
    joined = np.concatenate([p for _, p in pieces])
    assert np.array_equal(joined, audio.decode((tmp_path / "a.wav").read_bytes()))
    assert [round(s * 16000) for s, _ in pieces] == [0, *np.cumsum([p.size for _, p in pieces])[:-1]]


def test_connect_claude_code(cfg, tmp_path, monkeypatch, capsys):
    log = tmp_path / "claude.log"
    fake = tmp_path / "bin" / "claude"
    fake.parent.mkdir()
    fake.write_text(f'#!/bin/sh\necho "$*" >> "{log}"\n[ "$2" = get ] && exit 1\nexit 0\n')
    fake.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake.parent}:{os.environ['PATH']}")
    args = ["--config", str(cfg.source[0]), "connect", "claude-code"]
    assert cli.main(args) == 0
    added = log.read_text().splitlines()[-1]
    assert "mcp add --scope user --transport http transcribe http://127.0.0.1:8100/mcp" in added
    token = added.rsplit(" ", 1)[1]
    assert TokenStore(cfg.server.tokens_file).consumer(token) == "claude-code"
    assert token not in capsys.readouterr().out
    assert cli.main(args) == 1 and "nothing was changed" in capsys.readouterr().err
    assert cli.main([*args, "--replace-token"]) == 0
    assert TokenStore(cfg.server.tokens_file).consumer(token) is None


def test_config_rejects_unsafe_folders(cfg):
    from voiceserver.config import load_config
    path = cfg.source[0]
    base = path.read_text()
    for bad in ('audio_dirs = ["/"]', 'audio_dirs = ["recordings"]', 'path_map = { "/" = "/tmp/x" }'):
        path.write_text(f"{base}\n[mcp]\n{bad}\n")
        with pytest.raises(ValueError):
            load_config(path)
    path.write_text(base + '\n[mcp]\naudio_dirs = ["~/Recordings"]\n')
    assert load_config(path).mcp.audio_dirs[0].is_absolute()
    assert json.dumps([str(d) for d in load_config(path).mcp.audio_dirs])
