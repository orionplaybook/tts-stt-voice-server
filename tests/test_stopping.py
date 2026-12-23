"""Stopping `voicectl models add` while it downloads, in a process of its own, with a fake Hugging Face."""

import json
import os
import signal
import subprocess
import sys

import pytest

PROGRAM = """
import sys, time, types
from pathlib import Path
import huggingface_hub
info = types.SimpleNamespace(pipeline_tag="text-to-speech", tags=["license:mit"], siblings=[])
huggingface_hub.HfApi = lambda *a, **k: types.SimpleNamespace(model_info=lambda *a, **k: info)
from voiceserver import cli, modellock
base = Path(sys.argv[1])
modellock.LOCK_PATH, modellock.REGISTRY = base / "models.lock.json", base / "downloaded.json"
def sync(cfg, **kw):
    print("DOWNLOADING", file=sys.stderr, flush=True)
    time.sleep(30)
modellock.sync = sync
sys.exit(cli.main(["models", "add", "probe", "fake/new-tts", "--config", str(base / "config.toml"), *sys.argv[2:]]))
"""


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGKILL])
@pytest.mark.parametrize("before", [None, "[mcp]\npause_s = 3\n"])
def test_a_stopped_add_leaves_nothing(cfg, tmp_path, sig, before):
    local, lock = tmp_path / "config.local.toml", tmp_path / "models.lock.json"
    lock.write_text('{"repos": {}}')
    if before:
        local.write_text(before)
    env = os.environ | {"HOME": str(tmp_path), "HF_HOME": str(tmp_path / "hf")}
    p = subprocess.Popen([sys.executable, "-c", PROGRAM, str(tmp_path), "--json"], env=env, text=True,
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    while "DOWNLOADING" not in (line := p.stderr.readline()):
        assert line, "ended before the download"
    p.send_signal(sig)
    out, _ = p.communicate(timeout=10)
    if sig != signal.SIGKILL:
        assert p.returncode == 1 and json.loads(out)["error"]["code"] == "interrupted"
    assert (local.read_text() if local.exists() else None) == before and lock.read_text() == '{"repos": {}}'
