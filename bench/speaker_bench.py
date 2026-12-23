"""Speaker labels: how often the right voice gets the words, and how often one voice is split in two.

    python bench/speaker_bench.py            # about a minute

Conversations are Kokoro voices taking turns on known lines, so who speaks when is certain; they go
through the same code as file transcriptions. Single voices are the FLEURS clips of fetch_data.py.
Results: bench/results/speakers-<date>.json."""

import datetime as dt
import itertools
import json
import logging
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from voiceserver import audio, engines, speakers
from voiceserver.config import load_config

BENCH = Path(__file__).parent
LINES = [
    "Good morning, shall we start with the budget?",
    "Yes, I have the numbers here. We spent about forty thousand last quarter.",
    "That is more than we planned. What happened?",
    "Mostly travel. We had three customer visits that were not in the plan.", "Okay.",
    "And the new laptops arrived a month early, so they were counted in this quarter.",
    "I see. Can we move the training to the spring then?",
    "I think so, but the trainer needs to know before Friday.",
    "Right, I will call them tomorrow morning and ask.",
    "Thank you. The last point is the office move. We still need a date.",
    "The landlord said the end of March works for them.",
    "Then let us plan for the last weekend of March.", "No.",
    "Why not? Is there a problem with the movers?",
    "Easter is that weekend, so nobody will be available.", "Good point. The first weekend of April, then."]
CASTS = [["af_heart", "am_michael"], ["af_heart", "af_bella"], ["am_michael", "am_adam"], ["bf_emma", "bm_george"],
         ["af_heart", "am_michael", "bf_emma"], ["af_nicole", "am_adam", "bf_emma", "bm_george"]]
RATE = engines.STT_RATE


def say(tts, voice, text):
    x = np.concatenate([c for c, _ in engines.synthesize(tts, "kokoro", text, voice=engines.VoiceSpec(speaker=voice))])
    x = np.interp(np.arange(0, x.size, 24000 / RATE), np.arange(x.size), x).astype(np.float32)
    loud = np.flatnonzero(np.abs(x) > 0.01)
    return x[loud[0]:loud[-1]]


def labelled(stt, stt_repo, model, samples):
    segments, rows, state, took = [], [], None, 0.0
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, samples, RATE)
        with open(f.name, "rb") as g:
            for at, pcm in audio.iter_pieces(g, max_seconds=3600):
                for s in engines.transcribe(stt, stt_repo, pcm, want_segments=True, want_words=True).segments:
                    words = [(a + at, b + at, c) for a, b, c in s.get("words", [])]
                    segments.append({**s, "start": s["start"] + at, "end": s["end"] + at, "words": words})
                t = time.perf_counter()
                row, state = engines.speaker_activity(model, state, pcm)
                took += time.perf_counter() - t
                rows.append(row)
    rows.append(engines.speaker_activity(model, state, np.empty(0, np.float32), final=True)[0])
    return speakers.label(segments, np.concatenate(rows)), took


def conversation(tts, stt, stt_repo, model, cast, gap):
    parts, turns, t = [], [], 0.0
    for i, line in enumerate(LINES):
        x = say(tts, cast[i % len(cast)], line)
        parts += [x, np.zeros(int(gap * RATE), np.float32)]
        turns.append((t, t + x.size / RATE, i % len(cast)))
        t += x.size / RATE + gap
    out, took = labelled(stt, stt_repo, model, np.concatenate(parts))
    names = sorted({s["speaker"] for s in out})
    count: dict = {}
    for s in out:
        overlap = [sum(max(0.0, min(b, s["end"]) - max(a, s["start"])) for a, b, k in turns if k == v)
                   for v in range(len(cast))]
        key = (int(np.argmax(overlap)), s["speaker"])
        count[key] = count.get(key, 0) + len(s["text"].split())
    padded = names + [None] * max(0, len(cast) - len(names))
    right = max(sum(count.get((i, n), 0) for i, n in enumerate(p)) for p in itertools.permutations(padded, len(cast)))
    return {"voices": cast, "pause_s": gap, "audio_s": round(t, 1), "speakers_found": len(names) or 1,
            "words_right": round(right / max(1, sum(count.values())), 3) if names else None,
            "speaker_model_s": round(took, 2)}


def main():
    logging.disable(logging.WARNING)
    cfg = load_config()
    stt_cfg, tts_cfg, sp = cfg.resolve(None, "stt"), cfg.resolve(None, "tts"), cfg.speaker_model
    tts, stt, model = engines.load_tts(tts_cfg.repo), engines.load_stt(stt_cfg.repo), engines.load_speakers(sp.repo)
    result = {"date": dt.date.today().isoformat(), "speaker_model": sp.repo, "stt": stt_cfg.repo, "conversations": []}
    for cast in CASTS:
        for gap in (0.3, 0.02):
            result["conversations"].append(conversation(tts, stt, stt_cfg.repo, model, cast, gap))
            print(result["conversations"][-1], flush=True)
    clips = sorted((BENCH / "data").glob("??/utt/*.wav"))
    split = 0
    for c in clips:
        rows = [engines.speaker_activity(model, None, audio.decode(c.read_bytes()), final=True)[0]]
        split += len(speakers._voices(np.concatenate(rows))) > 1
    result["single_voice_clips"] = {"clips": len(clips), "split_into_several": split}
    print(result["single_voice_clips"])
    (BENCH / "results" / f"speakers-{result['date']}.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
