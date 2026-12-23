#!/bin/bash
# Make a recording of two people talking, to try file transcription with speaker labels.
#
#   scripts/make-conversation.sh OUT.m4a [SCRIPT.txt]
#
# OUT may end in .m4a, .mp3, .wav or .ogg. SCRIPT.txt holds one turn per line, "voice: what they
# say" (voices: GET /v1/audio/voices); without it, a short built-in conversation is used. The
# service must be running: the speech comes from it.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"

[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n '2,8s/^# \{0,1\}//p' "$0" >&2; exit 2; }
out="$1"
[ ! -e "$out" ] || { echo "$out already exists; choose another name or remove it first" >&2; exit 1; }
[ -d "$(dirname "$out")" ] || { echo "no such folder: $(dirname "$out")" >&2; exit 1; }
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

if [ $# -eq 2 ]; then
  cat "$2" > "$work/script.txt"
else
  cat > "$work/script.txt" <<'TEXT'
af_heart: Good morning. Thanks for making time. Shall we start with the launch date?
am_michael: Sure. We planned for the tenth of March, but the supplier is running a week late.
af_heart: That is annoying. Can we still make the trade fair on the twentieth?
am_michael: Yes, if we approve the packaging by Friday. That is the one thing holding us up.
af_heart: Okay. I will look at it tonight and send you my comments tomorrow morning.
am_michael: Perfect. The other topic is the budget. We are about four thousand over.
af_heart: Why is that?
am_michael: Mostly shipping. Prices went up in January, and we ordered late.
af_heart: Then let us drop the second photo shoot. We have enough pictures for the website.
am_michael: Agreed. I will cancel it today and update the plan.
af_heart: Great. Let us talk again on Monday at nine.
am_michael: Monday at nine works for me. Have a good weekend.
TEXT
fi

ffmpeg -loglevel error -f lavfi -i anullsrc=r=24000:cl=mono -t 0.4 -c:a pcm_s16le "$work/pause.wav"
n=0
while IFS= read -r line || [ -n "$line" ]; do
  [ -n "${line//[[:space:]]/}" ] || continue
  case "$line" in *:*) ;; *) echo "not 'voice: text': $line" >&2; exit 1 ;; esac
  voice="$(echo "${line%%:*}" | xargs)"
  n=$((n + 1))
  turn="$work/$(printf %03d "$n")"
  "$root/voicectl" say "${line#*:}" --voice "$voice" -o "$turn-raw.wav" < /dev/null > "$work/log" 2>&1 \
    || { cat "$work/log" >&2; exit 1; }
  ffmpeg -nostdin -loglevel error -i "$turn-raw.wav" -ar 24000 -ac 1 -c:a pcm_s16le "$turn.wav"
  printf "file '%s'\nfile '%s'\n" "$turn.wav" "$work/pause.wav" >> "$work/list.txt"
  echo "  $voice:${line#*:}"
done < "$work/script.txt"
[ "$n" -gt 0 ] || { echo "the script has no lines" >&2; exit 1; }

ffmpeg -nostdin -loglevel error -f concat -safe 0 -i "$work/list.txt" "$out"
echo "wrote $out ($n turns)"
