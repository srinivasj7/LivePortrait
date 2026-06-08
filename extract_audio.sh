#!/usr/bin/env bash
# Extract the embedded audio track from each source video into the `audio/`
# folder the trainer (src/dataset/train_dataset.py) expects, as a sibling of
# the `kp_sequences/` folder produced by process_data_HEAD.py.
#
#   <video_root>/<...>/<clip>.mp4
#   <processed_root>/<...>/kp_sequences/<clip>.pt   (already exists)
#   -> <processed_root>/<...>/audio/<clip>.m4a       (created here)
#
# Audio is stream-copied (-c:a copy) since MEAD videos are already AAC: fast,
# lossless. We iterate over the .pt files so every extracted .m4a is paired
# with an existing keypoint sequence.
#
# Usage: ./extract_audio.sh <video_root> <processed_root> [limit]
set -euo pipefail

VIDEO_ROOT="${1:?usage: extract_audio.sh <video_root> <processed_root> [limit]}"
PROCESSED_ROOT="${2:?usage: extract_audio.sh <video_root> <processed_root> [limit]}"
LIMIT="${3:-0}"   # 0 = no limit

ok=0; skip=0; noaudio=0; missing=0; n=0
while IFS= read -r pt; do
    n=$((n+1)); [ "$LIMIT" -gt 0 ] && [ "$n" -gt "$LIMIT" ] && break

    # processed/<rel>/kp_sequences/<clip>.pt  ->  rel + clip
    rel_dir="$(dirname "$(dirname "$pt")")"                         # .../<level>
    rel="${rel_dir#"$PROCESSED_ROOT"/}"                            # <angle>/<emotion>/<level>
    clip="$(basename "$pt" .pt)"

    src="$VIDEO_ROOT/$rel/$clip.mp4"
    out_dir="$rel_dir/audio"
    out="$out_dir/$clip.m4a"

    if [ ! -f "$src" ]; then missing=$((missing+1)); echo "MISSING src: $src"; continue; fi
    if [ -f "$out" ]; then skip=$((skip+1)); continue; fi
    # confirm an audio stream exists
    if ! ffprobe -v error -select_streams a -show_entries stream=codec_name -of csv=p=0 "$src" | grep -q .; then
        noaudio=$((noaudio+1)); echo "NO AUDIO: $src"; continue
    fi

    mkdir -p "$out_dir"
    ffmpeg -nostdin -v error -y -i "$src" -vn -c:a copy "$out"
    ok=$((ok+1))
    if [ $((ok % 200)) -eq 0 ]; then echo "extracted $ok ..."; fi
done < <(find "$PROCESSED_ROOT" -name '*.pt' ! -name 'statistic.pt' | sort)

echo "DONE: extracted=$ok skipped(existing)=$skip no-audio=$noaudio missing-src=$missing"
