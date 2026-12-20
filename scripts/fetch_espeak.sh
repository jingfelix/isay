#!/bin/sh
# Fetch the espeak-ng sources used for English phonemes. They are GPL-3.0, so
# they are downloaded at build time (pinned and checksummed), not committed.
set -eu
REVISION=ed530aa113046142eb5115cf2fc9157854d0ffe1
SHA256=e4e262cbe34f7fe21f91f1ba3397f2728e1f30eafbae7853f2b753a9ed13f0dd
ROOT=$(cd "$(dirname "$0")/.." && pwd)
DEST="$ROOT/Sources/CEspeak/vendor"
[ "$(cat "$DEST/REVISION" 2>/dev/null || true)" = "$REVISION" ] && exit 0

WORK=$(mktemp -d "${TMPDIR:-/tmp}/isay-espeak.XXXXXX")
trap 'rm -rf "$WORK"' EXIT
echo "Downloading espeak-ng ${REVISION}..."
curl -fsSL --retry 3 -o "$WORK/espeak.zip" "https://github.com/csukuangfj/espeak-ng/archive/$REVISION.zip"
echo "$SHA256  $WORK/espeak.zip" | shasum -a 256 -c - >/dev/null
unzip -q "$WORK/espeak.zip" -d "$WORK"
SRC="$WORK/espeak-ng-$REVISION"

rm -rf "$DEST"
mkdir -p "$DEST/espeak" "$DEST/ucd"
cp "$SRC"/src/libespeak-ng/*.h "$DEST/espeak/"
for name in common mnemonics error ieee80 compiledata compiledict dictionary encoding \
    intonation langopts numbers phoneme phonemelist readclause setlengths soundicon \
    spect ssml synthdata synthesize tr_languages translate translateword voices wavegen \
    speech espeak_api; do
    cp "$SRC/src/libespeak-ng/$name.c" "$DEST/espeak/"
done
cp "$SRC"/src/ucd-tools/src/*.c "$DEST/ucd/"
cp -R "$SRC/src/ucd-tools/src/include" "$DEST/ucd-include"
cp -R "$SRC/src/include" "$DEST/include"
cp "$SRC/COPYING" "$DEST/COPYING"
echo "$REVISION" > "$DEST/REVISION"
