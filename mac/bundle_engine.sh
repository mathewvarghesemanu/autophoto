#!/bin/bash
# Builds the self-contained engine that ships inside AutoPhoto.app:
#   ENGINE/python    relocatable CPython with autophoto and its locked dependencies
#   ENGINE/exiftool  ExifTool (runs on the Perl that comes with macOS)
# Usage: mac/bundle_engine.sh ENGINE_DIR
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
ENGINE="$1"
CACHE="$HERE/build/cache"
PY=3.12
EXIFTOOL_VERSION=13.68
EXIFTOOL_SHA256=5924f8d1c12f1ac2327eaa0fc59516506d3ae14fdaf5e691b025a0946c2453ef

rm -rf "$ENGINE"
mkdir -p "$ENGINE" "$CACHE"

# --- Python -------------------------------------------------------------------
uv python install "$PY" >/dev/null
PYTHON="$(uv python find --managed-python --no-project "$PY")"
PREFIX="$("$PYTHON" -I -c 'import sys; print(sys.base_prefix)')"
ditto "$PREFIX" "$ENGINE/python"
LIB="$ENGINE/python/lib/python$PY"
rm -rf "$ENGINE/python/include" "$ENGINE/python/share" "$LIB"/{test,idlelib,tkinter,turtledemo,ensurepip} \
       "$LIB"/site-packages "$ENGINE"/python/lib/{tcl,tk,itcl,thread,libtcl,libtk}* "$LIB"/lib-dynload/_tkinter*
mkdir -p "$LIB/site-packages"

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT
cd "$PROJECT"
uv export --quiet --locked --no-dev --extra neural --no-emit-project -o "$WORK/requirements.txt"
uv build --quiet --wheel -o "$WORK"
# Wheels for the oldest macOS the app supports, not for the one building it.
export MACOSX_DEPLOYMENT_TARGET=15.0
TARGET=(--python "$PYTHON" --python-platform aarch64-apple-darwin --target "$LIB/site-packages" --link-mode copy --quiet)
uv pip install "${TARGET[@]}" --only-binary :all: --require-hashes -r "$WORK/requirements.txt"
uv pip install "${TARGET[@]}" --no-deps "$WORK"/autophoto-*.whl

# Not needed at run time: headers, test programs, console scripts, build-machine paths.
rm -rf "$LIB"/site-packages/{bin,torch/include,torch/share}
# (importing torch needs torch_shm_manager)
find "$LIB/site-packages/torch/bin" -type f ! -name torch_shm_manager -delete
find "$LIB/site-packages" -name direct_url.json -delete
find "$ENGINE/python/bin" -type f ! -name "python$PY" -delete
find "$ENGINE/python/bin" -type l ! -name 'python*' -delete
rm -rf "$ENGINE/python/lib/pkgconfig"
find "$ENGINE" -type l ! -exec test -e {} \; -delete   # a dangling link invalidates the app's signature
grep -rlIF "$PREFIX" "$ENGINE/python" | while IFS= read -r f; do
  LC_ALL=C sed -i '' "s|$PREFIX|/install|g" "$f"
done || true

DYLIB="$ENGINE/python/lib/libpython$PY.dylib"
if [[ -f "$DYLIB" ]]; then
  install_name_tool -id "@rpath/libpython$PY.dylib" "$DYLIB" 2>/dev/null
  codesign --force --sign - "$DYLIB" 2>/dev/null
fi

# --- ExifTool -----------------------------------------------------------------
TARBALL="$CACHE/Image-ExifTool-$EXIFTOOL_VERSION.tar.gz"
check() { echo "$EXIFTOOL_SHA256  $TARBALL" | shasum -a 256 -c - >/dev/null 2>&1; }
if ! check; then
  curl -fsSL --retry 3 -o "$TARBALL" \
    "https://downloads.sourceforge.net/project/exiftool/Image-ExifTool-$EXIFTOOL_VERSION.tar.gz"
  check || { echo "ExifTool download does not match its SHA-256" >&2; exit 1; }
fi
tar xzf "$TARBALL" -C "$WORK"
mkdir -p "$ENGINE/exiftool"
cp -R "$WORK/Image-ExifTool-$EXIFTOOL_VERSION"/{exiftool,lib,README} "$ENGINE/exiftool/"
# The system Perl, whatever is first on PATH.
sed -i '' '1s|^#!.*|#!/usr/bin/perl|' "$ENGINE/exiftool/exiftool"
chmod 755 "$ENGINE/exiftool/exiftool"

# Compile once here: the signed app must never be written to. Hash-based files stay valid
# when unzipping changes modification times.
find "$ENGINE/python" -name __pycache__ -type d -prune -exec rm -rf {} +
"$ENGINE/python/bin/python$PY" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash \
  -s "$ENGINE" "$LIB" >/dev/null || true   # a few packages ship deliberately invalid test sources
"$ENGINE/python/bin/python$PY" -I -B -c 'import autophoto.cli, torch, cv2, mediapipe, rawpy, PIL, watchdog, yaml'
echo "engine: $(du -sh "$ENGINE" | cut -f1)"
