#!/bin/bash
# Builds AutoPhoto.app from the Swift package and installs it into ~/Applications.
# The app is self-contained except for RawTherapee: it includes Python, autophoto with
# its dependencies, and ExifTool.
# Usage: mac/build.sh [--no-install] [--dev] [--zip]
#   --dev  leave the engine out and run this project's .venv instead (fast, small)
#   --zip  also write dist/AutoPhoto-VERSION-macos-arm64.zip
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
PROJECT="$(cd "$HERE/.." && pwd)"
BUILD="$HERE/build"
APP="$BUILD/AutoPhoto.app"
INSTALL=1; DEV=0; ZIP=0
for arg in "$@"; do
  case "$arg" in
    --no-install) INSTALL=0 ;;
    --dev) DEV=1 ;;
    --zip) ZIP=1 ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done

cd "$HERE/AutoPhoto"
swift build -c release
BIN="$(swift build -c release --show-bin-path)/AutoPhoto"

rm -rf "$APP"
mkdir -p "$APP/Contents/MacOS" "$APP/Contents/Resources"
cp "$BIN" "$APP/Contents/MacOS/AutoPhoto"
strip -S -x "$APP/Contents/MacOS/AutoPhoto"   # no local build paths in the binary

# Icon
ICONSET="$BUILD/AppIcon.iconset"
rm -rf "$ICONSET"; mkdir -p "$ICONSET"
swift "$HERE/make_icon.swift" "$BUILD/icon_1024.png"
for s in 16 32 128 256 512; do
  sips -z $s $s "$BUILD/icon_1024.png" --out "$ICONSET/icon_${s}x${s}.png" >/dev/null
  sips -z $((s*2)) $((s*2)) "$BUILD/icon_1024.png" --out "$ICONSET/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$ICONSET" -o "$APP/Contents/Resources/AppIcon.icns"

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' "$PROJECT/pyproject.toml")"
PROJECT_KEY=""
if [[ $DEV == 1 ]]; then
  PROJECT_KEY="<key>AutoPhotoProjectPath</key><string>${PROJECT}</string>"
else
  "$HERE/bundle_engine.sh" "$APP/Contents/Resources/engine"
fi
cp "$PROJECT/LICENSE" "$APP/Contents/Resources/LICENSE"
cat > "$APP/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleName</key><string>AutoPhoto</string>
  <key>CFBundleDisplayName</key><string>AutoPhoto</string>
  <key>CFBundleIdentifier</key><string>local.autophoto.app</string>
  <key>CFBundleExecutable</key><string>AutoPhoto</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundleVersion</key><string>${VERSION}</string>
  <key>LSMinimumSystemVersion</key><string>15.0</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.photography</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSDesktopFolderUsageDescription</key><string>AutoPhoto reads your camera folder and writes developed photos to the folders you choose.</string>
  <key>NSDocumentsFolderUsageDescription</key><string>AutoPhoto reads your camera folder and writes developed photos to the folders you choose.</string>
  <key>NSRemovableVolumesUsageDescription</key><string>AutoPhoto reads photos from your camera's memory card.</string>
  ${PROJECT_KEY}
</dict>
</plist>
PLIST

codesign --force --sign - "$APP"
codesign --verify --strict "$APP"
echo "built $APP"

if [[ $ZIP == 1 ]]; then
  mkdir -p "$PROJECT/dist"
  OUT="$PROJECT/dist/AutoPhoto-${VERSION}-macos-arm64.zip"
  rm -f "$OUT"
  ditto -c -k --keepParent "$APP" "$OUT"
  echo "packed $OUT"
fi

if [[ $INSTALL == 1 ]]; then
  mkdir -p "$HOME/Applications"
  rm -rf "$HOME/Applications/AutoPhoto.app"
  cp -R "$APP" "$HOME/Applications/"
  echo "installed $HOME/Applications/AutoPhoto.app"
fi
