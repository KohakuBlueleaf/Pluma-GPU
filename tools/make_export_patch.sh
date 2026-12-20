#!/bin/bash
# make_export_patch.sh: writes reference/export.patch as the difference of reference/cpp from the pinned commit of the BOLT repository (read only).
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d "$root/out/export_patch.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$work/a/reference"
git -C "${BOLT_REPO:?set BOLT_REPO to the CPU program's repository}" archive "$(cat "$root/reference/COMMIT")" cpp | tar -x -C "$work/a/reference"
mkdir -p "$work/b/reference"
cp -r "$root/reference/cpp" "$work/b/reference/cpp"
cd "$work"
git diff --no-index --no-color a b | sed -e 's# a/a/# a/#g; s# b/b/# b/#g; s#^--- a/a/#--- a/#; s#^+++ b/b/#+++ b/#' > "$root/reference/export.patch" || true
wc -l "$root/reference/export.patch"
