#!/usr/bin/env bash
# Download the dependencies declared in moon.mod into .mooncakes/ and make
# them readable by the current moonc.
#
# `moon install` is not a dependency fetch any more: it installs a global
# binary and requires <SOURCE>. Dependencies are downloaded by the first
# command that resolves the package graph, so `moon check` is the probe.
#
# Published mooncakes such as mizchi/numbt and mizchi/blas still use the
# legacy moon.mod.json / moon.pkg.json, which moonc 0.10 rejects. A failed
# probe can reveal more of them, so migrate what has been fetched and retry.
# The loop follows scripts/moon_build_native.sh in pkdx.
#
# Run after `moon update` and before scripts/configure_native_link_flags.sh,
# which rewrites the vendored moon.pkg files this script migrates.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

list_legacy_manifests() {
  if [ ! -d .mooncakes ]; then
    return 0
  fi
  find .mooncakes \( -name moon.mod.json -o -name moon.pkg.json \) | sort
}

migrate_legacy_manifests() {
  local json dir dest
  while IFS= read -r json; do
    [ -n "$json" ] || continue
    dir="$(dirname "$json")"
    case "$json" in
      */moon.mod.json) dest="$dir/moon.mod" ;;
      */moon.pkg.json) dest="$dir/moon.pkg" ;;
      *) continue ;;
    esac
    if [ ! -f "$dest" ]; then
      echo "migrate_legacy_manifests: $json -> $dest"
      moon tool migrate-manifest --old "$json" --dest "$dest"
    fi
    rm -f "$json"
  done < <(list_legacy_manifests)
}

for round in 1 2 3 4 5 6 7 8 9 10; do
  migrate_legacy_manifests
  if moon check --target native; then
    echo "fetch_dependencies: dependencies ready (round $round)"
    exit 0
  fi
  if [ -z "$(list_legacy_manifests)" ]; then
    echo "fetch_dependencies: moon check failed and no legacy manifests remain" >&2
    exit 1
  fi
  echo "fetch_dependencies: retrying after manifest migration (round $round)"
done

echo "fetch_dependencies: gave up after 10 rounds" >&2
exit 1
