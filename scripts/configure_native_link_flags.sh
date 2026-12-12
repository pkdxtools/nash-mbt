#!/usr/bin/env bash
# Rewrites the `cc-link-flags` (and on Windows, `stub-cc-flags`) entries in
# every moon.pkg that depends on BLAS so the platform-specific linker / header
# paths reach moon's native backend. MoonBit has no env var equivalent
# (MOON_CC_LINK_FLAGS does not exist; only MOON_CC / MOON_AR are read), so the
# in-place rewrite is currently the only mechanism available.
#
# Adapted from pkdxtools/pkdx for the standalone nash-mbt repo. The vendored
# mizchi/* packages only land after `moon update`, so this script runs after
# update and before each `moon build` / `moon test`.
set -euo pipefail

case "${RUNNER_OS:-$(uname -s)}" in
  Linux)
    FLAGS="-lopenblas -llapack -lm"
    STUB_CFLAGS=""
    ;;
  macOS | Darwin)
    FLAGS="-framework Accelerate"
    STUB_CFLAGS=""
    ;;
  Windows | MINGW* | MSYS* | CYGWIN*)
    # Windows x86_64 builds with MSVC (cl.exe / link.exe). moon 0.10 ignores a
    # non-cl MOON_CC here, and the MSYS2 MinGW headers break cl, so the static
    # OpenBLAS (BLAS + LAPACK) built by scripts/windows-blas is used instead.
    # cc-link-flags reach link.exe as written, so the .lib is passed by path.
    : "${NASHMBT_OPENBLAS_ROOT:?NASHMBT_OPENBLAS_ROOT must point at the vcpkg x64-windows-static OpenBLAS install (see scripts/windows-blas)}"
    if [ ! -f "$NASHMBT_OPENBLAS_ROOT/lib/openblas.lib" ]; then
      echo "configure_native_link_flags: $NASHMBT_OPENBLAS_ROOT/lib/openblas.lib not found" >&2
      exit 1
    fi
    FLAGS="$NASHMBT_OPENBLAS_ROOT/lib/openblas.lib"
    STUB_CFLAGS="-I$NASHMBT_OPENBLAS_ROOT/include -I$NASHMBT_OPENBLAS_ROOT/include/openblas"
    ;;
  *)
    echo "unsupported runner OS: ${RUNNER_OS:-$(uname -s)}" >&2
    exit 1
    ;;
esac

PKGS=(
  moon.pkg
  .mooncakes/mizchi/numbt/src/moon.pkg
  .mooncakes/mizchi/blas/src/moon.pkg
  .mooncakes/mizchi/blas/src/bench/moon.pkg
)

matched=0

for pkg in "${PKGS[@]}"; do
  if [ ! -f "$pkg" ]; then
    continue
  fi

  if ! grep -q '"cc-link-flags":' "$pkg"; then
    echo "configure_native_link_flags: $pkg has no cc-link-flags entry — layout changed?" >&2
    exit 1
  fi

  sed -i.bak "s|\"cc-link-flags\": \"[^\"]*\"|\"cc-link-flags\": \"$FLAGS\"|g" "$pkg"
  if ! grep -qF "\"cc-link-flags\": \"$FLAGS\"" "$pkg"; then
    echo "configure_native_link_flags: failed to rewrite cc-link-flags in $pkg" >&2
    exit 1
  fi

  if [ -n "$STUB_CFLAGS" ]; then
    if grep -q '"stub-cc-flags":' "$pkg"; then
      sed -i.bak "s|\"stub-cc-flags\": \"[^\"]*\"|\"stub-cc-flags\": \"$STUB_CFLAGS\"|g" "$pkg"
    else
      sed -i.bak "s|\"cc-link-flags\": \"$FLAGS\"|\"cc-link-flags\": \"$FLAGS\", \"stub-cc-flags\": \"$STUB_CFLAGS\"|g" "$pkg"
    fi
    if ! grep -qF "\"stub-cc-flags\": \"$STUB_CFLAGS\"" "$pkg"; then
      echo "configure_native_link_flags: failed to set stub-cc-flags in $pkg" >&2
      exit 1
    fi
  else
    sed -i.bak 's|, "stub-cc-flags": "[^"]*"||g' "$pkg"
    sed -i.bak 's|"stub-cc-flags": "[^"]*", ||g' "$pkg"
  fi

  rm -f "$pkg.bak"
  matched=$((matched + 1))
done

if [ "$matched" -eq 0 ]; then
  echo "configure_native_link_flags: no moon.pkg was rewritten — run \`moon update\` first?" >&2
  exit 1
fi

echo "configure_native_link_flags: rewrote $matched moon.pkg file(s)"
echo "  cc-link-flags: $FLAGS"
if [ -n "$STUB_CFLAGS" ]; then
  echo "  stub-cc-flags: $STUB_CFLAGS"
fi
