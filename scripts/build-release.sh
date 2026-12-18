#!/usr/bin/env bash
# The Windows release (dist/vodka-win64.zip and VILauncher-ready dist/vodka-amd-win64.zip) built on Linux
# Needs cargo-xwin, dxc (directx-shader-compiler), pnpm (or corepack, unless --vilauncher), and python3
#
# Usage: scripts/build-release.sh [--target-dir DIR] [--skip-build] [--allow-dirty] [--vilauncher] [--portable] [--fast]
#   --target-dir DIR  Cargo output directory (default CARGO_TARGET_DIR, then target/);
#                     the launcher is built into DIR/launcher
#   --skip-build      package existing builds of this commit made by this script
#   --allow-dirty     package a checkout with uncommitted changes (test builds only)
#   --vilauncher      only build and package dist/vodka-amd-win64.zip (single exe, no Tauri launcher)
#   --portable        build for portable x86-64-v3 instead of auto-detecting the host CPU
#   --fast            use thin LTO and 16 codegen units for much faster local builds (still builds both zips)
set -euo pipefail

usage() { sed -n '5,12p' "$0" | sed 's/^# \{0,1\}//'; }
fail() {
    printf 'error: %s\n' "$*" >&2
    exit 1
}

targetDir="${CARGO_TARGET_DIR:-}"
skipBuild=false
allowDirty=false
viLauncherOnly=false
portable=false
fast=false
while [ $# -gt 0 ]; do
    case "$1" in
        --target-dir) targetDir="${2:?--target-dir needs a directory}"; shift 2 ;;
        --skip-build) skipBuild=true; shift ;;
        --allow-dirty) allowDirty=true; shift ;;
        --vilauncher) viLauncherOnly=true; shift ;;
        --portable) portable=true; shift ;;
        --fast) fast=true; shift ;;
        -h | --help) usage; exit 0 ;;
        *) usage >&2; fail "unknown option '$1'" ;;
    esac
done

repository="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
targetDir="$(realpath -m "${targetDir:-$repository/target}")"
launcherTargetDir="$targetDir/launcher"
triple=x86_64-pc-windows-msvc
launcherDir="$repository/launcher"

commit="$(git -C "$repository" rev-parse HEAD)"
[[ "$commit" =~ ^[0-9a-f]{40}$ ]] || fail 'could not read the checkout commit'
dirty="$(git -C "$repository" status --porcelain --untracked-files=no)"
if [ -n "$dirty" ] && ! $allowDirty; then
    fail "the checkout has uncommitted changes:"$'\n'"$dirty"$'\n'"Commit them or pass --allow-dirty."
fi

# one version everywhere: the launcher reads its own to offer updates
jsonVersion() { python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["version"])' "$1"; }
version="$(sed -nE 's/^version[[:space:]]*=[[:space:]]*"([^"]+)".*/\1/p' "$launcherDir/src-tauri/Cargo.toml" | head -1)"
tauriVersion="$(jsonVersion "$launcherDir/src-tauri/tauri.conf.json")"
packageVersion="$(jsonVersion "$launcherDir/package.json")"
changelogVersion="$(sed -nE 's/^## ([0-9]+\.[0-9]+\.[0-9]+).*/\1/p' "$repository/CHANGELOG.md" | head -1)"
if [ -z "$version" ] || [ "$tauriVersion" != "$version" ] || [ "$packageVersion" != "$version" ] ||
    [ "$changelogVersion" != "$version" ]; then
    fail "versions disagree: launcher/src-tauri/Cargo.toml=$version, launcher/src-tauri/tauri.conf.json=$tauriVersion," \
        "launcher/package.json=$packageVersion, CHANGELOG.md=$changelogVersion"
fi

# build IDs (VODKA-BUILD-ID:<commit12>-<yyyyMMddHHmmss>;) in a file's bytes, or stdin's
buildIds() { { grep -aoE 'VODKA-BUILD-ID:[0-9a-f]{12}-[0-9]{14};' "${1:--}" || true; } | sed 's/^VODKA-BUILD-ID://; s/;$//' | sort -u; }
assertBuildId() {
    local name="$1" ids="$2" expected="$3"
    [ "$ids" = "$expected" ] ||
        fail "$name has build ID ${ids:-none (a build made outside this script)}, expected $expected. Refusing to package a stale or foreign build."
}

if [ "${PGO_GEN:-0}" = "1" ]; then
    vodkaTargetDir="$targetDir/pgo-gen"
elif $fast; then
    vodkaTargetDir="$targetDir/fast"
else
    vodkaTargetDir="$targetDir"
fi
executable="$vodkaTargetDir/$triple/release/vodka.exe"
launcherExecutable="$launcherTargetDir/$triple/release/larp-launcher.exe"

launcherLog=""
launcherPid=""
stage=""
backup=""
release=""
cleanup() {
    if [ -n "$launcherPid" ] && kill -0 "$launcherPid" 2>/dev/null; then
        pkill -P "$launcherPid" 2>/dev/null || true
        kill "$launcherPid" 2>/dev/null || true
        wait "$launcherPid" 2>/dev/null || true
    fi
    if [ -n "$launcherLog" ] && [ -f "$launcherLog" ]; then
        rm -f -- "$launcherLog"
    fi
    if [ -n "$backup" ] && [ -d "$backup" ] && [ ! -e "$release" ]; then
        printf 'warning: the previous release folder is still at %s\n' "$backup" >&2
    elif [ -n "$stage" ] && [ -d "$stage" ]; then
        rm -rf -- "$stage"
    fi
}
trap cleanup EXIT

if $skipBuild; then
    requiredBins=("$executable")
    $viLauncherOnly || requiredBins+=("$launcherExecutable")
    for path in "${requiredBins[@]}"; do
        [ -f "$path" ] || fail "release executable missing at '$path'. Run the script without --skip-build first."
    done
    buildId="$(buildIds "$executable")"
    if [ "$(wc -l <<<"$buildId")" -ne 1 ] || [[ "$buildId" != "${commit:0:12}-"* ]]; then
        fail "'$executable' was not built by this script from commit ${commit:0:12}. Run without --skip-build."
    fi
else
    buildId="${commit:0:12}-$(date -u +%Y%m%d%H%M%S)"
    dxc="${DXC:-$(command -v dxc || true)}"
    [ -n "$dxc" ] || fail 'dxc not found: install directx-shader-compiler or name the compiler in DXC'
    "$dxc" -help >/dev/null 2>&1 || fail "dxc failed to start at '$dxc'"
    command -v cargo-xwin >/dev/null || fail 'cargo-xwin not found: install it (cargo install --locked cargo-xwin)'
    if ! $viLauncherOnly; then
        # checked before the long fat-LTO build rather than after it (#128)
        if command -v pnpm >/dev/null; then
            pnpm=(pnpm)
        elif command -v corepack >/dev/null; then
            pnpm=(corepack pnpm)
        else
            fail "pnpm not found on PATH, and corepack is unavailable. Install pnpm or run 'corepack enable'."
        fi
        "${pnpm[@]}" --version >/dev/null || fail "pnpm failed to start ('${pnpm[*]} --version')"
    fi
    # opus includes <Intsafe.h>, the SDK ships intsafe.h, and Linux is case sensitive
    caseShims="$targetDir/xwin-case-shims"
    mkdir -p "$caseShims"
    if [ ! -f "$caseShims/Intsafe.h" ] || [ "$(cat "$caseShims/Intsafe.h")" != '#include <intsafe.h>' ]; then
        printf '#include <intsafe.h>\n' >"$caseShims/Intsafe.h"
    fi
    # Target CPU microarchitecture: auto-detect host CPU by default (e.g. znver3),
    # or use portable x86-64-v3 when --portable is passed (or fallback if undetected).
    detectHostCpu() {
        local detected=""
        if command -v clang >/dev/null 2>&1; then
            detected="$(clang -march=native -E -v - </dev/null 2>&1 | sed -nE 's/.*-target-cpu ([^ ]+).*/\1/p' | head -n 1 || true)"
        fi
        printf '%s\n' "${detected:-x86-64-v3}"
    }
    if $portable; then
        targetCpu="x86-64-v3"
    elif [ -n "${TARGET_CPU:-}" ] && [ "$TARGET_CPU" != "auto" ]; then
        targetCpu="$TARGET_CPU"
    else
        targetCpu="$(detectHostCpu)"
    fi

    # clang-cl wants the target feature for intrinsics MSVC allows anywhere; x86-64-v3 is required anyway
    # (CL, not _CL_: clang-cl appends _CL_ after cc-rs's "--")
    export CL="/imsvc$caseShims /clang:-march=$targetCpu${CL:+ $CL}"

    # vodka.exe: fat LTO and one codegen unit by default, or thin LTO / 16 CGUs with --fast
    if $fast; then
        ltoMode="thin"
        codegenUnits="16"
    else
        ltoMode="fat"
        codegenUnits="1"
    fi

    # Optional LLVM PGO (set PGO_GEN=1 for a training build, or drop/merge profiles under pgo/).
    # Normal zero-flag builds auto-merge pgo/raw/*.profraw into pgo/vodka.profdata and auto-enable
    # -C profile-use whenever profile data is present (set PGO_USE=0 to disable).
    pgoDir="$repository/pgo"
    pgoRawDir="${PGO_RAW_DIR:-$pgoDir/raw}"
    pgoData="${PGO_USE:-$pgoDir/vodka.profdata}"
    rustFlags="-C target-cpu=$targetCpu"
    pgoMode="off"
    pgoEnv=()

    findLlvmProfdata() {
        local sysroot tool
        sysroot="$(cd "$repository" && rustc --print sysroot)"
        tool="$(find "$sysroot/lib/rustlib" -maxdepth 3 -name llvm-profdata -type f -executable 2>/dev/null | head -n 1 || true)"
        if [ -n "$tool" ]; then
            printf '%s\n' "$tool"
        elif command -v llvm-profdata >/dev/null 2>&1; then
            command -v llvm-profdata
        fi
    }

    if [ "${PGO_GEN:-0}" = "1" ]; then
        mkdir -p "$pgoRawDir"
        if [ "${PGO_KEEP_RAW:-0}" != "1" ]; then
            rm -f -- "$pgoRawDir"/*.profraw
        fi
        pgoRawWin="Z:${pgoRawDir//\//\\}"
        rustFlags="$rustFlags -C profile-generate=$pgoRawWin --cfg vodka_pgo_gen"
        pgoEnv=(VODKA_PGO_RAW_WIN_DIR="$pgoRawWin")
        pgoMode="generate ($pgoRawDir)"
    elif $fast && [ -z "${PGO_USE:-}" ]; then
        # --fast uses thin LTO / 16 CGUs whose crate metadata hashes do not match
        # the default cgu=1 fat-LTO PGO profile; skip auto-use to avoid 30k+ miss warnings.
        pgoMode="off (skipped for --fast)"
    elif [ "$pgoData" != "0" ] && [ "$pgoData" != "off" ] && [ "$pgoData" != "none" ]; then
        shopt -s nullglob
        rawProfiles=("$pgoRawDir"/*.profraw)
        shopt -u nullglob
        if [ ${#rawProfiles[@]} -gt 0 ] && [ "$pgoData" = "$pgoDir/vodka.profdata" ]; then
            needsMerge=false
            if [ ! -f "$pgoData" ]; then
                needsMerge=true
            else
                for raw in "${rawProfiles[@]}"; do
                    if [ "$raw" -nt "$pgoData" ]; then
                        needsMerge=true
                        break
                    fi
                done
            fi
            if $needsMerge; then
                llvmProfdata="$(findLlvmProfdata)"
                [ -n "$llvmProfdata" ] || fail "found ${#rawProfiles[@]} PGO .profraw file(s) in '$pgoRawDir' but llvm-profdata was not found (run: rustup component add llvm-tools)"
                mkdir -p "$pgoDir"
                printf 'Merging %d PGO profile(s) into %s...\n' "${#rawProfiles[@]}" "$pgoData"
                "$llvmProfdata" merge -o "$pgoData" "${rawProfiles[@]}"
                # Cargo does not hash `-C profile-use` file contents; clean workspace
                # crates so they recompile against the newly merged profdata.
                printf 'Cleaning cached workspace crates so Cargo rebuilds with fresh PGO data...\n'
                CARGO_TARGET_DIR="$vodkaTargetDir" cargo clean --release --target "$triple" \
                    -p larp -p larp-gpu -p larp-recomp -p larp-shader 2>/dev/null || true
            fi
        fi
        if [ -f "$pgoData" ]; then
            rustFlags="$rustFlags -C profile-use=$pgoData -C llvm-args=-pgo-warn-missing-function"
            pgoMode="use ($pgoData)"
        elif [ -n "${PGO_USE:-}" ]; then
            fail "PGO_USE profile not found at '$pgoData'"
        fi
    fi

    printf 'Building vodka.exe with target-cpu=%s, lto=%s, cgu=%s, pgo=%s\n' \
        "$targetCpu" "$ltoMode" "$codegenUnits" "$pgoMode"
    if [ "${PGO_GEN:-0}" = "1" ]; then
        printf 'NOTE: Instrumented PGO training build. Play in-game (~30-60s), exit cleanly, then re-run %s without PGO_GEN to auto-merge and build the final PGO+Fat-LTO release.\n' "$0"
    fi

    # Build vodka-launcher.exe concurrently with vodka.exe so its ~20s pnpm+tauri
    # work runs on otherwise-idle cores during vodka.exe's fat LTO step.
    if ! $viLauncherOnly; then
        launcherLog="$(mktemp)"
        (
            set -euo pipefail
            # pnpm 12 stops on esbuild's install script, which vite does not need: left unrun
            # --ignore-scripts also stops pnpm 12 from adding an allowBuilds placeholder to pnpm-workspace.yaml
            lockStamp="$launcherDir/node_modules/.vodka-lock.sha256"
            lockHash="$(sha256sum "$launcherDir/pnpm-lock.yaml" | awk '{print $1}')"
            if [ ! -d "$launcherDir/node_modules" ] || [ ! -f "$lockStamp" ] || [ "$(cat "$lockStamp" 2>/dev/null || true)" != "$lockHash" ]; then
                (cd "$launcherDir" && "${pnpm[@]}" install --frozen-lockfile --config.strict-dep-builds=false --ignore-scripts)
                printf '%s\n' "$lockHash" >"$lockStamp"
            fi
            (cd "$launcherDir" && "${pnpm[@]}" build)
            (cd "$launcherDir/src-tauri" && env -u RUSTFLAGS -u CARGO_ENCODED_RUSTFLAGS CARGO_TARGET_DIR="$launcherTargetDir" \
                VODKA_BUILD_ID="$buildId" cargo xwin build --release --locked --target "$triple")
        ) >"$launcherLog" 2>&1 &
        launcherPid=$!
    fi

    vodkaStatus=0
    (cd "$repository" && env -u CARGO_ENCODED_RUSTFLAGS "${pgoEnv[@]}" DXC="$dxc" RUSTFLAGS="$rustFlags" \
        CARGO_TARGET_DIR="$vodkaTargetDir" CARGO_PROFILE_RELEASE_LTO="$ltoMode" CARGO_PROFILE_RELEASE_CODEGEN_UNITS="$codegenUnits" \
        VODKA_BUILD_ID="$buildId" cargo xwin build --release --locked -p larp --target "$triple") || vodkaStatus=$?

    if [ "$vodkaStatus" -ne 0 ]; then
        exit "$vodkaStatus"
    fi

    if [ -n "$launcherPid" ]; then
        launcherStatus=0
        wait "$launcherPid" || launcherStatus=$?
        launcherPid=""
        if [ "$launcherStatus" -ne 0 ]; then
            cat "$launcherLog" >&2
            fail "vodka-launcher.exe build failed (exit $launcherStatus)"
        fi
        rm -f -- "$launcherLog"
        launcherLog=""
    fi
fi

assertBuildId vodka.exe "$(buildIds "$executable")" "$buildId"
$viLauncherOnly || assertBuildId vodka-launcher.exe "$(buildIds "$launcherExecutable")" "$buildId"

# build.rs writes shader output below the checkout, whatever the target directory
shaderSource="$repository/shaders/replace"
shaderOutput="$repository/target/shader-replace"
# RETIRED replacements (crates/larp-gpu/src/shader_replace.rs) stay out of clean installs (#227)
retired="$(sed -n '/const RETIRED: &\[&str\] = &\[/,/\];/p' "$repository/crates/larp-gpu/src/shader_replace.rs" |
    grep -oE '"[0-9a-f]{16}\.(compute|pixel|vertex|mesh)"' | tr -d '"' || true)"
latestInclude="$(find "$repository/shaders" -type f \( -name '*.hlsli' -o -name '*.h' \) -printf '%T@ %p\n' |
    sort -n | tail -1 | cut -d' ' -f2-)"
shaderFiles=()
hasHlsl=false
for source in "$shaderSource"/*.hlsl "$shaderSource"/*.views "$shaderSource"/*.interface \
    "$shaderSource"/*.cbvs "$shaderSource"/*.srvs "$shaderSource"/*.tsrvs "$shaderSource"/*.tuavs; do
    [ -f "$source" ] || continue
    file="${source##*/}"
    stem="${file%.*}"
    extension="${file##*.}"
    if grep -qxF "${stem,,}" <<<"$retired"; then
        continue
    fi
    if [ "$extension" = hlsl ]; then
        hasHlsl=true
        output="$shaderOutput/$stem.dxil"
        [ -f "$output" ] || fail "missing shader output '$output'"
        isStale=false
        if [ "$(stat -c %s "$output")" -lt 32 ] || [ "$output" -ot "$source" ]; then
            isStale=true
        elif [ -n "$latestInclude" ] && [ "$output" -ot "$latestInclude" ]; then
            isStale=true
        fi
        $isStale && fail "shader output '$output' is incomplete or stale. Rebuild before packaging."
    else
        output="$shaderOutput/$file"
        [ -f "$output" ] || fail "missing shader output '$output'"
        cmp -s "$output" "$source" || fail "shader metadata '$output' differs from its source. Rebuild before packaging."
    fi
    shaderFiles+=("$output")
done
$hasHlsl || fail 'no replacement shader sources found'
mapfile -t shaderFiles < <(printf '%s\n' "${shaderFiles[@]}" | sort)

package=vodka-win64
zipName="$package.zip"
viZipName="vodka-amd-win64.zip"
dist="$repository/dist"
release="$dist/$package"
mkdir -p "$dist"
stage="$(mktemp -d "$dist/.release-XXXXXXXX.part")"
payload="$stage/$package"
backup="$stage/previous"

rootFiles=(vodka.exe vodka-launcher.exe LICENSE README.md CHANGELOG.md)
declare -A subfolders=(
    [scripts]='^get-runtimes\.ps1$'
    [licenses]='^(D3D12MA-(LICENSE|NOTICES)|VI-Ultrawide-CREDITS)\.txt$'
    [shader-replace]='^[0-9a-f]{16}\.(compute|pixel|vertex|mesh)\.(dxil|views|interface|cbvs|srvs|tsrvs|tuavs)$'
)
copyNames=(LICENSE README.md CHANGELOG.md scripts/get-runtimes.ps1 licenses/D3D12MA-LICENSE.txt
    licenses/D3D12MA-NOTICES.txt licenses/VI-Ultrawide-CREDITS.txt)
copySources=(LICENSE README.md CHANGELOG.md scripts/get-runtimes.ps1 crates/larp-gpu/d3d12ma/LICENSE.txt
    crates/larp-gpu/d3d12ma/NOTICES.txt crates/larp-ultrawide/CREDITS.txt)

# cleanup trap registered above also cleans up $stage / warns about $backup

# a release folder where someone installed runtimes or copied personal data is in use
if [ -e "$release" ] || [ -L "$release" ]; then
    [ -d "$release" ] && [ ! -L "$release" ] || fail "expected a normal release folder at '$release'"
    for item in "$release"/* "$release"/.[!.]*; do
        [ -e "$item" ] || [ -L "$item" ] || continue
        name="${item##*/}"
        [ ! -L "$item" ] || fail "move '$item' out of the release folder before rebuilding"
        if [ -d "$item" ] && [ -n "${subfolders[$name]:-}" ]; then
            for file in "$item"/* "$item"/.[!.]*; do
                [ -e "$file" ] || [ -L "$file" ] || continue
                if [ -d "$file" ] || [ -L "$file" ] || ! [[ "${file##*/}" =~ ${subfolders[$name]} ]]; then
                    fail "move '$file' out of the release folder before rebuilding"
                fi
            done
        elif [ -d "$item" ] || ! printf '%s\n' "${rootFiles[@]}" | grep -qxF "$name"; then
            fail "move '$item' out of the release folder before rebuilding"
        fi
    done
fi

for folder in "${!subfolders[@]}"; do
    mkdir -p "$payload/$folder"
done
cp -- "$executable" "$payload/vodka.exe"
$viLauncherOnly || cp -- "$launcherExecutable" "$payload/vodka-launcher.exe"
for index in "${!copyNames[@]}"; do
    cp -- "$repository/${copySources[$index]}" "$payload/${copyNames[$index]}"
done
cp -- "${shaderFiles[@]}" "$payload/shader-replace/"

makeZip() {
    local archive="$1"
    shift
    if command -v zip >/dev/null; then
        (cd "$payload" && zip -q -X -D -9 "$archive" -- "$@")
    else
        python3 -c '
import os, sys, zipfile
root, archive_path, entries = sys.argv[1], sys.argv[2], sys.argv[3:]
with zipfile.ZipFile(archive_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
    for entry in entries:
        zf.write(os.path.join(root, entry), entry)
' "$payload" "$archive" "$@"
    fi
}

verifyZip() {
    local archive="$1" checkLauncher="$2"
    shift 2
    python3 - "$archive" "$checkLauncher" "$buildId" "$@" <<'PY'
import re, sys, zipfile

archive, check_launcher, expected = sys.argv[1], sys.argv[2] == "true", sys.argv[3]
entries = sys.argv[4:]
pattern = re.compile(rb"VODKA-BUILD-ID:([0-9a-f]{12}-[0-9]{14});")

with zipfile.ZipFile(archive) as zf:
    names = set(zf.namelist())
    missing = [e for e in entries if e not in names]
    if missing:
        print(f"error: the zip '{archive.rsplit('/', 1)[-1]}' is missing: {' '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    bins = ["vodka.exe"] + (["vodka-launcher.exe"] if check_launcher else [])
    for b in bins:
        ids = sorted({m.decode("ascii") for m in pattern.findall(zf.read(b))})
        got = "\n".join(ids)
        if got != expected:
            print(
                f"error: zipped {b} has build ID {got or 'none (a build made outside this script)'}, expected {expected}. Refusing to package a stale or foreign build.",
                file=sys.stderr,
            )
            sys.exit(1)
PY
}

shaderEntries=()
for shader in "${shaderFiles[@]}"; do
    shaderEntries+=("shader-replace/${shader##*/}")
done

# VILauncher-ready archive: single executable (vodka.exe only) so local ZIP import
# does not reject it for having multiple possible launch executables
viEntryNames=(vodka.exe "${copyNames[@]}" "${shaderEntries[@]}")
viZip="$stage/$viZipName"

if $viLauncherOnly; then
    makeZip "$viZip" "${viEntryNames[@]}"
    verifyZip "$viZip" false "${viEntryNames[@]}"
    writtenZips=("$viZipName")
else
    entryNames=(vodka.exe vodka-launcher.exe "${copyNames[@]}" "${shaderEntries[@]}")
    zip="$stage/$zipName"
    (makeZip "$viZip" "${viEntryNames[@]}" && verifyZip "$viZip" false "${viEntryNames[@]}") &
    viZipPid=$!
    (makeZip "$zip" "${entryNames[@]}" && verifyZip "$zip" true "${entryNames[@]}") &
    fullZipPid=$!
    viZipStatus=0
    fullZipStatus=0
    wait "$viZipPid" || viZipStatus=$?
    wait "$fullZipPid" || fullZipStatus=$?
    [ "$viZipStatus" -eq 0 ] || exit "$viZipStatus"
    [ "$fullZipStatus" -eq 0 ] || exit "$fullZipStatus"
    writtenZips=("$zipName" "$viZipName")
fi

(cd "$stage" && sha256sum "${writtenZips[@]}") >"$stage/SHA256SUMS.txt"

if [ -e "$release" ]; then mv -- "$release" "$backup"; fi
if ! mv -- "$payload" "$release"; then
    if [ -e "$backup" ]; then mv -- "$backup" "$release"; fi
    fail "could not move the new release folder into place at '$release'"
fi
$viLauncherOnly || mv -f -- "$zip" "$dist/$zipName"
mv -f -- "$viZip" "$dist/$viZipName"
mv -f -- "$stage/SHA256SUMS.txt" "$dist/SHA256SUMS.txt"

echo "Wrote ${writtenZips[*]} and SHA256SUMS.txt in $dist: v$version, build $buildId (${#shaderFiles[@]} shader files)."
