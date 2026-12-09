#!/usr/bin/env bash
# SPDX-License-Identifier: MIT OR Apache-2.0
# Build a separately licensed, pinned kwemu system runtime; no binary is vendored.
set -euo pipefail

system_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
project_dir=$(cd -- "$system_dir/.." && pwd)
machine_zig=${ZIG:-zig}
machine_python=${PYTHON3:-python3}
machine_output=${UNKERNEL_SYSTEM_OUTPUT:-"$project_dir/target/system"}
machine_source_url=${UNKERNEL_SYSTEM_UPSTREAM:-https://github.com/pithings/unkernel.git}
machine_jobs=${UNKERNEL_BUILD_JOBS:-2}

if [[ $# -gt 1 || ( $# -eq 1 && $1 != --test ) ]]; then
    printf 'Usage: %s [--test]\n' "$0" >&2
    exit 2
fi
if [[ $("$machine_zig" version) != 0.16.0 ]]; then
    printf 'This runtime requires Zig 0.16.0 (set ZIG to its executable).\n' >&2
    exit 1
fi
read -r upstream_commit patch_sha expected_tree < <("$machine_python" - "$system_dir" <<'PY'
import hashlib, json, pathlib, re, sys
root = pathlib.Path(sys.argv[1])
lock = json.loads((root / "source-lock.json").read_text())
for key, length in (("commit", 40), ("patched_tree", 40), ("patch_sha256", 64)):
    value = lock[key]
    if not re.fullmatch("[0-9a-f]{%d}" % length, value):
        raise SystemExit("invalid source lock: " + key)
patch = root / "patches" / "0001-system-machine.patch"
if hashlib.sha256(patch.read_bytes()).hexdigest() != lock["patch_sha256"]:
    raise SystemExit("system source patch SHA-256 mismatch")
print(lock["commit"], lock["patch_sha256"], lock["patched_tree"])
PY
)
mkdir -p -- "$machine_output"
machine_output=$(cd -- "$machine_output" && pwd)
machine_source="$machine_output/source-$upstream_commit-${patch_sha:0:16}"

if [[ ! -d "$machine_source" ]]; then
    machine_prepare=$(mktemp -d "$machine_output/prepare.XXXXXXXX")
    # Only remove the temporary directory created by this invocation.
    trap 'if [[ -n ${machine_prepare:-} ]]; then rm -rf -- "$machine_prepare"; fi' EXIT
    git -C "$machine_prepare" init -q
    git -C "$machine_prepare" remote add origin "$machine_source_url"
    git -C "$machine_prepare" fetch -q --depth=1 origin "$upstream_commit"
    git -C "$machine_prepare" checkout -q --detach FETCH_HEAD
    git -C "$machine_prepare" apply --index "$system_dir/patches/0001-system-machine.patch"
    if [[ $(git -C "$machine_prepare" write-tree) != "$expected_tree" ]]; then
        printf 'Patched system source tree does not match the source lock.\n' >&2
        exit 1
    fi
    mv -- "$machine_prepare" "$machine_source"
    machine_prepare=
    trap - EXIT
fi

if [[ $(git -C "$machine_source" rev-parse HEAD) != "$upstream_commit" ||
      $(git -C "$machine_source" write-tree) != "$expected_tree" ]]; then
    printf 'Cached system source identity mismatch: %s\n' "$machine_source" >&2
    exit 1
fi
git -C "$machine_source" diff --quiet -- || {
    printf 'Cached system source has local edits; use a different UNKERNEL_SYSTEM_OUTPUT.\n' >&2
    exit 1
}
if [[ -n $(git -C "$machine_source" ls-files --others --exclude-standard) ]]; then
    printf 'Cached system source contains untracked inputs; use a different UNKERNEL_SYSTEM_OUTPUT.\n' >&2
    exit 1
fi

machine_steps=(install)
if [[ ${1:-} == --test ]]; then machine_steps+=(test); fi
(
    cd -- "$machine_source"
    "$machine_zig" build --build-file build-system.zig "${machine_steps[@]}" \
        -Doptimize=ReleaseSafe "-j$machine_jobs" --prefix "$machine_output/build" --summary all
)
cp -- "$machine_output/build/bin/unkernel-machine.wasm" "$machine_output/unkernel-machine.wasm"
"$machine_python" - "$system_dir" "$machine_output" <<'PY'
import hashlib, json, pathlib, sys
source, output = map(pathlib.Path, sys.argv[1:])
lock = json.loads((source / "source-lock.json").read_text())
board = json.loads((source / "board.json").read_text())
runtime = output / "unkernel-machine.wasm"
artifact = {
    "profile": board["id"], "abi": 1, "board": board,
    "runtime": runtime.name, "sha256": hashlib.sha256(runtime.read_bytes()).hexdigest(),
    "source": lock, "zig": "0.16.0", "optimization": "ReleaseSafe",
    "license": "GPL-2.0-or-later", "windows_boot_validated": False,
}
(output / "artifact.json").write_text(json.dumps(artifact, indent=2) + "\n")
print(runtime)
print(output / "artifact.json")
PY
