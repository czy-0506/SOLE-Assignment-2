#!/usr/bin/env bash
# Optional HIP reduction-only diagnosis in an active allocation with one visible DCU.
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
out="$(realpath -m -- "${1:?Specify a new result directory}")"
[[ ! -e "$out" && -d "$(dirname -- "$out")" ]]
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo 'Run inside a Slurm allocation with a visible DCU.' >&2; exit 2; }
py="$(command -v "${PYTHON_BIN:-python3}")"
cc="$(command -v "${HIPCC:-hipcc}")"
mkdir -- "$out"
"$cc" --version > "$out/compiler.txt"
printf 'job=%s\nnode=%s\narch=%s\n' "$SLURM_JOB_ID" "$(hostname)" "${L8_GPU_ARCH:-auto}" > "$out/config.txt"
"$py" -B -c 'from pathlib import Path; from array import array; import sys; data=Path(sys.argv[1]).read_bytes(); assert len(data)==1024*1024 and max(data)==253; v=array("f", (float(x) for x in data)); v.byteswap() if sys.byteorder!="little" else None; Path(sys.argv[2]).write_bytes(v.tobytes())' \
  "$root/data/input/brain_pd.u8" "$out/input.f32"
args=(-x hip -O3 -ffp-contract=off -fno-fast-math)
if [[ -n "${L8_GPU_ARCH:-}" ]]; then args+=(--offload-arch="$L8_GPU_ARCH"); fi
"$cc" "${args[@]}" "$root/source/reduction_probe/reduce.hip.cpp" -o "$out/probe" > "$out/build.log" 2>&1
"$out/probe" "$out/input.f32" 30 > "$out/kernel_timings.csv" 2> "$out/probe.log"
