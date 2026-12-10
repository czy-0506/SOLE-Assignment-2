#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
once_dir="$(realpath -- "${1:?Usage: submit_case.sh ONCE_DIR NEW_OUTPUT_DIRECTORY}")"
out="$(realpath -m -- "${2:?Specify a new output directory outside the main project tree}")"
[[ -f "$once_dir/once584.py" && -f "$once_dir/installation.json" ]]
[[ ! -e "$out" && -d "$(dirname -- "$out")" ]]
python_bin="$(command -v "${PYTHON_BIN:-python3}")"
"$python_bin" -c 'import sys; assert sys.version_info[:2] == (3, 12)'
args=(--gres=dcu:1 --cpus-per-task=8 --mem=12G --time=00:30:00 --job-name=l8-vector-rescale --output="${out}.%j.slurm.log")
if [[ -n "${DCU_SLURM_ACCOUNT:-}" ]]; then args+=(--account="$DCU_SLURM_ACCOUNT"); fi
if [[ -n "${DCU_SLURM_PARTITION:-}" ]]; then args+=(--partition="$DCU_SLURM_PARTITION"); fi
if [[ -n "${DCU_SLURM_EXCLUDE:-}" ]]; then args+=(--exclude="$DCU_SLURM_EXCLUDE"); fi
printf -v job_command '%q ' "$python_bin" -u -B "$script_dir/run_case.py" --once-dir "$once_dir" --output "$out" --samples "${L8_SAMPLES:-30}" --warmups "${L8_WARMUPS:-5}"
sbatch --parsable "${args[@]}" --wrap="$job_command"
