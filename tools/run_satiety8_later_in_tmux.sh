#!/usr/bin/env bash

set -o pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
windows_script_dir="$(wslpath -w "$script_dir")"
log_path="$script_dir/satiety8_later_harvest.log"

echo "Started: $(date)" | tee -a "$log_path"
echo "The harvest continues inside tmux if the SSH connection closes." | tee -a "$log_path"

cmd.exe /d /s /c "set DUAL_HARVEST_PAUSE=0&& call \"${windows_script_dir}\\run_satiety8_later_dual_harvest.cmd\"" \
    2>&1 | tee -a "$log_path"
exit_code=${PIPESTATUS[0]}

echo "Finished: $(date) (exit code $exit_code)" | tee -a "$log_path"
exit "$exit_code"
