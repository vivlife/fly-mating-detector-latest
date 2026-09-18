#!/usr/bin/env bash

set -o pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
windows_script="$(wslpath -w "$script_dir/run_frames_for_label.cmd")"
log_path="$script_dir/frames_for_label_run.log"
started_epoch="$(date +%s)"

echo "Started: $(date)" | tee -a "$log_path"
echo "This process continues inside tmux if SSH or Wi-Fi disconnects." | tee -a "$log_path"

cmd.exe /d /c "$windows_script" \
    2>&1 | tee -a "$log_path"
exit_code=${PIPESTATUS[0]}

elapsed_seconds=$(( $(date +%s) - started_epoch ))
printf 'Finished: %s (exit code %s; elapsed %02d:%02d:%02d)\n' \
    "$(date)" "$exit_code" \
    $((elapsed_seconds / 3600)) \
    $(((elapsed_seconds % 3600) / 60)) \
    $((elapsed_seconds % 60)) | tee -a "$log_path"
exit "$exit_code"
