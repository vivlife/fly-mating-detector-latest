#!/usr/bin/env bash

set -euo pipefail

package_dir="/mnt/c/Users/crick/Downloads/frames_for_label_5070"
session_name="frames_label"

cd "$package_dir"
if tmux has-session -t "$session_name" 2>/dev/null; then
    echo "tmux session '$session_name' is already running."
    tmux ls
    exit 0
fi

tmux new-session -d -s "$session_name" "bash ./run_frames_for_label_in_tmux.sh"
echo "Started tmux session '$session_name'."
tmux ls
echo "Progress log: $package_dir/frames_for_label_run.log"
