#!/bin/zsh
# Open the native per-epoch PNG viewer and train the model in this terminal.
set -eu
cd "${0:A:h:h}"
mkdir -p runs/live_descent
run_dir=$(mktemp -d "$PWD/runs/live_descent/$(date +%Y%m%d-%H%M%S)-XXXXXX")
export MPLCONFIGDIR="$run_dir/mpl-cache"
print "RogerNet   •   Live Transformer training"
print "Results in $run_dir"
/usr/bin/swift scripts/live_preview.swift "$run_dir/live.png" > "$run_dir/viewer.log" 2>&1 &
.venv/bin/python -u scripts/live_descent.py "$run_dir"
