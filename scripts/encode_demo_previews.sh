#!/bin/sh
# Frame the saved synthetic rally and make small, looping previews for the GitHub README.
set -eu

output_dir=${1:-outputs/demos}
rally_movie=${2:-runs/skeleton_synthetic/latest/figures/rally_broadcast.mp4}

# The skeleton renderer writes a 1152 x 648 image. Keep the time and source label
# from its header, then enlarge the court and axis labels below it.
ffmpeg -v error -y -i "$rally_movie" -filter_complex \
    '[0:v]split=2[head][body];[head]crop=840:44:156:0[title];[body]crop=510:356:340:200,scale=714:498,pad=840:498:63:0:color=white[court];[title][court]vstack=2' \
    -c:v libx264 -pix_fmt yuv420p -movflags +faststart -an "$output_dir/simulated-rally.mp4"

ffmpeg -v error -y -i "$output_dir/ball-forecast.mp4" -vf \
    'scale=720:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=192[p];[b][p]paletteuse=dither=none' \
    -loop 0 "$output_dir/ball-forecast.gif"
ffmpeg -v error -y -i "$output_dir/simulated-rally.mp4" -vf \
    'fps=10,scale=560:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=80[p];[b][p]paletteuse=dither=none' \
    -loop 0 "$output_dir/simulated-rally.gif"
