#!/bin/zsh
export OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 VECLIB_MAXIMUM_THREADS=4 PYTHONUNBUFFERED=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp
M="$O/接尾_35到50"; mkdir -p "$M"
date; $P tail_bridge_probe.py "$M" || exit 1
date; $P tail_bridge_50.py "$O/彗星图层检查_50mm" "$M" "$O/彗星图层检查_50mm_接尾" || exit 1
date; $P comet_layers_v5.py "$O" a35 $F/a35_frames WZP02545 "$D/土耳其_35mm_v9" --anti 0.966 -0.258 --title "土耳其 35mm" --ellip-vignette \
        --comet-layer "$O/彗星图层检查_35mm" --ground-file "$O/a35/a35_ground_p_rl10_linear32.tif"
date; $P comet_layers_v5.py "$O" b50c $F/b50_frames WZP02600 "$D/土耳其_50mm_v4" --anti 0.97 -0.23 --dust-spot 5176 1296 360 --dust-spot 5672 2800 220 --title "土耳其 50mm" \
        --comet-layer "$O/彗星图层检查_50mm_接尾" --ground-file "$O/b50c/b50c_ground_p_rl10_linear32.tif"
date; echo DONE
