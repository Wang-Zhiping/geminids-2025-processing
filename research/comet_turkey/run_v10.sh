#!/bin/zsh
export OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 VECLIB_MAXIMUM_THREADS=4 PYTHONUNBUFFERED=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp
while pgrep -f "run_v9_chain.sh" >/dev/null; do sleep 20; done
date; $P comet_layers_v5.py "$O" a35 $F/a35_frames WZP02545 "$D/土耳其_35mm_v10" --anti 0.966 -0.258 --title "土耳其 35mm" --ellip-vignette \
        --comet-layer "$O/彗星图层检查_35mm" --ground-file "$O/a35/a35_ground_p_rl10_linear32.tif"
date; echo DONE
