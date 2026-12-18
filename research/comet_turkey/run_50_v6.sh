#!/bin/zsh
export OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 VECLIB_MAXIMUM_THREADS=4 PYTHONUNBUFFERED=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp; D2=/Volumes/DATA/turkey2024_tmp/交付_临时
date; $P comet_layers_v5.py "$O" b50c $F/b50_frames WZP02600 "$D2/土耳其_50mm_v6" --anti 0.97 -0.23 --dust-spot 5176 1296 360 --dust-spot 5672 2800 220 --title "土耳其 50mm" \
        --comet-layer "$O/彗星图层检查_50mm_接尾" --ground-file "$O/b50c/b50c_ground_p_rl10_linear32.tif" \
        --sky-override "$D/土耳其_50mm_v4_星空底图修正/图层1_星空_无彗星_无树影_32bit.tif"
date; echo DONE
