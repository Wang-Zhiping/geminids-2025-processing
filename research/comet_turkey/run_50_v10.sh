#!/bin/zsh
export OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 VECLIB_MAXIMUM_THREADS=4 PYTHONUNBUFFERED=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp
date; $P comet_layers_v5.py "$O" b50c $F/b50_frames WZP02600 "$D/土耳其_50mm_v10" --anti 0.97 -0.23 --dust-spot 5176 1296 360 --dust-spot 5672 2800 220 --title "土耳其 50mm" \
        --comet-layer "$O/彗星图层检查_50mm_接尾" --ground-file "$O/b50c/b50c_ground_nopeople_rl10_linear32.tif" \
        --sky-override "$O/星空角落修正_50mm/图层1_星空_角落修正_树缝颗粒_32bit.tif" \
        --ground-rgba "$O/抠图_50mm/r10b/ground_rgba_16bit.tif"
df -h "/Volumes/My Passport 1" | tail -1; date; echo DONE
