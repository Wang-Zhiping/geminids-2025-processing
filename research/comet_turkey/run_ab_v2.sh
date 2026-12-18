#!/bin/zsh
export OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 VECLIB_MAXIMUM_THREADS=4 PYTHONUNBUFFERED=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp
date; $P comet_layer_check.py "$O" ab $F/a35_frames WZP02545 "$O/彗星图层检查_组合" --anti 0.966 -0.258
date; $P comet_layers_v5.py "$O" ab $F/a35_frames WZP02545 "$D/土耳其_35+50组合_v2" --anti 0.966 -0.258 --title "土耳其 35+50 组合" \
        --comet-layer "$O/彗星图层检查_组合" --ground-file "$O/a35/a35_ground_p_rl10_linear32.tif"
date; echo DONE
