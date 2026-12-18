#!/bin/zsh
# Turkey v5: clean comet layer (comet_layer_check.py) + deconvolved ground; new delivery folders, nothing overwritten
export OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 VECLIB_MAXIMUM_THREADS=4 PYTHONUNBUFFERED=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp
date; $P ground_deconv.py "$O" b50c --iters 10 20
date; $P ground_deconv.py "$O" a35 --iters 10 20
date; $P comet_layers_v5.py "$O" a35 $F/a35_frames WZP02545 "$D/土耳其_35mm_v5" --anti 0.966 -0.258 --title "土耳其 35mm" \
        --comet-layer "$O/彗星图层检查_35mm" --ground-file "$O/a35/a35_ground_p_rl10_linear32.tif"
date; $P comet_layers_v5.py "$O" b50c $F/b50_frames WZP02600 "$D/土耳其_50mm_v3" --anti 0.97 -0.23 --dust-spot 5176 1296 360 --dust-spot 5672 2800 220 --title "土耳其 50mm" \
        --comet-layer "$O/彗星图层检查_50mm" --ground-file "$O/b50c/b50c_ground_p_rl10_linear32.tif"
date; echo DONE
