#!/bin/zsh
export OMP_NUM_THREADS=4 OPENCV_FOR_THREADS_NUM=4 VECLIB_MAXIMUM_THREADS=4
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp; R="/Volumes/My Passport 1/turkey2024/raw_a7c2/10641020"
date; $P comet_layers_psd.py "$O" a35 $F/a35_frames WZP02545 "$D/土耳其_35mm_v4" --anti 0.966 -0.258 --title "土耳其 35mm"
date; $P comet_layers_psd.py "$O" b50c $F/b50_frames WZP02600 "$D/土耳其_50mm_v2" --anti 0.97 -0.23 --dust-spot 5176 1296 360 --dust-spot 5672 2800 220 --title "土耳其 50mm 去云48张"
date; $P comet_layers_psd.py "$O" ab $F/a35_frames WZP02545 "$D/土耳其_35+50组合_v2" --anti 0.966 -0.258 --title "土耳其 35+50 组合"
date; echo DONE
