#!/bin/zsh
set -e
export OMP_NUM_THREADS=2 OPENCV_FOR_THREADS_NUM=2 VECLIB_MAXIMUM_THREADS=2
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; D="/Volumes/My Passport 1/turkey2024/交付"; F=/Volumes/DATA/turkey2024_tmp; S="/Volumes/My Passport 1/turkey2024/solve"; R="/Volumes/My Passport 1/turkey2024/raw_a7c2/10641020"
[[ -f "$O/b50c/skymask_ref_half.png" ]] || cp "$O/b50f/skymask_ref_half.png" "$O/b50c/"
date; $P comet_layers_psd.py "$O" b50c $F/b50_frames WZP02600 "$D/土耳其_50mm_v1" --anti 0.97 -0.23 --dust-spot 5176 1296 260 --title "土耳其 50mm 去云48张"
$P compare_to_camera.py "$D/土耳其_50mm_v1/最终合成_16bit.tif" "$R/WZP02600.ARW" "$O/b50c" 1595.3 930.6 2>/dev/null || true
date; $P combine_35_50.py "$O" a35 $F/a35_frames WZP02545 "$S/WZP02545_solve.json" b50c $F/b50_frames WZP02600 "$S/WZP02600_solve.json" ab --dust50 5176 1296 260
date; $P comet_layers_psd.py "$O" ab $F/a35_frames WZP02545 "$D/土耳其_35+50组合_v1" --anti 0.966 -0.258 --title "土耳其 35+50 组合"
$P compare_to_camera.py "$D/土耳其_35+50组合_v1/最终合成_16bit.tif" "$R/WZP02545.ARW" "$O/ab" 1619.1 970.1 2>/dev/null || true
date; $P comet_layers_psd.py "$O" a35 $F/a35_frames WZP02545 "$D/土耳其_35mm_v4" --anti 0.966 -0.258 --title "土耳其 35mm"
$P compare_to_camera.py "$D/土耳其_35mm_v4/最终合成_16bit.tif" "$R/WZP02545.ARW" "$O/a35" 1619.1 970.1 2>/dev/null || true
date; echo DONE
