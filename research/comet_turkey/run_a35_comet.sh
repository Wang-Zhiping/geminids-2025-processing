#!/bin/zsh
# Turkey 35 mm: comet layer only. Waits for the Turkey hot map and the 35 mm flat, then warps (star-aligned frames on
# the internal disk), stacks the full-frame comet layer and makes the check images.
set -e
# at most half the machine (8 cores): 4 workers, one thread each
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; R="/Volumes/My Passport 1/turkey2024/raw_a7c2/10641020"; S="/Volumes/My Passport 1/turkey2024/solve"
F=/Volumes/DATA/turkey2024_tmp/a35_frames; C="/Volumes/My Passport 1/turkey2024/check"
until [[ -f "$O/hotmap_turkey.npy" && -f "$O/flat_e35f14.npy" ]]; do sleep 10; done
files=(); for i in $(seq 2524 2558); do files+=("$R/WZP0$i.ARW"); done
common=(--raws "${files[@]}" --ref WZP02545 --solve "$S/WZP02545_solve.json" --work "$O" --tag a35 --frames-dir "$F" --exclude-sky WZP02524 WZP02525 WZP02526)
date; $P stack_tracked.py "${common[@]}" --hotmap "$O/hotmap_turkey.npy" --flat "$O/flat_e35f14.npy" --comet-only --workers 4 --phase warp
date; $P stack_tracked.py "${common[@]}" --phase cometfull
date; $P preview_comet.py "$O/a35/a35_cometfull_linear32.tif" "$F/WZP02545_star.npy" "$F/WZP02545_bg16.npy" 1619.1 970.1 "$C/a35_comet" --title "35mm 32张 5.3分钟"
$P find_ion_tail.py "$O/a35/a35_cometfull_linear32.tif" "$F/WZP02545_bg16.npy" 1619.1 970.1 0.966 -0.258 29.7 "$C/a35" "35mm"
date; echo DONE
