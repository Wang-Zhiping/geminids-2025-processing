#!/bin/zsh
# Turkey 50 mm: comet layer only, with a Turkey-only flat. Starts after the 35 mm run has finished.
set -e
# at most half the machine (8 cores): 4 workers, one thread each
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENCV_FOR_THREADS_NUM=1
P=python
cd /Volumes/DATA/code/astro-sky-processing/research/comet_turkey
O="/Volumes/My Passport 1/turkey2024/work"; R="/Volumes/My Passport 1/turkey2024/raw_a7c2/10641020"; S="/Volumes/My Passport 1/turkey2024/solve"
F=/Volumes/DATA/turkey2024_tmp/b50_frames; C="/Volumes/My Passport 1/turkey2024/check"
until grep -q DONE "$O/run_a35_comet.log" 2>/dev/null; do sleep 20; done
files=(); for i in $(seq 2559 2652); do files+=("$R/WZP0$i.ARW"); done
date; $P flat_tracked.py --raws "${files[@]}" --out "$O/flat_e50f18.npy" --comet-half 1595 931 --n 100
common=(--raws "${files[@]}" --ref WZP02600 --solve "$S/WZP02600_solve.json" --work "$O" --tag b50f --frames-dir "$F" --exclude-sky WZP02646)
mkdir -p "$O/b50f"; [[ -f "$O/b50f/geometry.json" ]] || cp "$O/b50/geometry.json" "$O/b50f/geometry.json"
date; $P stack_tracked.py "${common[@]}" --hotmap "$O/hotmap_turkey.npy" --flat "$O/flat_e50f18.npy" --comet-only --workers 4 --phase warp
date; $P stack_tracked.py "${common[@]}" --phase cometfull
date; $P preview_comet.py "$O/b50f/b50f_cometfull_linear32.tif" "$F/WZP02600_star.npy" "$F/WZP02600_bg16.npy" 1595.3 930.6 "$C/b50f_comet" --title "50mm 平场后 93张 11.6分钟"
$P find_ion_tail.py "$O/b50f/b50f_cometfull_linear32.tif" "$F/WZP02600_bg16.npy" 1595.3 930.6 0.97 -0.23 21.1 "$C/b50f" "50mm 平场后"
date; echo DONE
