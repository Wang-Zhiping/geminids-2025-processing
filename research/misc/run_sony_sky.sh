#!/bin/zsh
# Sony sky stacks (segment A 22:51-01:34 16 mm, segment B 03:09-06:15 16.8 mm), see BASELINE.md "Sony A7C II sky stack"
set -e
cd "/data/code/astro-sky-processing/pipeline/"
PY=python
A="/data/raw/A7C2"; S="/data/meteor_work/claude_sony"; O="$S/sky"; L="/data/meteor_work/sky_layers"
C=(--hot "$O/hotmap_sony.npy" --flat "$O/flat_sony16.npy" --exclude "$S/sony_meteors.txt" --exp 15 --masks "$O/masks_t0.15" --workers 3)
echo "== A warp $(date)"
$PY sky_stack.py warp --work "$S/composite_16mm" --dirs "$A/10051213" --segments WZP09358:WZP09982 --ref WZP09664 --tmp "$O/tmp_A" --lens "$S/composite_16mm/cross_R.json" "${C[@]}"
$PY sky_stack.py bgfit --tmp "$O/tmp_A" --deg 2 --workers 3
echo "== A stack $(date)"
$PY sky_stack.py stack --tmp "$O/tmp_A" --first WZP09358 --last WZP09982 --name sony_A_2251-0134 --out "$L" --frame-bg
echo "== B warp $(date)"
$PY sky_stack.py warp --work "$S/composite_16p8mm" --dirs "$A/10251214" --segments WZP00588:WZP01300 --ref WZP00838 --tmp "$O/tmp_B" --lens "$S/composite_16p8mm/cross_R.json" "${C[@]}"
$PY sky_stack.py bgfit --tmp "$O/tmp_B" --deg 2 --workers 3
echo "== B stack (two variants: before moonrise / whole segment) $(date)"
$PY sky_stack.py stack --tmp "$O/tmp_B" --first WZP00588 --last WZP00799 --name sony_B_0309-0405_moonless --out "$L" --frame-bg
$PY sky_stack.py stack --tmp "$O/tmp_B" --first WZP00588 --last WZP01300 --name sony_B_0309-0615_all --out "$L" --frame-bg
echo "== all done $(date)"
