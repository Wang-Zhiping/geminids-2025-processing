#!/bin/zsh
# A3: segment A re-stacked with the reference at 23:02 (WZP09398, user's choice: Pleiades and Orion both in the frame)
# seed (few frames near the reference, no refine) -> reference image -> full warp with --refine -> bgfit -> stack
set -e
cd "/data/code/astro-sky-processing/pipeline/"
PY=python
A="/data/raw/A7C2"; M="/data/meteor_work"; S="$M/claude_sony"; O="$S/sky"
L="$M/sky_layers"; W="$M/work_finals"; D="$M/output/索尼广角_尼康Hα混合"
C=(--hot "$O/hotmap_sony.npy" --flat "$O/flat_sony16.npy" --exclude "$S/sony_meteors.txt" --exp 15 --masks "$O/masks_t0.15" --workers 3)
G=(--work "$S/composite_16mm" --dirs "$A/10051213" --segments WZP09358:WZP09982 --ref WZP09398 --lens "$S/composite_16mm/cross_R.json")
X=sony_A_2251-0134_ref2302; CN=A段2251-0134_参考2302
echo "== seed $(date)"
$PY sky_stack.py warp "${G[@]}" --tmp "$O/tmp_A3seed" --only WZP09388:WZP09408 "${C[@]}"
SEED=(); for f in "$O"/tmp_A3seed/WZP*.json; do grep -q '"ok": true' "$f" && SEED+=$(basename "$f" .json); done
$PY sky_stack.py refimage --tmp "$O/tmp_A3seed" --frames "${SEED[@]}" --out "$O/refG_A3.npy"
echo "== warp $(date)"
$PY sky_stack.py warp "${G[@]}" --tmp "$O/tmp_A3" --refine "$O/refG_A3.npy" "${C[@]}"
$PY sky_stack.py bgfit --tmp "$O/tmp_A3" --deg 2 --workers 3
echo "== stack $(date)"
$PY sky_stack.py stack --tmp "$O/tmp_A3" --first WZP09358 --last WZP09982 --name $X --out "$L" --frame-bg
echo "== post $(date)"
set +e
$PY star_color.py --sky "$L/${X}_sky_linear_f32.tif" --preview
$PY bg_extract.py --img "$L/${X}_sky_starcal_linear_f32.tif" --degree 2 4
B="$L/${X}_sky_starcal_bgfree_d4"
$PY export_look.py --sky "${B}_linear_f32.tif" --look-from "$L/sony_A_2251-0134_v2_sky_starcal_bgfree_d4_LOOK_f32.json"
$PY deliver_look.py --look "${B}_LOOK_f32.tif" --out "$D/4_索尼原图_$CN"
$PY ha_transfer.py --sony "${B}_linear_f32.tif" --sony-canvas "$O/tmp_A3/canvas.json" --sony-geometry "$S/composite_16mm/geometry.npz" \
    --cross "$S/composite_16mm/cross_R.json" --nikon "$W/view2full_starfix_linear_f32.tif" \
    --nikon-canvas "$M/sky_tmp_nikon_0242_0404/canvas.json" --nikon-geometry "$M/claude_nikon_composite/geometry.npz" \
    --gain 1 2 3 --out "$W/${X}_d4"
cp "$W/${X}_d4_ha_layer_preview.jpg" "$D/4_Hα层_仅尼康覆盖区_$CN.jpg"
for g in 1 2 3; do
  $PY export_look.py --sky "$W/${X}_d4_ha_x${g}_linear_f32.tif" --look-from "${B}_LOOK_f32.json"
  $PY deliver_look.py --look "$W/${X}_d4_ha_x${g}_LOOK_f32.tif" --out "$D/4_混合_索尼+尼康Hα×${g}_$CN"
done
$PY deliver_look.py --look "$W/${X}_d4_ha_x2_LOOK_f32.tif" --out "$O/sky_for_preview_$X" --no-tif
echo "== all done $(date)"
