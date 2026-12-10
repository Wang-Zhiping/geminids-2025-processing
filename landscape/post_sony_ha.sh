#!/bin/zsh
# After run_sony_sky.sh: colour / gradient / LOOK of the Sony stacks, Nikon H-alpha transfer, Sony landscape layers,
# delivery to output/索尼广角_尼康Hα混合/ (originals of both cameras + blends)
cd "/data/code/astro-sky-processing/pipeline/"
PY=python
M="/data/meteor_work"; S="$M/claude_sony"; O="$S/sky"; L="$M/sky_layers"; W="$M/work_finals"
A="/data/raw/A7C2"
D="$M/output/索尼广角_尼康Hα混合"; mkdir -p "${D:?}"
NK=(--nikon "$W/view2full_starfix_linear_f32.tif" --nikon-canvas "$M/sky_tmp_nikon_0242_0404/canvas.json" --nikon-geometry "$M/claude_nikon_composite/geometry.npz")
echo '{"extra_gains_rgb": [1, 1, 1]}' > "$O/no_extra_gains.json"
# Nikon original (version 4 = the Nikon data the H-alpha comes from, without star reduction)
for e in .jpg _16bit_PS版.tif _32bit完整版.tif; do
  [ -f "$D/0_尼康原图_View2$e" ] || cp "$M/output/尼康_View2加宽_版本对比/4_四阶平场+RL去蓝$e" "$D/0_尼康原图_View2$e"
done
n=1
for spec in "sony_A_2251-0134_v2:tmp_A2:composite_16mm:A段2251-0134" "sony_B_0309-0405_moonless_v2:tmp_B2:composite_16p8mm:B段0309-0405无月" "sony_B_0309-0615_all_v2:tmp_B2:composite_16p8mm:B段0309-0615全段"; do
  X=${spec%%:*}; r=${spec#*:}; T=${r%%:*}; r=${r#*:}; G=${r%%:*}; CN=${r#*:}
  [ -f "$L/${X}_sky_linear_f32.tif" ] || { echo "skip $X (no stack)"; continue; }
  echo "== $X $(date)"
  $PY star_color.py --sky "$L/${X}_sky_linear_f32.tif" --preview
  $PY bg_extract.py --img "$L/${X}_sky_starcal_linear_f32.tif" --degree 2 4
  B="$L/${X}_sky_starcal_bgfree_d4"
  $PY export_look.py --sky "${B}_linear_f32.tif" --jpg
  $PY deliver_look.py --look "${B}_LOOK_f32.tif" --out "$D/${n}_索尼原图_$CN"
  $PY ha_transfer.py --sony "${B}_linear_f32.tif" --sony-canvas "$O/$T/canvas.json" --sony-geometry "$S/$G/geometry.npz" \
      --cross "$S/$G/cross_R.json" "${NK[@]}" --gain 1 2 3 --out "$W/${X}_d4"
  cp "$W/${X}_d4_ha_layer_preview.jpg" "$D/${n}_Hα层_仅尼康覆盖区_$CN.jpg"
  for g in 1 2 3; do
    $PY export_look.py --sky "$W/${X}_d4_ha_x${g}_linear_f32.tif" --look-from "${B}_LOOK_f32.json"
    $PY deliver_look.py --look "$W/${X}_d4_ha_x${g}_LOOK_f32.tif" --out "$D/${n}_混合_索尼+尼康Hα×${g}_$CN"
  done
  n=$((n + 1))
done
# Sony landscape layers (same tripod as the sky: no warp, exact fit)
echo "== landscapes $(date)"
$PY landscape_stack.py --dirs "$A/10051213" --first WZP09358 --last WZP09982 --name sony_A_ground_2251-0134 \
    --out "$M/landscape_layers" --exp 15 --hot-cache "$O/hotmap_sony.npy" || echo "landscape A failed"
$PY landscape_stack.py --dirs "$A/10251214" --first WZP00800 --last WZP01300 --name sony_B_ground_moon_0405-0615 \
    --out "$M/landscape_layers" --exp 15 --hot-cache "$O/hotmap_sony.npy" || echo "landscape B failed"
for spec in "sony_A_ground_2251-0134:sony_A_2251-0134_v2:A段2251-0134" "sony_B_ground_moon_0405-0615:sony_B_0309-0405_moonless_v2:B段0309-0405无月"; do
  LG=${spec%%:*}; r=${spec#*:}; X=${r%%:*}; CN=${r#*:}
  [ -f "$M/landscape_layers/${LG}_rgba_f32.tif" ] && [ -f "$W/${X}_d4_ha_x2_LOOK_f32.tif" ] || continue
  $PY deliver_look.py --look "$W/${X}_d4_ha_x2_LOOK_f32.tif" --out "$O/sky_for_preview_$X" --no-tif
  $PY landscape_to_view.py --land "$M/landscape_layers/${LG}_rgba_f32.tif" --flat "$O/flat_sony16.npy" --no-warp --uncut \
      --gains "$L/${X}_star_color.json" --extra-gains "$O/no_extra_gains.json" --look "$L/${X}_sky_starcal_bgfree_d4_LOOK_f32.json" \
      --ground-look --sky-preview "$O/sky_for_preview_$X.jpg" --out "$W/${LG}"
  cp "$W/${LG}_16bit.png" "$D/地景_${LG#sony_}_16bit_PS版.png"
  cp "$W/${LG}_32bit_linear.tif" "$D/地景_${LG#sony_}_32bit完整版.tif"
  cp "$W/${LG}_preview.jpg" "$D/预览_混合×2+地景_$CN.jpg"
done
echo "== post done $(date)"
