# 地景合成：尼康 View2 天空 + 流星 + 尼康自己拍的山

这份说明记录 `13_合成_View2天空+流星77颗+尼康双山_C左A右` 是怎么一步步做出来的。
抠山的思路和怎么让 agent 来抠，单独写在 [抠图思路.md](抠图思路.md)。

所有命令都在 `landscape/` 目录下运行，Python 环境见仓库根目录的 `requirements.txt`。

脚本里的数据路径写死为 `/Volumes/My Passport/meteor_work/`（下文记作 `M`）。
换电脑时只要硬盘挂载名不变即可；挂载名变了，就把脚本开头的 `M = ...` 改掉。

```bash
PY=python                                   # 装好依赖的 Python
D="/Volumes/My Passport/meteor_work/output/大山合成_草稿"
W="/Volumes/My Passport/meteor_work/work_finals"
O="/Volumes/My Passport/meteor_work/output/尼康_View2加宽_版本对比"
```

## 输入

| 文件 | 内容 |
|---|---|
| `W/user_nikon_psb_merged_16bit.tif` | 在 PS 里调好的尼康 View2 天空（含原有 45 颗流星），6750×4028 |
| `O/6_流星层_尼康+索尼_16bit_PS版.tif` | 原有 45 颗流星的图层 |
| `M/claude_sony/sky/meteors_A_ref2302/` | 按星空对齐的全部流星小块（索尼 23:02 画幅） |
| `M/landscape_layers/nikon_0428_0444_*` | 尼康 04:28–04:44 的山（C 段，斜坡） |
| `M/landscape_layers/nikon_2118_2252_*` | 尼康 21:18–22:52 的山（A 段，双峰） |

## 第 1 步：给尼康天空补流星

原图层只有 45 颗。索尼那套按星空对齐的流星里，还有不少落在尼康画面内。

```bash
$PY nikon_extra_meteors_1_project.py     # 把每颗流星按星点位置投到尼康 View2
$PY nikon_extra_meteors_2_calibrate.py   # 用两边都有的流星，拟合"线性亮度 → 图层亮度"的曲线
$PY nikon_extra_meteors_3_dedup.py       # 去重
$PY nikon_extra_meteors_4_build.py       # 生成新增流星层，并用"滤色"叠到天空上
```

去重规则：方向相差小于 4°、垂直间距小于 70 像素、沿线重叠超过 30%，就算同一颗。
最后再把离任何一颗已有流星不到 160 像素的平行流星也去掉，免得看起来像重影。
89 颗落在画面内，48 颗与原图层重复，9 颗太近，最终新增 32 颗。

新流星的颜色按原有流星的平均颜色校正（暗流星直接换算会偏绿），
亮度乘上原 PSB 里流星层上方那几个调整图层的等效增益（红 1.43、绿 1.46、蓝 1.80）。

输出：`W/nikon_view2_extra_meteors_16bit.tif`、`W/user_nikon_psb_merged_plus_16bit.tif`。

## 第 2 步：把两段山各自摆到画布上

```bash
$PY nikon_own_ground_prep.py "$W/user_nikon_psb_merged_plus_16bit.tif" "$D/nkBack" 450 nikon_2118_2252
$PY nikon_own_ground_prep.py "$W/user_nikon_psb_merged_plus_16bit.tif" "$D/nkCc" 450 nikon_0428_0444
```

第三个参数 `450` 是照片顶边落在画布上的行号，两段用同一个值，这样山的高低关系保持原样。
脚本做三件事：减去最暗岩石的黑电平；把亮雪校成中性白（改机的原始颜色偏紫）；放大到 6750 宽。
每次运行会打印 `TOP`，下一步要用。

## 第 3 步：分别抠山

```bash
PFX="$D/nkBack" $PY sky_segment_clean.py 3097    # 参数 = 上一步打印的 TOP
PFX="$D/nkCc" $PY sky_segment_clean.py 2430
```

方法是从照片顶部的天空往下"生长"：纹理平滑、亮度符合一个平滑天空模型的像素算天空。
模型每一轮用已找到的天空重新拟合，所以能一直跟到山谷最低处。
检查图写到 `…_scratchpad/seg.jpg`，绿线是抠出的山脊。

## 第 4 步：拼成一条山脊线

```bash
$PY nikon_two_ground_merge.py "$D/nkCc" "$D/nkBack" "$D/nk13" 5200 3750
```

C 段放前面，只用画布 x < 5200 的部分（它右边是近处的暗色山坡，不要）。
A 段放后面，只用 x ≥ 3750 的部分（它右侧那座雪山）。
A 的亮度按两边亮雪对齐。C 的边缘往里收 8–20 像素，去掉它自带的一圈原片天空。

**这不是真实全景**：C 朝西南，A 朝东偏南，两座山实际并不相邻，只是同一机位、同一支镜头拍的。

## 第 5 步：合成

```bash
SKYIN="$W/user_nikon_psb_merged_plus_16bit.tif" PFX="$D/nk13" \
DARKFIX=1 STARFILL=1 MONO=1 EDGE=15 FINAL=1 \
METMASK="$O/6_流星层_尼康+索尼_16bit_PS版.tif,$W/nikon_view2_extra_meteors_16bit.tif" \
$PY compose_v3.py "$D/nk13_v5" 0.6 0.35 1.0 1.08 0 6750 0.25 0.088 0.41 0 1 0.3 1400 2600
```

位置参数依次是：近地平线星光最多减弱 0.6、山脊下薄雾 0.35、画布保留 1.0、地景亮度 1.08、
山上移 0、裁宽 6750、近地平线天光减弱 0.25、山体中间调 0.088、雪的高光 0.41、
调色 0、冷色 1、地平线光 0.3、地平线光衰减高度 1400、星光渐淡高度 2600。

环境变量：

| 变量 | 作用 |
|---|---|
| `DARKFIX=1` | 天空底部的前景剪影和亮雾当作"无数据"，用上方的天光续下来 |
| `STARFILL=1` | 山谷比原天空底边还低的那一段，用高处的星点纹理补上；`METMASK` 里的流星先抹掉，免得被复制 |
| `MONO=1` | 天光越靠近地平线只增不减，消除原天空底边和山脊之间的暗带 |
| `EDGE=15` | 山脊往里收 7 像素并去亮边（默认 9，即 4 像素） |
| `FINAL=1` | 另存各图层，供下一步写 PSD |

## 第 6 步：写成品

```bash
$PY make_psd.py "$D/nk13_v5" "$O/13_合成_View2天空+流星77颗+尼康双山_C左A右"
```

得到 `.jpg`、`_16bit_PS版.tif`、`_32bit完整版.tif`、`_分层.psd`。
PSD 四层，从上到下：地景（透明底）、地景完整未抠（隐藏）、处理过的天空、原样天空。

## 第 7 步：分层输出（最终交付，只有这里才需要打开 Photoshop）

前面所有步骤（叠加、抠山、拼接、调色曲线、合成、分层、写 PSD）都是 Python 跑完的，中间不需要打开 Photoshop。
最后得到的是一个分层 PSD，打开就是下面这个样子，之后想再微调（蒙版、曲线、流星强弱）才在 PS 里做：

![分层 PSD 在 Photoshop 里的图层](img/psd_layers.png)

| 图层（从上到下） | 混合模式 | 内容 |
|---|---|---|
| 地景_已抠好(透明底) | 正常 | 山，自带透明通道 |
| 地景_完整未抠(备用) | 正常，默认隐藏 | 想自己重抠时用 |
| 流星柔光_黑底 | 线性减淡（添加） | 流星周围的光晕 |
| 流星本体_黑底 | 线性减淡（添加） | 流星本身 |
| 天空_无流星 | 正常 | 天空，近地平线星光渐淡 + 地平线光 |

尼康那张的流星分成「流星_原有45颗」和「流星_新增32颗」两层，柔光层由 `add_meteor_glow.py` 按同样的配方另外生成（见 7.6）。
这几层叠起来和 `最终合成` 逐像素一致（脚本最后一行会打印 `all layers vs final: max diff`，应为 1e-7 量级）。

```bash
S="/Volumes/My Passport/meteor_work/output/索尼广角_尼康Hα混合"
OUT1="/Volumes/My Passport/meteor_work/output/成品1_索尼全视野_Hα天空+流星+第11段雪山"
OUT2="/Volumes/My Passport/meteor_work/output/成品2_尼康View2_流星77颗+尼康双山"

# 7.1 无流星的天空：流星以外用调好色的天空，流星下面用原始无流星天空层套上同一条调色曲线
$PY split_sky_meteors.py "$S/1.2_天空_缩星加强+背景和色温修正_索尼+自己Hα×2_16bit_PS版.tif" "$W/user_psb_merged_16bit.tif" \
    "$W/sony_sky_no_meteors_16bit.tif" "$S/2.5_流星层_真实位置_基于115颗去掉小流星_75颗_16bit_PS版.tif" "$S/2.6_柔光层_配合2.5使用_16bit_PS版.tif"
$PY split_sky_meteors.py "$O/5b_四阶平场+RL去蓝+中度缩星_16bit_PS版.tif" "$W/user_nikon_psb_merged_16bit.tif" \
    "$W/nikon_sky_no_meteors_16bit.tif" "$O/6_流星层_尼康+索尼_16bit_PS版.tif"

# 7.2 用无流星天空再合成一次（参数和第 5 步完全一样，只多 SKYCANVAS / 换 SKYIN）
#     SKYCANVAS = 第 2 步的 *_sky_canvas_16bit.tif，把顶部 H0 行换成无流星天空
SKYCANVAS="$D/nk13nomet_sky_canvas_16bit.tif" SKYIN="$W/nikon_sky_no_meteors_16bit.tif" PFX="$D/nk13" DARKFIX=1 STARFILL=1 MONO=1 \
  METMASK="$O/6_流星层_尼康+索尼_16bit_PS版.tif,$W/nikon_view2_extra_meteors_16bit.tif" FINAL=1 \
  $PY compose_v3.py "$D/nk13nomet" 0.6 0.35 1.0 1.08 0 6750 0.25 0.088 0.41 0 1 0.3 1400 2600

# 7.3 每个图层的 TIFF（16bit + 32bit）
$PY export_layers.py "$D/nk13_v5" "$OUT2"
# 7.4 天空 / 流星 分开：流星层 = 成品天空 − 无流星天空
$PY export_split_layers.py "$D/nk13_v5" "$D/nk13nomet" "$OUT2" "$O/6_流星层_尼康+索尼_16bit_PS版.tif" "$W/nikon_view2_extra_meteors_16bit.tif"
# 7.5 流星层再拆成两层，并写最终的分层 PSD
$PY export_split_meteor_glow.py "$D/nk13_v5" "$OUT2" "$W/nikon_sky_no_meteors_16bit.tif" "$W/user_nikon_psb_merged_16bit.tif" \
    "$W/user_nikon_psb_merged_plus_16bit.tif" "图层2b1_流星_原有45颗_黑底" "图层2b2_流星_新增32颗_黑底"
# 7.6 尼康：给 77 颗流星加一层柔光（线性减淡），同时写 最终合成_加柔光 和带柔光层的 PSD
$PY add_meteor_glow.py "$D/nk13_v5" "$OUT2" "图层2b1_流星_原有45颗_黑底" "图层2b2_流星_新增32颗_黑底"
# 索尼那张（草稿前缀 v8final / v8nomet）：流星本体和柔光按 PS 顶层曲线 T3（ps_adjust_fit.py 量出来的）拆开
$PY export_split_meteor_glow.py "$D/v8final" "$OUT1" "$W/sony_sky_no_meteors_16bit.tif" - "$W/user_psb_merged_16bit.tif" \
    "图层2b1_流星本体_黑底" "图层2b2_流星柔光_黑底" "$D/ps_adjust_fit.npz" "$S/2.6_柔光层_配合2.5使用_16bit_PS版.tif"
```

关于调色的来源，照实说：天空的调色曲线最初是在 Photoshop 里手调出来的（`user_psb_merged` / `user_nikon_psb_merged` 就是那次的合并图）。
`ps_adjust_fit.py` 把这些曲线量了出来，`py_sky.py` 可以不开 PS 直接从原始分层重做索尼天空（与 PS 合并图有很小的差别，脚本会打印）。
所以重跑整条流程不需要 Photoshop；但这套「长什么样」的决定是人在 PS 里做的，不是算法自己定的。

## 只用 A 段（12 号成品）

跳过第 4 步，其余相同：

```bash
$PY nikon_own_ground_prep.py "$W/user_nikon_psb_merged_plus_16bit.tif" "$D/nkA" 403 nikon_2118_2252
PFX="$D/nkA" $PY sky_segment_clean.py 3050
# 第 5 步把 PFX 换成 "$D/nkA"，去掉 MONO 和 EDGE
```

## 这是哪座山

相机没有 GPS。`ridge_azimuth_altitude.py` 用星点定向算出山脊各点的方位角和仰角，
计算时假设拍摄地在北纬 46.55°、东经 7.90°（Gimmelwald / Mürren 一带），这个地点没有核实过。
在这个假设下，A 段尖峰在方位 95°、仰角 26°，与少女峰吻合；C 段朝向方位 211°–266°。

## 已知的不足

- 山谷里约 500 像素高的天空是补出来的，不是实拍。
- 原有 45 颗流星已经合并在 PS 的天空里，其中若有重复，这套流程去不掉。
- PSD 只用 psd-tools 读回验证过图层，没有在 Photoshop 里打开过。
- 第 1 步的中间文件放在 `W/临时目录备份_scratchpad/`，脚本搬过来后没有重新跑过一遍。

### 7.7 定稿：流星按原始亮度设计曲线 + 逐颗清理 + 均匀柔光（E3）

```bash
# 无流星天空重做一遍（split_sky_meteors.py 现在在流星区域直接用原始天空层，不再留暗边），再合成成 *nomet3
# 索尼：流星本体 / 柔光
ONLY_D=1 CLEAN=1 GLOW=even TLO=0.08 TPOW=1.5 DTAG=E3b_干净_柔光均匀 $PY sony_meteor_brightness_variants.py build "$OUT1/流星原始亮度版本"
$PY final_meteor_layers.py "$OUT1/定稿_E3_115颗" BODY_32bit.tif GLOW_32bit.tif "$D/v8final" "$D/v8nomet3" "$S/2.5_…16bit_PS版.tif" "$S/2.6_…16bit_PS版.tif"
# 尼康：77 颗逐颗清理 + 同一条曲线（原有 45 颗按记录的轨迹线分开，新增 32 颗用原始小块）
$PY nikon_meteors_curve.py "$W/nikon_meteors_E3"
$PY final_meteor_layers.py "$OUT2/定稿_E3_77颗" "$W/nikon_meteors_E3_body_f32.tif" "$W/nikon_meteors_E3_glow_f32.tif" "$D/nk13_v5" "$D/nk13nomet3" \
    "$O/6_流星层_尼康+索尼_16bit_PS版.tif" "$W/nikon_view2_extra_meteors_16bit.tif"
```

`final_meteor_layers.py` 只写新文件夹里的新 PSD，不会改已有的 PSD。
