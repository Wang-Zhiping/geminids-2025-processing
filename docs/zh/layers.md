[English](../layers.md) · **中文**

# 分层输出：Photoshop 只在最后才用

[← 首页](index.md)

前面的所有步骤——堆栈、抠出山体、拼接、套用调色曲线、合成、拆分成图层、写出 PSD——都由 Python 完成。结果是一个分层的 PSD，打开后如下图；蒙版、曲线或流星的强度随后可以在 Photoshop 里微调。这一页说明每个图层里是什么，各图层按什么运算叠成最终画面、这一点是怎样检查的（差值在 $$10^{-7}$$ 量级），流星下面的天空是怎样不靠修补得到的，每颗流星的亮度是怎样定的（峰值亮度约 30× 的跨度被映射到一条设计出来的曲线上），以及 16-bit 和 32-bit 文件是怎样存的。调色本身由作者在 Photoshop 里完成；脚本只是复现它、拆分它。

![Photoshop 中的分层 PSD](../images/15_psd_layers.png)

| 图层（从上到下） | 混合模式 | 内容 |
|---|---|---|
| 地景，已抠出（透明） | 正常 | 山体，带自己的 alpha |
| 地景，完整（备用） | 正常，隐藏 | 供手工重新抠图用 |
| 流星柔光，黑底 | 线性减淡（添加） | 流星周围柔和的光晕 |
| 流星，黑底 | 线性减淡（添加） | 流星本体 |
| 不含流星的星空 | 正常 | 星空；星点向地平线方向渐弱，地平线辉光 |

| 不含流星的星空 | 流星 |
|---|---|
| ![星空](../images/12_layer_sky.jpg) | ![流星](../images/13_layer_meteors.jpg) |

## 各图层怎样叠起来

所有图层里存的都是面向显示的数值，范围 $$[0, 1]$$（已经过拉伸和调色曲线）。设 $$S$$ 是不含流星的星空，$$M$$ 是流星图层，$$Q$$ 是流星柔光，$$D$$ 是地景，$$\alpha$$ 是它的 alpha（山上为 1，天空处为 0；不预乘）。线性减淡（添加）是把图层加到它下面的内容上，到白为止；带 alpha 的正常图层就是 Porter 和 Duff（1984）的“over”运算。所以 PSD 的图层叠出来的画面是

$$ C_\mathrm{PSD} = \alpha\, D + (1 - \alpha)\, \min\left( 1,\ S + M + Q \right) . $$

`landscape/final_meteor_layers.py` 用同样的五个数组这样算出最终画面：

$$ C = \operatorname{clip}\!\left( \alpha\, D + (1 - \alpha)\,(S + M + Q),\ 0,\ 1 \right) . $$

凡是 $$S + M + Q \le 1$$ 或 $$\alpha \in \{0, 1\}$$ 的地方，两者一致。只有在过曝的流星核心穿过山体羽化边缘的地方才可能不同，差别最多为 $$(1 - \alpha)\,(S + M + Q - 1)$$；这个差别没有测量。

检查各图层能否叠回最终画面，用的是所有像素、所有通道上的最大绝对差：

$$ \Delta = \max \left\lvert\, \alpha\, D + (1 - \alpha)\,(S + M + Q) - C \,\right\rvert . $$

| 脚本 | 比较的是什么 | $$\Delta$$ |
|---|---|---|
| `landscape/export_layers.py` | 地景叠在天空上，对比 `compose_v3.py` 的合成结果 | 会打印；数值没有记录 |
| `landscape/export_split_layers.py` | 不含流星的星空 + 流星 + 地景，对比合成结果 | 会打印；数值没有记录 |
| `landscape/export_split_meteor_glow.py` | 星空 + 两个流星图层 + 地景，对比合成结果（“all layers vs final: max diff”） | $$10^{-7}$$ 量级（`landscape/README.md`） |
| `landscape/final_meteor_layers.py` | — | 不打印检查结果：$$C$$ 就是按上面的式子从各图层算出来的，所以裁切之前 $$\Delta = 0$$ 是由构造保证的 |

这些数字针对的是浮点数组。16-bit 文件和 PSD 把每个图层量化到 1/65535 的步长；16-bit 图层叠回去的误差没有测量。

各图层的来历。$$D$$ 和 $$\alpha$$ 来自 `landscape/compose_v3.py`（见[地景与合成](landscape.md)）。合成用完全相同的设置跑两遍，一遍用调好色、里面带着早先流星的天空（$$S_\mathrm{old}$$），一遍用不含流星的天空（$$S_\mathrm{new}$$）。交付的星空只在原来有流星的地方用后者：

$$ S = (1 - m)\, S_\mathrm{old} + m\, S_\mathrm{new}, \qquad m = G_3 * \operatorname{dilate}_{11}\!\left( z > 0.004 \right) , $$

其中 $$z$$ 是早先各流星图层、各通道的最大值，膨胀用 11 × 11 px，高斯核 $$\sigma$$ = 3 px。$$M$$ 和 $$Q$$ 是新做的流星图层和柔光图层（见“流星的亮度曲线”一节）。

## 星空和流星是怎样分开的

`landscape/split_sky_meteors.py`。

流星下面的星空不是修补填充出来的。星空和流星在原始数据里就是两个独立的堆栈，所以不含流星的星空本来就有；它缺的是作者在 Photoshop 里给合并图做的那套调色。设 $$P$$ 是不含流星的原始星空图层，$$F$$ 是调过色、带着流星的合并图。在没有流星的像素上，调色相当于每个通道 $$c$$ 一条影调曲线，脚本把它测出来：把 $$P_c$$ 分成 2048 个区间（只用像素数多于 20 的区间），取每个区间里 $$F_c$$ 的均值，插值后用滑动最大值强制单调。一条曲线表达不了的部分（Photoshop 文件里的图层蒙版和渐变），由一个平滑的局部偏移来承担：

$$ \hat F_c = f_c(P_c) + \frac{G_{25} * \left[ w\, (F_c - f_c(P_c)) \right]}{G_{25} * w} , $$

其中 $$w$$ 在没有流星的像素上为 1，其余为 0。流星以外的地方直接使用调色后的画面；原来有流星的地方，换成过了曲线的原始星空，边缘羽化：

$$ S_\mathrm{sky} = (1 - t)\, F + t\, \hat F, \qquad t = G_3 * \operatorname{dilate}_{7}\!\left( z > 0.004 \right) . $$

有一个坑值得记下来。流星区域里试过两种取法：

| 流星区域内的取法 | 结果 |
|---|---|
| 取调色后的画面和过了曲线的原始星空中*较暗*的那个，$$\min(F, \hat F)$$ | 每颗流星外面套着一圈暗边：调色后的画面在许多轨迹旁边有一条略暗的带子，取最小值就把它保留了下来 |
| 取过了曲线的原始星空 $$\hat F$$，加羽化（采用） | 暗边消失 |

自动检查没有发现这圈暗边；是作者用 100 % 看出来的。它修正前后的深度没有测量。脚本会打印曲线在无流星像素上的残差（均值和第 99 百分位）；这些数值没有记录。

用到的设置：

| 设置 | 取值 | 在哪里设 |
|---|---|---|
| 曲线的分辨率 | 2048 个区间，每个区间 > 20 个像素 | `N`，`ok` |
| 局部偏移 | 高斯，$$\sigma$$ = 25 px | `GaussianBlur(…, 25)` |
| 流星区域 | 图层数值 > 0.004，膨胀 7 × 7 px | `zone` |
| 羽化 | 高斯，$$\sigma$$ = 3 px | `t` |
| 最终画布上的流星区域 | > 0.004，膨胀 11 × 11 px，$$\sigma$$ = 3 px | `landscape/final_meteor_layers.py`，`m` |

## 流星的亮度曲线

`landscape/sony_meteor_brightness_variants.py`、`landscape/meteor_tidy.py`、`landscape/nikon_meteors_curve.py`。

115 颗流星真实的峰值亮度跨度约为 30×。经过与星空相同的拉伸后，这个跨度缩到不足 2×，最亮的四分之一还会过曝成白色：每颗流星看起来都一样。完全线性的话，大多数又暗得看不见。做过的变体有：

| 变体 | 流星亮度的映射 | 结果 |
|---|---|---|
| 与星空相同的拉伸 | 对像素做 $$\operatorname{asinh}(30 x) / \operatorname{asinh} 30$$ | 峰值的跨度不足 2×；最亮的四分之一过曝；看起来都一样 |
| A，线性 | 整体缩放像素，使峰值亮度位于第 90 百分位的那颗流星刚好到白 | 真实的比例（约 30×）；大多数流星暗得看不见 |
| B | A 取 0.6 次幂 | 轻度压缩；没有选用 |
| C | A 取 0.4 次幂 | 压缩更多；没有选用 |
| 设计曲线，第一版 | 每颗流星整体缩放；峰值落在 $$0.30 + 0.95\, t^{0.8}$$；柔光用两个模糊半径 | 先后顺序保留，跨度约 4×；柔光有一圈亮边加一段平台；后来改成让暗流星更暗 |
| 设计曲线，定稿（采用） | 峰值落在 $$0.08 + 1.17\, t^{1.5}$$；每条轨迹都清理过；柔光用四个模糊半径 | 先后顺序保留；最暗的仍然暗，最亮的略微过曝、看起来更粗 |

30× 和 2× 这两个数字来自本页的上一版，4× 来自脚本里的一条注释；定稿曲线的跨度没有记录。在这些变体之间怎么选，是作者凭眼睛定的。

最终的曲线作用在每颗流星自己的峰值上。设 $$p_i$$ 是第 $$i$$ 颗流星以线性单位计的峰值（先做 $$\sigma$$ = 1.5 px 的高斯模糊，再取亮度的第 99.9 百分位），$$a_5$$、$$a_{97}$$ 是全部流星的 $$\ln p$$ 的第 5 和第 97 百分位。那么

$$ t_i = \operatorname{clip}\!\left( \frac{\ln p_i - a_5}{a_{97} - a_5},\ 0,\ 1.15 \right), \qquad T_i = T_\mathrm{lo} + (T_\mathrm{hi} - T_\mathrm{lo})\, t_i^{\,q} = 0.08 + 1.17\, t_i^{1.5} , $$

流星图层就是清理过的各颗流星之和，每颗都整体缩放到峰值为 $$T_i$$：

$$ M = \sum_i T_i \cdot \operatorname{tidy}\!\left( x_i / p_i \right) . $$

- 每颗流星**作为一个整体**缩放；它沿轨迹的亮度轮廓保持拍到时的样子（自然地渐细）。流星之间的先后顺序得以保留。最亮的那些流星 $$T > 1$$（在第 97 百分位处 $$T = 1.25$$），会略微过曝。
- 每条轨迹都经过清理（`tidy`）：只留沿轴线的细芯（按到轴线的距离 $$d$$，轮廓为 $$\exp[-(d / 1.8 \sigma_c)^4]$$，$$\sigma_c$$ 在 1.6 到 3.2 px 之间）；去掉低于其峰值 5 % 的部分（从 5 % 到 15 % 平滑过渡）；颜色取自一份用 $$\sigma$$ = 3 px 模糊过的副本，所以没有像素尺度的彩色杂边。如果一块东西短于 45 px，或者长度不到宽度的 6 倍，就当作“不是轨迹”剔除。
- 柔光由 $$\Gamma = \sum_i T_i \cdot \operatorname{clip}(M_i, 0, 1)^{2.2}$$ 做出来（$$M_i$$ 是缩放后的第 $$i$$ 颗流星），所以它随亮度增强；再用四个模糊半径按递减权重相加，所以衰减均匀：

$$ Q = 0.42 \cdot \operatorname{clip}\!\left( 1.6 \sum_{j=1}^{4} w_j\, G_{\sigma_j} * \Gamma,\ 0,\ 1 \right)^{1/1.5}, \qquad (w_j, \sigma_j) = (0.40,\ 2),\ (0.30,\ 5),\ (0.20,\ 12),\ (0.10,\ 28\ \text{px}) , $$

第一版用的是两个半径，$$0.6\, G_3 + 0.4\, G_{10}$$。

用到的设置：

| 设置 | 第一版 | 定稿 | 在哪里设 |
|---|---|---|---|
| $$T_\mathrm{lo}$$ | 0.30（默认） | 0.08 | 环境变量 `TLO` |
| $$T_\mathrm{hi}$$ | 1.25 | 1.25 | 常数 `T_HI` |
| 指数 $$q$$ | 0.8（默认） | 1.5 | 环境变量 `TPOW` |
| 计算 $$t$$ 用的百分位 | 第 5、第 97 | 第 5、第 97 | `a5`，`a97` |
| 逐条清理轨迹 | 关 | 开 | `CLEAN=1` |
| 柔光 | 2 个半径（3、10 px） | 4 个半径（2、5、12、28 px） | `GLOW=even` |
| 流星数 | 115（Sony） | 115（Sony），77（Nikon：45 + 32） | — |

![左：与星空相同的拉伸；右：设计的曲线](../images/18_meteor_curve.jpg)

*左：与星空相同的拉伸（75 颗流星）。右：设计曲线的第一版（115 颗流星）。*

![作为对比的线性和两种 gamma](../images/14_meteor_brightness.jpg)

*作为对比：线性（A）和两种 gamma（B、C）。*

## 文件格式

每个图层单独写成 TIFF，所有图层再合写成一个 PSD。

| 文件 | 内容 | 编码 |
|---|---|---|
| `…_16bit.tif` | 一个图层；地景是 RGB 加不预乘的 alpha | $$\operatorname{round}(65535 \cdot \operatorname{clip}(v, 0, 1))$$，zlib |
| `…_32bit.tif` | 同一个图层的 float32 版本 | 见下文 |
| `最终合成_分层.psd` | 本页开头表格里的五个图层，加上合并后的画面 $$C$$ | 每通道 16 bit，RGB，不压缩，用 `pytoshop` 写出 |
| `最终合成.jpg` | 合并后的画面 | 8 bit，JPEG 质量 95 |

`landscape/final_meteor_layers.py` 只写进新文件夹，从不写进已有的 PSD：作者是在交付的 PSD 里调色的，重跑一遍不能把那些工作覆盖掉。

*32-bit 浮点。* Photoshop 把 32-bit 浮点 TIFF 当作线性光，显示时自己再做一次编码。所以拉伸过的（面向显示的）数值 $$v$$ 如果原样存进去，看起来会发灰。要显示成本来的样子，就得存 sRGB 解码后的值：

$$ v_\mathrm{lin} = \begin{cases} v / 12.92 & v \le 0.04045 \\ \left( (v + 0.055) / 1.055 \right)^{2.4} & v > 0.04045 \end{cases} $$

对于叠在底图 $$S$$ 上的加性图层 $$d$$，解码后的图层是 $$\max\!\left( \operatorname{dec}(\operatorname{clip}(S + d, 0, 1)) - \operatorname{dec}(S),\ 0 \right)$$，这样在线性光下底图加图层得到的是同一幅画面。各脚本在这一点上的做法不一样：

| 脚本 | 写进 32-bit 文件的数值 | 在 Photoshop 里 |
|---|---|---|
| `pipeline/deliver_look.py`（天空的交付文件） | sRGB 解码后的值，大于 1 的保留 | 显示正确 |
| `research/final_layers/layers_out.py`、`layers_by_camera.py`（加性的流星图层） | 按上式解码后的差值 | 显示正确 |
| `landscape/final_meteor_layers.py`（定稿） | 天空和合成图做 sRGB 解码；流星本体和柔光按上式存解码后的差值（`landscape/f32tiff.py`） | 显示正确；天空 + 本体 + 柔光在线性光下相加，与面向显示的和相差不超过 1.8 × 10⁻⁷（三个定稿都是） |
| `landscape/make_psd.py`、`export_layers.py`、`export_split_layers.py`、`export_split_meteor_glow.py`、`add_meteor_glow.py`（较早的版本） | sRGB 解码，每层各自解码 | 每个文件单独看显示正确；图层相加只有在 16-bit 文件里才精确 |

2026 年 12 月 11 日之前，`landscape/` 里的脚本把面向显示的数值未经解码直接写入，这些 32-bit 文件在 Photoshop 里发灰。定稿已用新文件名重写（`…_32bit_修正.tif`）；16-bit 文件和 PSD 一直不受影响。

在 Photoshop 里工作，应该用 `landscape/` 这些脚本输出的 16-bit 文件和 PSD；它们的 32-bit 文件是各图层的数值副本。

## 这一页没有解决的问题

- 调色曲线是从作者的 Photoshop 结果里测出来的。它们复现那个观感，本身不含任何判断。
- 原有的 45 颗流星已经合并在调好色的 Nikon 天空里，其中若有重复，这套流程去不掉（`landscape/README.md`）。
- 没有测量的：暗边的深度，调色曲线的残差，16-bit 量化之后叠回去的误差，以及过曝的流星落在山体边缘时 $$C_\mathrm{PSD}$$ 和 $$C$$ 的差别。
- 流星亮度曲线是设计出来的观感。它保留的是流星之间的先后顺序，不是真实的亮度比。

完整命令见 `landscape/README.md`（中文）。其他脚本：`landscape/export_split_layers.py`、`landscape/export_split_meteor_glow.py`、`landscape/add_meteor_glow.py`。

## 参考资料

- Porter, T., Duff, T. (1984). Compositing digital images. *Computer Graphics (Proceedings of SIGGRAPH '84)*, 18(3), 253–259.
- Lupton, R., Blanton, M. R., Fekete, G., Hogg, D. W., O'Mullane, W., Szalay, A., Wherry, N. (2004). Preparing red-green-blue images from CCD data. *Publications of the Astronomical Society of the Pacific*, 116, 133–137.
