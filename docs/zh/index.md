[English](../index.md) · **中文**

# 双子座流星雨 2025：天空、流星和雪山

2025 年 12 月 13/14 日夜间，两台相机，固定三脚架。从 RAW 原片到最终的 Photoshop 分层文件，全部用 Python 处理。**Photoshop 只在最后一步才打开。**

![Nikon 视角](../images/11_final_nikon.jpg)

*Nikon 视角：77 颗流星，下方是 Nikon 自己拍的山。天空、流星和地景分别处理，再合成到一起。*

## 阅读

| 页面 | 内容 |
|---|---|
| **[数字汇总](summary.md)** | 相机和参数、拍了多少张、累计曝光多长、多少颗流星 |
| **[天空处理流程，一步一步](pipeline.md)** | RAW 解码、热像素、用夜空本身求暗角、相机模型、用星点标定镜头、对齐、堆栈、颜色、背景、用 Richardson–Lucy 消除星点蓝圈、缩星 |
| **[流星](meteors.md)** | 检测和人工复核、怎样把流星从单张里抠出来、亮度曲线、逐条清理流星轨迹、辉光——以及哪些办法没走通 |
| **[地景与合成](landscape.md)** | 地面堆栈、抠出山体、把山接到天空上（星点渐隐、地平线辉光）、山的影调、哪些留给了 Photoshop |
| **[抠山，以及怎么让 agent 来抠](matting.md)** | 分割方法的细节、白边从哪里来、怎样让 AI agent 自己发现并修掉白边 |
| **[分层输出](layers.md)** | 交付的 PSD 里有什么；Photoshop 只在最后才用 |

代码：[github.com/Wang-Zhiping/geminids-2025-processing](https://github.com/Wang-Zhiping/geminids-2025-processing)

给 AI agent 用的指南：[AGENTS.md](https://github.com/Wang-Zhiping/geminids-2025-processing/blob/main/AGENTS.md)——怎样用这套流程处理另一次拍摄。

## 如实说明

- 天空的调色最初是在 Photoshop 里手工做的；Python 测出这些曲线再照样施加。重跑一遍不需要 Photoshop，但画面的观感是人定的。
- Nikon 那张图的山谷里，约 500 px 高的天空是从上方借星点纹理补出来的。
- Nikon 那张图的 77 颗流星里，有 22 颗是 Sony 拍到的，通过星点对齐投影到 Nikon 的视角里。
- 仓库里只有代码和小幅示意图，没有原始数据。
