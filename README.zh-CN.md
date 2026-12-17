# Vflash

使用 PyTorch 和 Triton 的 MiniMax H3 音视频推理引擎。可以从文字或参考图生成带声音的 MP4、编辑源视频，或将推理会话集成到自己的服务中。

[English](README.md) · [中文文档](https://hansimov.github.io/vflash/zh/) · [下载 0.39.0](https://github.com/Hansimov/vflash/releases/tag/v0.39.0)

**给短镜头留足过渡帧。** [运行 39 帧示例](https://hansimov.github.io/vflash/zh/guide/remake#short-take)。保留完整的 90 帧动作条件和采样，按 H3 的交叠关系解码 56 帧，保存前 39 帧，再接回原声。

## 从任务开始

| 目标 | 入口 | 结果 |
| --- | --- | --- |
| [文字或图像生成视频](https://hansimov.github.io/vflash/zh/guide/complete-pipeline) | H3Pipeline / CLI | MP4 |
| [编辑源片](https://hansimov.github.io/vflash/zh/guide/remake) | Remake | 编辑后的视频与恢复凭据 |
| [选取人物或场地参考](https://hansimov.github.io/vflash/zh/guide/remake#reference-view) | CPU 与 Pillow | 同一区域的图像编辑输入、视频外观输入及回执 |
| [使用 Pika 资源生成](https://hansimov.github.io/vflash/zh/guide/pika-flex) | PikaAVRuntime | 视频与指定配方生成的音轨 |
| [部署条件包推理服务](https://hansimov.github.io/vflash/zh/reference/http-api) | HTTP | 原生音视频潜变量 |

## 先检查一段动作

已有 H.264 素材时，可先在 CPU 上选取镜头、检查画幅和声音。下面的示例取前三秒，标记第 18 和 43 帧的动作，并保留首尾两帧。原片需要至少三秒且带声音。运行前按下方说明安装软件包，并准备 FFmpeg 和 FFprobe。

```sh
python -m vflash.media.remake_footage prepare take.mp4 cut --width 960 --height 544 --duration 3
python -m vflash.media.remake_footage frames cut/window.mp4 plates --receipt cut/window.json --events 18 43
```

打开 `plates/frames.json` 和四张 PNG 确认时刻。只修改画面中需要替换的部分。保留画布尺寸，按原帧号把改好的图片交给 [Remake](https://hansimov.github.io/vflash/zh/guide/remake)。[如何自动选帧、还原原声和检查尾帧](https://hansimov.github.io/vflash/zh/guide/source-window)

## 安装与选卡

```sh
python -m pip install https://github.com/Hansimov/vflash/releases/download/v0.39.0/vflash-0.39.0-py3-none-any.whl
vflash doctor
```

[安装与检查](https://hansimov.github.io/vflash/zh/guide/getting-started) · [显卡与显存要求](https://hansimov.github.io/vflash/zh/guide/profiles) · [版本变化](https://hansimov.github.io/vflash/zh/reference/releases)

代码采用 Apache-2.0。模型和适配器分别适用上游条款。[许可与致谢](https://hansimov.github.io/vflash/zh/reference/license)
