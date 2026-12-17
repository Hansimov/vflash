# 从原片的一次动作到可交付的镜头

先用 CPU 跑通下面的三秒选段。你会得到一段可交给模型的视频、能定位到原片时刻的 PNG 和一段裁掉补边的预览。这个往返只检查画面和声音。真正改画面时，把第四步的输入换成 [Remake 的输出](./remake#prepared-edit)。

## 1 选一段没有切镜的动作

准备 FFmpeg 和 FFprobe。下面的命令安装带选帧依赖的发行包，并生成一段五秒钟的有声测试素材。也可以换成自己的 H.264 MP4。

```bash
python -m pip install "vflash[remake-client] @ https://github.com/Hansimov/vflash/releases/download/v0.39.0/vflash-0.39.0-py3-none-any.whl"
ffmpeg -v error -n -f lavfi -i testsrc2=size=640x360:rate=30:duration=5 -f lavfi -i sine=frequency=440:duration=5 -c:v libx264 -pix_fmt yuv420p -c:a aac source.mp4
python -m vflash.media.remake_footage prepare source.mp4 prepared --width 512 --height 512 --start 1 --duration 3 --soundtrack preserve
```

起点相对第一帧画面，选段含起点、不含终点。非整帧切入会取当时正在显示的画面。保留同一目录下的 `window.mp4` 和 `window.json`。文件摘要能识别错配的同尺寸片段。再次运行请换一个新目录。

| 要核对的量 | 本例的结果 | 用途 |
| --- | --- | --- |
| 原片区间 | 1 至 4 秒 | 从原片对齐动作和声音 |
| 可见画面 | 512 × 288，左上角在 (0,112) | 旋转和像素宽高比先换算到显示画面 |
| 内容 | 24 fps，共 72 帧 | 有效帧号是 0–71 |
| 模型输入 | 512 × 512，共 90 帧 | 最后 18 帧重复末帧，声音补静音 |
| 最终交付 | 512 × 288，共 72 帧 | 去掉补边和重复尾帧 |

单个模型窗口为 90–345 帧，长度符合 `5 + 17k`。超过 14.375 秒时按镜头拆开，保留各自的回执。音轨延迟开始时，前段保留静音。源片没有音轨时选 `--soundtrack silent`。

## 2 选择一到四个位置 {#positions}

在下面四条命令里选一条。每条命令会创建自己的目录，方便对比。

```bash
python -m vflash.media.remake_footage frames prepared/window.mp4 events --receipt prepared/window.json --events 18 43
python -m vflash.media.remake_footage frames prepared/window.mp4 suggested --receipt prepared/window.json --auto
python -m vflash.media.remake_footage frames prepared/window.mp4 exact --receipt prepared/window.json --frames 43 0 71
python -m vflash.media.remake_footage frames prepared/window.mp4 clock --receipt prepared/window.json --source-times 2.25 1
```

| 选择 | 什么时候用 | 本例如何读 |
| --- | --- | --- |
| `--events` | 已看到某个关键动作，还要保留开头和结尾 | 得到 0、18、43、71。超过两处内部动作时，比较剩余动作与相邻已选画面的差异 |
| `--auto` | 先看哪些画面值得重绘 | 每六帧查看缩略图，寻找持续、局部可见而且不同于首尾的变化。静态镜头可以只返回首尾 |
| `--frames` | 已知精确位置，或还要留名额给独立商品图 | 按 43、0、71 的顺序写清单 |
| `--source-times` | 导演在原片上标了秒数 | 2.25 秒减去切入点 1 秒，在本窗口是第 30 帧。两个时刻落到同一帧会报错 |

自动选择看不懂物体身份、接触或对白。快速亮起的指示灯、被遮挡后重新出现的标志、手表跳秒等细小变化容易漏掉。缩略图只用于选择时间，实际 PNG 来自原始分辨率的模型窗口。剪切点、上一段生成的历史帧和重复尾帧都不应该进入候选区间。

## 3 从选帧进入模型

先打开 `events/frames.json`，逐张查看同目录中的 PNG。保留整幅 512 × 512 画布，包括黑边。在副本上只画需要替换的内容。

- **影视后期**。给快速通过隧道的列车转场灯改色。选灯亮起、列车遮挡和灯重现的时刻。比较随镜头移动的反光，听车轮声是否仍在接缝处响起。
- **商品展示**。给正在拉开抽屉的收纳盒换面板材质。先看把手、接缝和标识。为独立材质照片留一个名额时，显式指定三个关键位置。

用回执的 `model_frames` 设置 `RemakeRequest.frames`。将已画好的全景图绑定到清单中的 `frame`，独立外观图不带帧号。两种图合计至多四张。按[图像和声音的绑定方式](./remake)生成一个完整窗口。

## 4 导出并核对声音 {#delivery}

先把准备好的原片当作模型输出，验证从头到尾的时间。正式导出时只要替换 `finish` 后面的第一个文件名。

```bash
python -m vflash.media.remake_footage finish prepared/window.mp4 review.mp4 --receipt prepared/window.json --original-audio prepared/window.mp4
ffprobe -v error -show_entries stream=codec_type,width,height,nb_frames,duration -of json review.mp4
```

用 `--original-audio` 可以给无声或声音损坏的模型输出还原同一窗口的声音。省略该参数时，从模型输出读取回执要求的音轨。程序检查解码后的连续采样，遇到时间缺口会中止。静音本身是有效的采样。旧版独立回执仍能检查几何和时长，只有带摘要的回执可以确认原片身份。

听首尾两个节拍，在未提供参考图的位置暂停，核查遮挡、反射、文字和动作连续性。保留中间原件。再次编辑时重新准备刚交付的片段，不能沿用上一轮的帧号。

### 配乐或解说

下面假定新音轨从零开始，至少与画面等长。保留原视频流，用新文件从第一步开始。

```bash
ffmpeg -n -i source.mp4 -i narration.wav -map 0:v:0 -map 1:a:0 -c:v copy -c:a aac -shortest narrated.mp4
```

### 完整保留短片的 AAC 数据包

使用 0.36.1 或更高版本准备一条完整的短片。原片的画面和 AAC 都要从零开始，时长精确一致，且刚好落在24 fps 的帧边界上。即使模型需要在尾部补帧，也能从原始文件直接复制声音。以上面的五秒测试片为例。

```bash
python -m vflash.media.remake_footage prepare source.mp4 full --width 512 --height 512
python -m vflash.media.remake_footage finish full/window.mp4 master.mp4 --receipt full/window.json --original-audio source.mp4
```

当回执含有 `original_aac_source_sha256` 时，给 `--original-audio` 指定准备时使用的原文件。成功复制时，返回的 `audio_delivery` 为 `source_aac_copy`。程序核对文件身份和解码采样的连续覆盖。剪过的素材、起音延迟、声画时长不等或旧回执请使用配对的 `window.mp4`，按选段对齐和编码声音。换成实际的模型输出时只替换 `finish` 后的第一个文件。

## 画面和声音分开验收

选段开始于两张画面之间时，首帧取这一刻还在屏幕上的画面。后续画面每隔 1/24 秒在同一原片时间轴上取样。以每秒 25 帧的原片为例，选段从 0.039 秒开始时首帧仍是第 0 帧，从 0.040 秒开始才是第 1 帧。选段结束时刻不属于结果。

只要模型输出恰好占满全部有效画面，就有机会避免再次有损压缩。下面用一个完整的 90 帧短片演示。用准备好的视频充当模型输出，可以独立检查交付逻辑。

```bash
ffmpeg -n -v error -f lavfi -i testsrc2=size=640x480:rate=24:duration=3.75 -f lavfi -i sine=frequency=520:sample_rate=48000:duration=3.75 -c:v libx264 -pix_fmt yuv420p -c:a aac take.mp4
python -m vflash.media.remake_footage prepare take.mp4 work90 --width 640 --height 480
python -m vflash.media.remake_footage finish work90/window.mp4 ready.mp4 --receipt work90/window.json --original-audio take.mp4
```

查看回执中的两个独立字段。

- `picture_delivery=model_h264_copy` 表示完整、无裁边的逐行 8 位 4:2:0 H.264 画面通过时钟检查，复用模型视频包。需要去除尾帧、裁边或拼接时，画面经过过滤并重新编码。
- `audio_delivery=source_aac_copy` 表示原声取自与准备回执匹配的完整 AAC 原件。静音或需要对齐的音轨独立处理。

这两个字段只在对应路径生效时返回。接入真实模型时，将 `finish` 之后的第一个视频换成同画布、同帧数的模型结果。检查完成文件的首尾、快速运动和短暂遮挡。直接复用压缩包只能保留已有画面，无法恢复生成时丢失的笔画。


## 在第一次编码前裁出正片 {#one-encode}

以第 1 步为例，模型看见 512 × 512 的 90 帧。需要交付的只有从纵坐标 112 开始的 512 × 288 共 72 帧。对单个完整镜头，保留全尺寸输入和引导图，把下列选择交给[推理请求](./remake#prepared-edit)。

```python
import json
from dataclasses import replace
from pathlib import Path
from vflash.media.remake_window import Window

window = Window.read(json.loads(Path("prepared/window.json").read_text()))
assert window.visible.shape == (512, 288, 72)
request = replace(request, soundtrack="silent", visible_picture=window.visible)
```

使用含 ImageCropV2 和 ImageFromBatch 节点的运行时。仅在有边距或补尾时才分别需要它们。采样和解码保持不变，保存的无声视频只含正片。将生成结果另存为 take-visible.mp4 后执行下列命令。

```bash
python -m vflash.media.remake_footage finish take-visible.mp4 final.mp4 --receipt prepared/window.json --visible-picture --original-audio prepared/window.mp4
ffprobe -v error -show_entries stream=codec_type,width,height,duration,nb_frames -of json final.mp4
```

确认 `picture_delivery=model_h264_copy`，并核对第 0、71 帧和声音。裁切发生在像素仍未压缩时。画面包复用依旧需要通过格式与时钟检查。完整输出保留原方式，勿对其加此开关。仅凭尺寸不能判断内容，保留原请求、窗口和完成记录。运行[方块示例](./remake#visible-picture)可验证恢复。

## 计算需要解码的范围 {#temporal-decode}

H3 每处理一组时间位置，前 17 帧可以写出，余下 5 帧要与下一组的开头混合。只有真正到达完整窗口末尾才能直接写出这 5 帧。若只想取 39 帧，解码两组恰好产生 39 帧，但最后几帧还缺少后一组的贡献。多保留一组，解码后再裁到 39 帧。

| 正片帧数 | 解码使用的时间位置 | 解码帧数 |
| --- | ---: | ---: |
| 1–17 | 7 | 22 |
| 18–34 | 12 | 39 |
| 35–51 | 17 | 56 |
| 52–68 | 22 | 73 |
| 69–90 | 27 | 90 |

用下面的代码检查 90 帧窗口。两个选项独立生效，都要求单个窗口、单独处理声音，并启用 `visible_picture`。

```python
from dataclasses import replace
from vflash.pipeline.remake_delivery import DecodeSpan

plan = DecodeSpan(model_frames=90, visible_frames=39)
assert (plan.tokens, plan.decoded_frames) == (17, 56)
request = replace(request, soundtrack="silent", visible_picture=window.visible,
                  decode_visible_prefix=True, visible_encoding="detail")
```

- `decode_visible_prefix=True` 只缩短视频解码。采样、模型参考和声音条件保持完整。节点在执行时核对时间分块和张量形状，不匹配时沿用完整解码。可节省的时间取决于未使用的分块数量。
- `visible_encoding="detail"` 使用有界的帧并行 H.264 编码，快速预设、CRF 17、8 位 sRGB 和 4:2:0 采样。适合在首次压缩时保留商品刻字、细线和纹理，文件可能增大。它需要服务环境的 PyAV 和 libx264。已有压缩失真和模型改错的文字无法靠提高码率修复。
- 默认采用完整解码和 `"standard"` 编码。恢复已执行的任务时沿用原参数。比较实现时先核对编码前的画面和原始音轨，单看两个 MP4 的哈希值无法区分采样、解码和压缩差异。
