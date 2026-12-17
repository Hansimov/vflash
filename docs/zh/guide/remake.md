# 编辑源视频窗口

已有镜头提供动作与节奏时，选用 Remake。场景或商品表面修改使用 `edit`，主体替换使用 `swap`。应用负责选择对象，并准备与源片时刻对应的参考图。

录屏、手机实拍或非 24 fps 素材可直接按[准备源片与导出成片](./source-window)处理。保存准备凭据，编辑完成后用它移除模型补帧和画布补边。

## 先分清三种输入

一段窗内运动来自原片，指定时刻的样子来自重绘的完整画面，独立的外观照片描述材质或主体。三者各有自己的位置。把商品白底图钉在第零帧，会让模型在开头看到一整幅白底商品照。

[按动作选帧](./source-window#positions)可以先保留首尾，再补一到两个观察到的时刻。如果画面里有剪切，分镜处理。指定颜色或材质时，先检查未重绘区域的线条和反射，再启动推理。

## 将已解析的编辑交给引擎 {#prepared-edit}

先选定源片区间和编辑方式，再创建 `RemakeRequest`。把这些选择、源片窗口回执和成片一起保存。上层应用根据创作说明自动选路后，也可以按下表传入结果。

| 创作用途 | 引擎输入 |
| --- | --- |
| 用原片引导场景修改 | 设置 `mode="edit"`，传入归一化的源片窗口和修改描述，从这个窗口导出一帧。用 `RemakeReference(path)` 参考外观，需要固定开场姿态时再指定 `frame=0`。 |
| 参考商品材质或人物外观 | 传入不带帧号的 `RemakeReference`，提示词按元组中的顺序指认图片。已准备好的主体替换使用 `mode="swap"`。 |
| 在指定时刻使用已编辑图片 | 传入 `RemakeReference(path, frame=n)`，帧号使用归一化窗口的时钟。每个窗口合计最多四张图片。 |
| 跟随原片动作 | 先写带分镜编号的 H3 结构化编辑提示，再把源片中的动作和时刻写为 `RemakeMotionCue`，帧号同样从当前窗口首帧零开始计算。 |
| 剧本、转录稿或仅供分析的图片 | 根据观察写提示词，调用时只传入选作模型条件的素材。 |
| 保留原声或替换对白 | 成片合成沿用源片窗口的音频时钟。上传新台词时参见[录音与动作](#recorded-performance)和[说话人区间](#speaker-turns)。 |

用[已归一化的源窗口和回执](./source-window)导出首帧。

```bash
python -m vflash.media.remake_footage frames prepared/window.mp4 pins --receipt prepared/window.json --frames 0
```

解码交付文件，按源片窗口回执核对画面帧数和声轨。修改提示词或素材绑定时，使用新的执行目录。

## 准备执行环境

调用端安装 `remake-client` 扩展。按 [Viggle 固定版本说明](https://huggingface.co/Viggle/Viggle-Remake/blob/7e5be143702dd53b9154482de673b8519ed2d4d6/COMFYUI.md)单独配置本机 Comfy 环境，使用 ComfyUI 修订 `355cd6b14c92c19ac3188fe528e47a3f21ef5178`、所选模式的预合并 INT8 模型及原版 VAE，并在该环境注册 Vflash 条件节点。

```bash
git clone --branch v0.39.0 --depth 1 https://github.com/Hansimov/vflash.git
cd vflash
python -m pip install '.[remake-client]'
```

```python
from vflash.pipeline.remake_conditioning import NODE_CLASS_MAPPINGS
```

## 准备源片与目标帧

输入采用本地 H.264 MP4，时间基准为 24 fps、方形像素、零起点，画幅与声明一致。先校正旋转。只有该时刻完整的已编辑画面才可固定到指定模型帧；商品目录照片适合用作不绑定时刻的外观参考。需要保留音轨时应检查交付文件的实际音频流，静音使用 `silent`。


准备独立的人像或商品照片时，使用与视频相同的准备凭据。工具按照片的显示方向等比缩放，输出网格对齐的 PNG；同名输出会保留。

```bash
python -m pip install "Pillow>=13,<14"
vflash prepare-remake-appearance portrait.jpg portrait-view --receipt prepared/window.json --box 250 40 740 650
```

传入 `RemakeReference(Path("portrait-view/appearance.png"))` 可仅提供外观；对齐特定视频时刻的完整编辑画面仍使用 `frame=n`。0.30.0 支持在同一窗口分别绑定完整场景帧与独立外观图。

### 为人像或场地选择取景范围 {#reference-view}

选区图和模型参考图共用同一次解码得到的裁切像素。输出目录保存两张 PNG，记录中含各自的 SHA-256。

先按实际照片选择左、上、右、下边界，坐标在方向校正后的 0 到 1000 网格上。省略 `--box` 会使用全图。目标目录必须是新目录。将 `portrait-view/view.png` 交给图像编辑器，将 `portrait-view/appearance.png` 作为同一视频窗口的不定时外观参考。两者保留同一块原始像素。需要保留原片衣服时，框住脸和头发；选取场地时，保留足够的空间特征并查看边缘的旁人。

### 在同一镜头中比较几款商品

准备一次源视频窗口，就可以分别制作三条完整视频。每款使用自己的商品图、输出目录和执行目录，三条共用源片、画幅、帧数和种子。需要固定包在手中的位置时，为每款单独编辑对应的开场帧。

```bash
vflash prepare-remake-appearance tote.png tote-product --receipt prepared/window.json
vflash prepare-remake-appearance shoulder.png shoulder-product --receipt prepared/window.json
vflash prepare-remake-appearance flap.png flap-product --receipt prepared/window.json
```

下方的 Python 请求每次只传一款。例如第一款可以单独使用 `RemakeReference(Path("tote-product/appearance.png"))`，也可将它接在该款第零帧的完整目标图后。下一款使用独立的输出和执行目录。将商品图、请求和最终文件一起记录，中断恢复时便可取回对应款式。

三条成片使用同一份源片记录完成还原。停在相同时间，查看包型、提手与手指的接触位置。相同种子仍可能产生不同的手部动作和五金细节。

### 同一窗口使用场景帧与外观照片

例如为同一段商品介绍同时换人和换景，可以用第一个画面确定机位和场地，第二张照片单独提供人物外观。提示词中的图片编号按元组顺序排列。每个窗口最多四张图片。

```python
from pathlib import Path
from vflash.pipeline.remake import RemakeReference

references = (
    RemakeReference(Path("edited-opening.png"), frame=0),
    RemakeReference(Path("portrait-view/appearance.png")),
)
```

把这个元组传给下文的 `RemakeRequest(references=references, ...)`。每个指定帧号的画面都要与准备好的窗口尺寸完全一致，帧号从窗口第一帧的 0 开始。单独的人像或商品图保持自身构图。在场地照片中，现场人物也可能影响生成。若只需要布景，优先用空场照片。逐帧检查原片的动作、边缘人物及商品形状。

### 为四张参考图分配时刻

每张定时整帧图和每张独立外观照各占一个位置。一张人像照可以搭配开场、动作关键处和结尾三张整帧图。两张外观照可以搭配两个时刻。先看原片再选中间时刻，尤其留意商品短暂翻到另一面的位置。

[三秒选段示例](./source-window)的有效帧为 0–71。如果要展示的动作在第 35 帧，可以一起导出这三张底图。

```bash
python -m vflash.media.remake_footage frames prepared/window.mp4 action-pins \
  --receipt prepared/window.json --frames 0 35 71
```

在各自画布上编辑导出的 PNG。每一帧沿用**该时刻**的手势、接触点、机位和可见表面，三帧统一使用新身份或新材质。传入三张编辑图时分别填写它们的原帧号，人像照留空帧号。看片时也检查接触前后，特别留意两张定时图之间的动作。

可选参数 `keyframe_until` 是 0 到 1 之间的 sigma 阈值，默认 0.9。较低阈值让关键帧参与更多去噪步骤。它不会指定关键帧在视频中持续多少秒。


## 在换景中保住手中物件和短时图标

换背景时，先找一帧手和商品挡住旧背景的画面，在完整模型画布上编辑，再检查指尖、手中物件及接触点。对于短时贴纸，可以分别查看出现前、仍可见的后段和消失后的源画面，每个窗口最多选取四张有用的参考图。成片要同时核对出现和消失的时刻。

先用[源帧导出工具](./source-window)得到 `pins/frames.json`。把改好的 PNG 按原文件名存入 `edited/`。清单记录了真实帧号和原始顺序，下面生成的元组可直接传给后续请求的 `references`。

```python
import json
from pathlib import Path
from vflash.pipeline.remake import RemakeReference

pins = Path("pins")
edited = Path("edited")
references = tuple(
    RemakeReference(edited / row["file"], frame=row["frame"])
    for row in json.loads((pins / "frames.json").read_text())
)
```

原版 Remake 的一次请求支持两种方式：每张参考图都绑定帧号，或整组参考图都不绑定。只有商品照片时可用未绑定的外观参考；需要绑定时，先把该外观做到对应时刻的完整画面里。[原作者的提示说明](https://huggingface.co/Viggle/Viggle-Remake/blob/main/PROMPTING.md)解释了参考图、帧号与六段提示词如何配合。


<span id="extended-canvas-preview" aria-hidden="true"></span>

## 从零检查一个完整示例 {#motion-example}

在项目源码根目录安装 Remake 客户端，确保环境里有 FFmpeg 和 FFprobe。[示例脚本](https://github.com/Hansimov/vflash/blob/main/scripts/remake_example.py)在本机制作移动的红色方块和 440 Hz 纯音。准备阶段用 CPU 构建实际推理图，无需启动模型服务器。

```bash
python -m pip install ".[remake-client]"
python scripts/remake_example.py prepare motion
python scripts/remake_example.py inspect motion
```

将 `motion/input/window.mp4` 与三张金色方块目标图并排查看。时钟为每秒 24 帧，图片按输入顺序对应第 0、35、71 帧。480 × 480 的模型窗口包含 72 帧正片和 18 帧重复尾画面。种子固定为 42。模型不使用音频条件，输出无声。交付阶段从准备好的源片恢复原声。

实际生成时，将独占的本地 Remake 运行实例的输入和输出目录设为 `motion/input` 和 `motion/output`。以下代码由拥有该实例、能确认停止的应用调用。每次独立生成使用新目录。

```python
from pathlib import Path
from scripts.remake_example import run
from vflash.pipeline.remake_execution import LocalRemakeRuntime

run(Path("motion"), runtime=LocalRemakeRuntime(runtime_owner.endpoint),
    stop_runtime=runtime_owner.stop_and_confirm)
```

生成完成后可关闭运行实例。保留全部原始文件和目录。即使调用方未收到完成回包，也可从已完成记录离线恢复到新文件。

```bash
python scripts/remake_example.py recover motion --output gold.mp4
```

核对输出有 72 帧和一条音轨。源片、目标图、提示或模型输出变化都会使恢复失效。若完成状态未定，原调用方须先核对已记录的提交编号。恢复命令不会发起推理。

### 只保存观众会看到的部分 {#visible-picture}

准备另一个目录，保留前一个结果供核对。运行实例也要切到新目录的 input 和 output。

```bash
python scripts/remake_example.py prepare short --visible-picture
python scripts/remake_example.py inspect short --visible-picture
```

预览应显示 `model_frames=90`、`saved_shape=[480,480,72]`。按上面的方式启动推理，改用以下参数。

```python
run(Path("short"), runtime=LocalRemakeRuntime(runtime_owner.endpoint),
    stop_runtime=runtime_owner.stop_and_confirm, visible_picture=True)
```

```bash
python scripts/remake_example.py recover short --visible-picture --output short.mp4
ffprobe -v error -show_entries stream=codec_type,nb_frames,duration -of json short.mp4
```

成片包含 72 帧和三秒原声。输入与目标图仍按完整窗口准备。已有生成历史、需要模型生成声音，或需要完整窗口继续编辑时，沿用上面的完整输出。恢复时必须选择原来的方式，不能互换。详见[非正方形画面和单次编码](./source-window#one-encode)。

### 39 帧的动作需要解码多久 {#short-take}

在新目录试一个 1.625 秒的动作。先完成[运行环境](#准备执行环境)的安装，并在运行服务器的 Python 环境安装同一版 wheel。重启已加载旧版节点的进程。下面的准备和检查只使用 CPU。

```bash
python scripts/remake_example.py prepare closeup --short-take
python scripts/remake_example.py inspect closeup --short-take
```

检查三张图分别位于第 0、19、38 帧。`model_frames=90` 是条件与采样长度。`planned_decode_frames=56` 包含末段混合所需的后续信息。`saved_shape=[480,480,39]` 是磁盘上的交付尺寸。使用[完整示例](#motion-example)里已有的本地服务与停止回调。

```python
from pathlib import Path
from scripts.remake_example import run
from vflash.pipeline.remake_execution import LocalRemakeRuntime

receipt = run(Path("closeup"), runtime=LocalRemakeRuntime(runtime_owner.endpoint),
              stop_runtime=runtime_owner.stop_and_confirm, short_take=True)
```

```bash
python scripts/remake_example.py recover closeup --short-take --output closeup.mp4
ffprobe -v error -show_entries stream=codec_type,nb_frames,duration -of json closeup.mp4
```

恢复时沿用原目录、原始图片、参数和执行回执。核对 39 帧画面与覆盖 1.625 秒的声音，尤其看最后四帧。切换回原编码、改动有效帧数或重新生成目标图时，另建执行目录。

[计算解码范围，选择编码方式](./source-window#temporal-decode)

## 执行与恢复

把上一页的 `prepared/window.mp4` 和 `prepared/window.json` 放入 Comfy 的输入目录。在同一画布上制作首帧的目标图 `edited-opening.png`，将六段式 H3 编辑提示词保存为当前目录的 `prompt.txt`。下面的商品编辑会从准备凭据读取模型需要的帧数、画布和音轨。

下例需要由应用提供运行时所有者，负责停止并确认进程退出。每次执行使用新的记录目录。调用方重启后，可将原请求、目录及未更改的文件传给 `recover_completed_remake` 恢复已完成结果。若结果尚不确定，先按记录中的原执行 ID 核对。

使用上一页导出的 `frame-000.png` 制作开场目标图。需要固定另一时刻时，请把该张图与清单里的零基帧号配对。

```python
import json
from pathlib import Path
from vflash.pipeline.remake import RemakeReference, RemakeRequest
from vflash.pipeline.remake_execution import LocalRemakeRuntime, execute_remake

inputs = Path('/srv/remake/input')
window = json.loads((inputs / 'window.json').read_text())
request = RemakeRequest(
    source=inputs / 'window.mp4',
    prompt=Path('prompt.txt').read_text(),  # H3 六段式编辑提示词
    mode='edit', frames=window['model_frames'],
    width=window['width'], height=window['height'],
    references=(RemakeReference(inputs / 'edited-opening.png', frame=0),),
    soundtrack=window['soundtrack'], seed=0,
)

# runtime_owner 是应用已有的进程控制器
# stop_and_confirm() 结束本次运行，并在确认退出后返回 True
result = execute_remake(
    request,
    input_directory=inputs,
    output_directory=Path('/srv/remake/output'),
    execution_directory=Path('/srv/remake/executions/window-001'),
    runtime=LocalRemakeRuntime('http://127.0.0.1:8188'),
    stop_runtime=runtime_owner.stop_and_confirm,
    timeout_seconds=600,
    cancel_check=runtime_owner.cancelled,
)
print(result['artifact'], result['media'])
```

用返回的 `artifact` 路径作为 [导出步骤](./source-window) 的第一个参数。若仍比源片多出若干帧，核对传入的是同一个窗口的 `window.json`，并对比导出文件的帧数和其中的 `content_frames`。

## 在同一常驻通道反复修改一个镜头

从首稿开始设置 `reuse_source_encoding=True`，后续各稿保持开启。把它们顺序提交给同一个自有 Comfy 进程，并启用节点输出缓存，例如 `--cache-classic`。准备好的源文件在相同路径保持内容不变。每一稿可以更换提示、按顺序传入的照片或种子，各自使用独立的执行目录。

```python
from dataclasses import replace

first = replace(request, reuse_source_encoding=True)
revision = replace(first, prompt="将同一件陶器改为蓝色釉面。")
```

首稿在原生条件编码顺序中完成源视频编码。后续各稿可以复用留在 CPU 上的原精度潜变量。源像素、VAE 实例和源参考尺寸模式须匹配。换源、缓存淘汰或重启后会重新编码。运行图拥有缓存并管理其回收。不同租户使用各自拥有的运行环境与输入。默认请求沿用原生条件编码。

一张 RTX PRO 6000 上，三次 480 × 480、90 帧的有声改稿在常驻命中时耗时 16.5–16.6 秒，常规编码耗时 19.8–20.4 秒。配对成片的源参考和最终采样张量一致。同一组解码后的帧多次导出为 H.264，结果也可能有细微差异。检验源编码是否精确复用时，可单独比较模型张量。计时起点是已经就绪的通道。

## 源动作与指定录音 {#recorded-performance}

在结构化提示词的对应镜头内指定可见人物和动作。每个动作时点使用当前窗口的 24 fps 帧序号，从零开始。说话人按上传录音开口时，把录音放在运行器的输入目录，使用从窗口开头计时的单声道或立体声 PCM WAV。录音已对齐在源视频内时，可使用 `audio_condition="source"`。

```python
from dataclasses import replace
from vflash.pipeline.remake import RemakeMotionCue

take = replace(request, audio_condition=input_directory / "line.wav",
               soundtrack="silent", reuse_source_encoding=True,
               motion_cues=(RemakeMotionCue(24, "Her right hand touches the cup."),
                            RemakeMotionCue(48, "She lifts the cup to chest height.")))
```

需要单独交付上传的原声时，使用 `soundtrack="silent"` 输出画面，再按同一时间轴附上录音。需要解码模型音轨时使用 `soundtrack="preserve"`。每次修改使用独立执行目录。

## 指定说话人 {#speaker-turns}

当新录音改变了原来的台词或停顿，使用单独的唇形生成阶段。每个说话区间按输出视频毫秒计，位置为左上至右下的 0–1000 坐标。模型处理被选中的可见脸部，并复制已对齐的 AAC 音轨。多人同框时提供说话人的位置。没有可判别的目标时保留原帧。

```python
from vflash.media.recorded_speech import SpeakerTurn, deliver

deliver(source, output, models, (SpeakerTurn(250, 3600, (420, 360)),))
```

使用 PyTorch、Diffusers、Transformers、OpenCV 和 safetensors。模型目录包含 MuseTalk 1.5 的 UNet 配置和 FP16 safetensors 权重、SD ft-mse VAE、Whisper Tiny 和 YuNet 2023mar。保留各原作者的模型许可。 [MuseTalk](https://github.com/TMElyralab/MuseTalk) · [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)

从上游模型库取下列固定版本。下载发行附件中的准备脚本，传入三个本地模型目录和检测器，得到可交给 `deliver` 的模型目录。转换在 CPU 上执行，需安装 PyTorch 和 safetensors。 [MuseTalk 1.5](https://huggingface.co/TMElyralab/MuseTalk/tree/c9ac4cdcedcae22c186fbbf67261961e246c4760) · [SD ft-mse VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493) · [Whisper Tiny](https://huggingface.co/openai/whisper-tiny/tree/169d4a4341b33bc18d8881c4b69c2e104e1cc0af) · [YuNet 2023mar](https://github.com/opencv/opencv_zoo/tree/48b10fa505aeb51fbd127fc60a5c660040e823b7/models/face_detection_yunet) · [prepare_recorded_speech.py](https://github.com/Hansimov/vflash/releases/download/v0.39.0/prepare_recorded_speech.py)

```bash
python prepare_recorded_speech.py --musetalk ./MuseTalk --vae ./sd-vae-ft-mse \
  --whisper ./whisper-tiny --detector ./face_detection_yunet_2023mar.onnx --output ./speech-models
```
