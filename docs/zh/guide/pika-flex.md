# Pika 视频生成与音轨选择

对完整 96 GiB SM120 设备上的文字或首帧任务，可复用准备权重的运行时。先生成一条五秒样片，再分别修改时长、画幅或声音配方。

## 准备权重的 Pika 音画运行时 {#prepared-pika-av}

Pika 适配器执行六次画面推理。联合音轨来自音画推理，Larry10 和 Larry12 使用独立的原生音频补采。四秒请求已经验证 Larry10 路径。Python 构造函数接收准备好的画面与音频组件、清单和文本加载器；它们应属于同一配方。

```python
from vflash.pipeline import VideoRequest
from vflash.pipeline.pika_av import PikaAVRecipe
from vflash.pipeline.pika_av_runtime import PikaAVRuntime

# All paths, manifests and the text loader are explicit caller-owned components.
runtime = PikaAVRuntime(**prepared_components, **pika_components, trust_local_code=True)
try:
    result = runtime.generate(
        VideoRequest("A ceramic bird unfolds its wings.", width=960, height=544),
        output_directory,
        recipe=PikaAVRecipe(audio_steps=10, visual_attention="veda", overlap_decode=True),
    )
finally:
    runtime.close()
```

## 单独编写声音提示 {#soundtrack-prompt}

把 `audio_prompt` 作为关键字参数传给 `PikaAVRuntime.generate`。例如，片中只有环境声时，声音提示可只写听得到的事件。需要台词时，写清说话人和原话。这个参数提供完整声音条件，系统不会自动补回画面文字中的台词或音效。

```python
result = runtime.generate(
    VideoRequest("A shelf of ceramic birds rattles as a train passes.", width=960, height=544),
    output_directory,
    recipe=PikaAVRecipe(audio_steps=10),
    audio_prompt=(
        "integrated_multimodal_description: [Shot 1] Two porcelain birds rock on a shelf."
        "\n\noverall_soundscape: A train rumbles past. Porcelain clinks twice."
        "\n\nnon_diegetic_music: N/A"
    ),
)
```

在 `runtime.close()` 前选择一个示例运行，使用新的输出目录。两次编码用相同的首帧和时钟。不同文字在文本编码器驻留期间各编码一次，省略参数或传入相同文本可复用编码。检查返回值的 `conditioning.distinct_audio_prompt` 和 `conditioning.prompt_calls`。只使用联合音频时（`audio_steps=0`）不接受此参数。

独立音频推理会核对画面潜变量不变。模型仍可能误读台词或产生意外人声。请用实收音轨核对内容与时间。只适用于准备权重的 Pika 文字和首帧 Python 路径，参考图与 Remake 的音频接口各自独立。

## 在启动 GPU 前准备实拍首帧 {#prepare-first-frame}

Pika 通过首帧确定开场构图。传入的图片尺寸须与**模型画布**完全一致。即使第一帧，解码画面里的细小文字也可能变化。需要保留编号时，在描述中写清已核对的字样及其在物件上的位置，再沿整个镜头检查成片。

[下载 CPU 示例](https://hansimov.github.io/vflash/prepare_first_frame.py)，保存为 `prepare_first_frame.py`。可使用已有的管线环境。单独准备图片时，给 Vflash 环境安装 Pillow 13 和 NumPy 2.3 即可。

```bash
python prepare_first_frame.py dial.jpg dial.png --width 540 --height 960
```

示例先校正照片方向，将透明部分合成在白底上，按中心等比裁切到 540 × 960 的可见画幅。左右各延展两列边缘像素，得到 544 × 960 的模型输入。开机前先检查 PNG，尤其注意靠近边缘的标签。请提供符合预期构图的 sRGB 单张照片，最多 2500 万像素。已有文件不会被覆盖。

在已准备的运行时中，按返回值填写模型宽高和裁切量。以下示例对应上述尺寸。四个数字依次是**左、上、右、下**的像素数。解码器在编码前移除补边。原图与补边图分开保存。

```python
from pathlib import Path

from vflash.pipeline import VideoRequest
from vflash.pipeline.pika_av import PikaAVRecipe

shot = VideoRequest(
    "A silver radio sits on a desk. The white FM letters above the dial "
    "remain legible as window light crosses the speaker grille. Soft room tone.",
    first_frame=Path("dial.png"), width=544, height=960, seed=73,
)
result = runtime.generate(
    shot, Path("outputs/radio"),
    recipe=PikaAVRecipe(audio_steps=10),
    video_crop=(2, 0, 2, 0),
)
```

## 确定参考图的作用

由外观照片生成新镜头时，选用独立 Ref 主干的 [Pika 参考图运行时](./pika-reference-weights)。已经有动作轨迹的源片可使用 [Remake](./remake)。


<span id="原版-bf16-参考执行" aria-hidden="true"></span><span id="bounded-decoder-tile-batches" aria-hidden="true"></span>

## 原版 BF16 执行 {#original-bf16-reference-execution}

对照原版 Pika 输出，或接入上游 FL/Ref 模型时，采用原版环境并固定其源码及权重。最后一次请求结束后释放运行时。

```python
from pathlib import Path
from vflash.pipeline.pika_flex import PikaFlexRequest
from vflash.pipeline.pika_flex_runtime import PikaFlexRuntime

runtime = PikaFlexRuntime(
    source_root=Path("Pika-H3-Flex"),
    base_path=Path("models/MiniMax-H3"),
    adapters_root=Path("models/Pika-H3-Flex"),
    trust_local_code=True,
)
try:
    result = runtime.generate(
        PikaFlexRequest(prompt="integrated_multimodal_description: [Shot 1] ...\n"
                               "overall_soundscape: ...\nnon_diegetic_music: N/A"),
        Path("outputs/take.mp4"),
    )
finally:
    runtime.close()
```
