# 升级到 Vflash 0.36

## 0.39.0

在独立短镜头中，保留完整采样和边界混合，按需减少 H3 解码量。细节编码可独立开启。沿用原选项恢复旧任务。[运行 39 帧示例](../guide/remake#short-take) · [按时长选择](../guide/source-window#temporal-decode)

## 0.38.0

单个镜头可在编码前去除补边和补尾。完整输入、引导时刻、采样与解码保持不变。可选择生成无声正片，恢复时验证相同请求与输出尺寸，再单独合回原声。默认仍生成完整窗口。[一次编码](../guide/source-window#one-encode) · [生成和恢复](../guide/remake#visible-picture)

## 0.37.0

源视频编辑按原片显示时间采样。对齐的完整模型画面可以直接复用 H.264 视频包，音轨单独处理。参见[画面与原声验收](../guide/source-window)。

## 0.36.1

给完整、零起点且时长精确匹配的短片恢复原声时，使用[原文件的 AAC 数据包](../guide/source-window#delivery)。选段、延迟音轨和旧回执保留之前的对齐流程。

## 0.36.0

将一次连续动作的选帧、原声恢复和交付绑定到同一个视频窗口。

- [自动选帧与动作时刻](../guide/source-window#positions)支持 `--auto` 和 `--events`。安装 `remake-client` 会同时安装 NumPy 和 Pillow。基础包仍然不要求 GPU 或第三方运行库。
- 多张参考图按显示时间一次提取。原片和原声在同一滤镜图中对齐，交付时可以直接读取配对的音轨。
- [Remake](../guide/remake) 在创建图之前绑定已验证的素材。既有版本 1 的窗口回执、原始图节点编号、执行目录和恢复方式继续有效。

## 0.35.1

安装 Veda 时需要随包提供的 SageAttention 1.0.6 许可文件。0.35.0 的源码包和由它构建的轮子缺少该文件，请升级到 0.35.1。此次修正包含许可文件及示例脚本，推理实现与 0.35.0 一致。

## 0.35.0

给准备权重的 Pika 文字或首帧任务设置独立的 Larry 声音提示。保留画面条件和原有默认行为。[音轨示例](../guide/pika-flex#soundtrack-prompt)

## 0.34.0

新增可选录音口型阶段，可对已经渲染的镜头指定说话区间和脸部位置。 [Guide](../guide/remake#speaker-turns)

## 0.33.0

源编辑可以按帧绑定拍到的动作，使用指定录音驱动可见人物说话。输入录音与是否解码模型音轨可分别选择。[运行示例](../guide/remake#recorded-performance)

## 0.32.0

Remake 请求可在同一常驻通道上复用同一源片的 VAE 编码。首稿和续稿使用 `reuse_source_encoding`，每一稿都有独立的执行记录与成片。[源片改稿用法](../guide/remake#在同一常驻通道反复修改一个镜头)

## 0.31.2

参考图导出工具直接用选中的正向像素缩放模型画布，省去中间 PNG 的再次解码。两张 PNG、哈希值和选区记录均保留。

## 0.31.1

用 `frames --source-times` 直接按原片时刻导出目标帧。清单保留原片与窗口两套时钟。[原片选段指南](../guide/source-window)

## 从 0.30 升级

使用 `vflash prepare-remake-appearance` 从原始照片生成像素选区和视频模型参考图。回执记录方向校正后的坐标、输出尺寸及文件散列。[照片取景](../guide/remake#reference-view)

## 从 0.29 升级

同一 Remake 窗口可同时传入指定时刻的场景帧和仅提供外观的照片，总数最多四张。提示词沿用传入顺序的图片编号。`keyframe_until` 可设置关键帧调节的 sigma 截止值，默认值为 0.9。[混合参考示例](../guide/remake)

## 从 0.28 到 0.29

[准备源片与导出成片](../guide/source-window)新增两条 CPU 命令。可从原始 H.264 素材选择区间，按原构图对齐模型画布，并凭准备记录移除生成窗口中的补边与末帧重复。有声素材支持保留原有音画时差。

原生编辑在引用长历史片段时检查所选区间的逐帧显示时刻。对手机参考图按 EXIF 显示方向校验尺寸；每项参考使用单张静态图像。

### 0.29.0 配套工具

发行附件 `remake_window.py` 可配合原版 wheel 提取用于编辑的 PNG，核对成片音轨范围，并在需要时从同次准备的源片取回同期声。已安装 0.29.0 的环境可直接使用。[该版本的示例与命令](https://github.com/Hansimov/vflash/blob/v0.29.0/docs/zh/guide/source-window.md)

## 安装正式版

从 [GitHub 0.31.2](https://github.com/Hansimov/vflash/releases/tag/v0.31.2) 安装 wheel，在新环境中运行 `vflash prepare-remake-source --help`。继续使用原有的模型快照和执行器。容器镜像摘要在[独立清单](https://github.com/Hansimov/vflash/blob/main/docker/images.json)中发布。

<span id="_0-16-1" aria-hidden="true"></span>
<span id="_0-17-0" aria-hidden="true"></span>
<span id="_0-18-0" aria-hidden="true"></span>
<span id="earlier" aria-hidden="true"></span>

[以前的版本](https://github.com/Hansimov/vflash/releases)
