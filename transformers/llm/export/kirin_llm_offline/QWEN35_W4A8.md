# Qwen3.5-2B 在麒麟 X90 上的 W4A8 真机实验

[新版分页推理与真机包](QWEN35_PAGED.md)支持上下文按页增长。本文其余内容记录固定缓存版本。

这是 HarmonyOS ARM64 的 NNRT 命令行包。设备只需 `device/`，包含 26 张内嵌权重的 OMC、可执行文件、逐图输入与参考输出、中文解码词表和两个样例。只适用 Kirin X90。没有在 X90 真机实测，首次使用先做加载和逐图检查。

## 第一次运行

本机构建目录为 `/temp/work/q35w4/release`。将 `Qwen3.5-2B-X90-W4A8.tar` 解包，或直接复制同目录下整个 `device/` 到允许执行程序的已授权设备目录。若设备无 tar 或 sha256sum，可在开发机解包校验再传目录。传输时保持目录结构和文件名。旧版外置 FP16 权重目录不能混用。

```sh
cd device
sha256sum -c SHA256SUMS
chmod +x x90_check
./x90_check --devices-w4
./x90_check . --check-w4 e0 h0 d0 v0 f0 mtp vision
./x90_check . --check-w4 $(cat graphs.txt)
```

`--devices-w4` 要求 NNRT 能枚举 `HIAI_F`。内嵌权重无需外置权重接口。若没有设备、缺少 `libneural_network_core.so` 或无执行权限，先检查系统和驱动、调试进程的库访问权限。程序使用公开 NNRT 接口选定 HIAI_F。实际 NPU 调度、是否有驱动内部回退和峰值内存需要在真机上观察。

每张图检查后都会释放。输出按端口和主机量化参考对比，相对 L2 超出 5% 或出现非有限值就失败。这个阈值用于初筛，不能据此推断模型质量。如果某图失败，保留该图名、端口名、相对 L2 和完整错误信息。可用 `./x90_check . --check-w4 v2` 单独复测。

## 生成文本与图文问答

```sh
sh run.sh text block 24 2048
sh run.sh text mtp   24 2048
sh run.sh image block 16 2048
sh run.sh image mtp   16 2048
```

脚本参数依次为输入、模式、最大新 token 数、OMC 驻留预算（MiB）。会显示解码文字，同时保存 `image.mtp.out` 等 token 文件和 `image.mtp.log` 等统计文件。再次运行同名样例和模式会覆盖对应日志。原始命令如下。

```sh
X90_TRACE=1 ./x90_check . --w4a8 image.ids 16 2048 mtp > image.trace.out 2> image.trace.log
./x90_check . --decode image.trace.out
```

| 模式 | 预填充 | 生成 |
| --- | --- | --- |
| block | 4 行 | 单行贪心，推荐用作投机对照 |
| mtp | 4 行 | 原模型的 MTP 层最多提议 3 个，目标模型用 4 行并行验证 |
| mtp1 | 4 行 | 每轮至多 1 个 MTP 候选，仍使用 4 行验证 |
| lookup | 4 行 | 从历史重复片段中提议，没匹配时走单行 |
| greedy | 单行 | 全程单行，便于独立检查 d0 到 d5 |

目标模型以贪心方式验收连续前缀，首个不匹配位置使用目标模型结果。卷积历史、递归状态及 KV 只提交有效前缀。MTP 后续缓存用目标隐藏态重算，拒绝的尾部会被遮挡。图片用视觉特征替换占位符并使用多维 RoPE。主机负责调度、缓存搬运、位置编码和最大值选择。相同文本 token 的首次嵌入由 NPU 查表，后续可复用。

日志中的 `first_ms` 包含首次加载和预填充，`decode_tokens_s` 从首个 token 之后开始计时。`matched/draft` 是提议命中比例，`rounds` 为首个 token 后的目标模型轮数。MTP 还需执行预测层和单行输出头，轮数减少并不保证更快。建议对同一输入比较 block、mtp1、mtp 的首 token 延迟和生成速度。测性能时关闭 X90_TRACE。

预算可设 768 到 8192 MiB，只计已加载模型文件。MTP 模式下所有常用图文件合计约 1608 MiB，ViT 在预填充前释放。实际还需输入输出、缓存、驱动和工作区内存。如果加载失败，先试 `sh run.sh text greedy 4 1024` 并检查跟踪日志中是否频繁重载。没有证据表明 X90 已取消单进程或 NPU 内存限制。

## 换成自己的问题

在开发机 `transformers/llm/export/kirin_llm_offline` 目录准备提示词，需要本地 Qwen3.5-2B 分词器、Transformers、NumPy 和 Pillow。默认模型目录为 `/temp/models/Qwen3.5-2B`，可用 `--model` 指定。图片限一张，固定缩放到宽 256、高 608，含 152 个图像 token。batch 为 1，提示 token 数加新 token 上限减 1 不能超过 512。

```sh
python replay_qwen35_x90.py --prompt mine.ids --image /path/to/photo.jpg --text '请描述图中的物体' --limit 48
python replay_qwen35_x90.py --prompt question.ids --text '请解释矩阵乘法' --limit 48
```

把 `mine.ids` 和 `mine.ids.patches` 一起复制到设备的 `device/` 目录。纯文本只需 `question.ids`。在设备该目录中执行以下命令。

```sh
sh run.sh mine.ids mtp 48 2048
sh run.sh question.ids mtp1 48 2048
```

## 量化与编译

| 图 | 内容 |
| --- | --- |
| vision | patch 投影、24 层 ViT、merger，共 99 个 W4A8 投影 |
| e0 至 e3 | 每片 62080 行，W4 压缩词嵌入，按行解包 |
| d0 至 d5、v0 至 v5 | 单行及 4 行各一套，分别覆盖 24 层共 150 个 W4A8 投影 |
| h0 至 h3、f0 至 f3 | 单行及 4 行输出头，词表共 248320 项 |
| mtp | 从同一份 checkpoint 的 mtp 权重导出，8 个 W4A8 投影 |

大权重按 K 维每 64 个值一组进行 4 bit 仿射量化，组参数保存为 FP16。每个输入行同样按 64 个值动态量化成有符号 INT8。设备内核使用 `MMAD.s8s4` 和 INT32 累加，分组修正与缩放使用 FP32，投影输出 FP16。K 超过 2048 的矩阵分段计算。小型 GDN 门控、卷积、归一化、注意力、递归状态等保留浮点路径。单行与 4 行图分别内嵌一份权重，占用额外磁盘空间。主机 `host.onnx` 展开参考权重，仅用于数值回放。

## 本次构建的验证范围

- 26 张 OMC 的 OMG 日志均报告一个 NPU 分区，CPU、GPU、ISP 分区均为零。检查了端口、嵌入的算子二进制、INT4 权重和组参数。单行与 4 行对应的 202 组物理投影权重及参数逐字节相同。
- CAModelV300 使用从图中核对过的内核及真实压缩权重，抽测了 e0、d3、v0、mtp、h0 和 vision。矩阵测试使用固定随机输入。与同量化 FP64 参考舍入到 FP16 后比较，六项中最大的整体相对 L2 为 1.64e-5。仿真只覆盖选定内核。
- 同一 C++ 调度器配合 ONNX Runtime 回放。文本“你好，1加1等于多少？”五种模式均生成相同的 21 个 token，包含结束符，回答 1 + 1 = 2。MTP 命中 12/26，目标轮数从 20 降为 9。图文“图片中的主要内容是什么？”在 block 与 mtp 下前 16 个 token 一致，命中 9/20，目标轮数从 15 降为 7。
- 图文全程单行 greedy 在第 12 个生成位置与 block 分叉。两者预填充的隐藏态已有数值差异，单行前两名分数相差 0.015625。对照投机时请保持相同的预填充模式。随本次设备包附上 `text.greedy.ref`、`image.block.ref`、`image.greedy.ref`，均是主机参考 token。浮点运算顺序以及设备精度可能改变输出，不能将参考 token 当作真机逐字保证。

## 在开发机复现

代码在 `transformers/llm/export/kirin_llm_offline`。测试环境使用 Python 3.10、PyTorch 2.6、Transformers 5.16.1、ONNX 1.22、onnxsim 0.7.3、ONNX Runtime 1.23.2、NumPy 2.2.6。完整构建需要原始 checkpoint、CANN 9.2.0、Kit 7.0.1.1、kirinx90 插件和 OpenHarmony native SDK。移动端 Host 注册仅沿用本地 6.1.1.0 DDK 的 `register/tilingdata_base.h`，详见[兼容实验](x90_ops/ASCENDC_RSI.md)。每个算子工程使用独立目录。默认路径见 `x90_ops/verify.py`，可通过 `SDK` 和单图导出的 `--headers` 覆盖。先激活有这些依赖的 Python 环境。

```sh
export OH=/home/ma-user/workspace/fdh/mobinfer-temp/ohos_sdk_60/native
export SDK=/temp/huawei-sdk/cann-9.2.0-7.0.1.1/sdk/cann-9.2.0
export PYTHONPATH=/temp/work/q35x90/deps:$PYTHONPATH
# 在全新目录重建全部模型、程序与设备包
# 固定缓存版本使用 release 目录的源码快照，当前工作树的构建脚本默认生成分页版。
# 已有产物可直接回放，无需重建
R=/temp/work/q35w4/release
python replay_qwen35_x90.py --root "$R" --prompt "$R/device/text.ids" --replay --limit 24 --w4a8 mtp
python check_x90_w4a8.py "$R/v0" /tmp/new-sim-v0 --shape 4 2048 6144
```

本地 `release/validation/` 保留了本次主机输出、仿真数值、原始权重 SHA256 和图文分叉时的分数。修改真机程序后可单独运行 `W=/tmp/new-runtime bash runtime/build_x90_check.sh`，再配对替换可执行文件及回放库并重新生成校验清单。不要将本地验证目录或主机 ONNX 复制到真机。
