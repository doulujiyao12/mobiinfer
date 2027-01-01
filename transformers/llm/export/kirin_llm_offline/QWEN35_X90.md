# Qwen3.5-2B 在 Kirin X90 上的 OMC 实验

[新版分页推理与真机包](QWEN35_PAGED.md)支持上下文按页增长。本文其余内容记录固定缓存版本。

本目录是鸿蒙 ARM64 的 NNRT 命令行实验。主机仅能验证导出、OMC 编译、端口和调度，真机仍需验收。

## X90 的完整 W4A8 包

[Qwen3.5-2B W4A8 真机说明](QWEN35_W4A8.md)包含内嵌 INT4 权重、ViT、MTP 和 4 行并行验证。本页以下内容保留为早期 FP16 展开方案的记录。请按各自说明使用对应的程序和模型。

## 独立低比特算子

[W4A8 和 W4A16 自定义内核](x90_ops/README.md)已分别编译成单算子 OMC。它们保留压缩权重，已用首层 up_proj 做 X90 单 token 与 2 到 8 行投机验证投影的仿真，逐行对比见 [RSI 数据](x90_ops/decode_results.json)，真机检查命令见[单算子验收](x90_ops/DEVICE.md)。下面的完整模型仍沿用原有的 FP16 展开方案。

## 精度和资源边界

- X90 插件拒绝 DOPT UINT4 LUT MatMul 和 BatchMatMul。同一小图、同一份压缩参数在 Kirin9030 插件上生成了纯 NPU 图。不要跨芯片复用 OMC。
- 兼容实验对 ViT blocks、merger、词嵌入、解码层和 LM head 的矩阵使用每 64 个输入一组的 4 bit 仿射量化。**写入 OMC 外置权重前展开为 FP16，设备仍需 FP16 的权重空间**。视觉 patch 投影、位置常量、归一化、短卷积等保留浮点。该实验不使用 MTP。
- 一个输入只支持文字或单张图片。RGB 图像固定缩放至宽 256、高 608，152 个视觉 token。总上下文 512，batch=1。为验证状态传递，prefill 与 decode 都逐 token 执行，速度可能很慢。CPU 处理图片、分词、位置、缓存搬运和 greedy 选择。
- 视觉图 1 张，嵌入 4 张（e0–e3），解码 6 张（d0–d5），输出头 4 张（h0–h3）。每个解码图含三层 Gated DeltaNet 和一层 GQA。每个分片 62080 词。嵌入与输出头来自同一个权重，但各有独立的设备布局。
- 单图检查每次释放模型。生成时最后一个参数为模型文件驻留预算（MiB），不含中间张量和系统开销。低预算会反复加载权重，可能很慢。没有实测证明 PC 取消了 NPU 内存限制。
- 本次构建使用 OpenHarmony NNRT 头文件及动态加载的 HiAI 外置权重接口。未链接 HarmonyOS 专有 CANNKit 头文件提供的兼容性检查和禁用回退选项。编译日志须为纯 NPU，程序只选择 HIAI_F。实际调度和内存需在真机上用性能工具确认。

## 首次真机验证

先复制 `x90_check` 到有执行权限的设备目录。开发机需已获得设备调试授权。若 PC 不提供 shell 访问或不允许加载系统库，需要在具备相应权限的应用环境运行。

```sh
chmod +x x90_check
./x90_check --devices
```

若没有 `HIAI_F` 或显示 `HMS_HiAIExecutor_InitWeights=missing`，先检查系统版本、驱动或进程的库访问权限。两项都存在后再复制整个 device 目录，保持每张图及其同名权重在各自子目录中。进入该目录执行以下命令。

```sh
sha256sum -c SHA256SUMS
./x90_check . e0 h0 d0 vision
./x90_check . e1 e2 e3 d1 d2 d3 d4 d5 h1 h2 h3
```

每个输出都与随包的量化主机参考对比。相对 L2 大于 5% 时程序报错退出，这是粗筛阈值，不能证明问答质量。先通过逐图检查，再测试短文本。用标准输出保存 token ID，标准错误保留日志。

```sh
X90_TRACE=1 ./x90_check . --generate text.ids 4 1024 > text.out 2> text.log
./x90_check . --generate text.ids 16 1024 > text16.out 2> text16.log
./x90_check . --generate image.ids 16 1024 > image.out 2> image.log
```

若低预算频繁淘汰，确认资源充足后逐步提高预算。日志中检查 cache_backoff、Build、InitWeights、RunSync、端口名与实际字节数。图文输入的同名 `.patches` 文件与 ID 文件需一起传输。将输出 ID 文件传回主机后用 `replay_qwen35_x90.py --decode text.out` 解码，并和主机回放比较。不同后端接近并列的 logits 可能产生不同的 token。

## 主机复现

从 `transformers/llm/export/kirin_llm_offline` 运行。路径参照本机 ENV.md。新建独立 W，避免污染已经验证过的目录。使用 Python 3.10、torch 2.6、transformers 5.16.1、onnx、onnxsim 和 onnxruntime 1.23.2。

```bash
conda activate CANN
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="/temp/work/q35x90/deps:$PWD:$PWD/../plugin_quant_visual_matmul_route_v1:${PYTHONPATH:-}"
export SDK=/temp/huawei-sdk/cann-9.2.0-7.0.1.1/sdk/cann-9.2.0
export W=/temp/work/q35x90_rebuild
export OH=/home/ma-user/workspace/fdh/mobinfer-temp/ohos_sdk_60/native
graphs="vision d0 d1 d2 d3 d4 d5 h0 h1 h2 h3 e0 e1 e2 e3"
bash runtime/build_x90_check.sh
python qwen35_x90.py --output "$W" calibration
for g in $graphs; do
  python qwen35_x90.py --output "$W" --portable "$g" || break
  python check_qwen35_x90.py "$W" "$g" || break
done
python replay_qwen35_x90.py --prompt "$W/device/text.ids"
python replay_qwen35_x90.py --root "$W" --prompt "$W/device/text.ids" --replay --limit 16 > "$W/text.out"
python replay_qwen35_x90.py --decode "$W/text.out"
(cd "$W/device" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
```

换图时在生成提示词的命令中加入 `--image 本地图片路径 --text '图中有什么？'`，指定新的 `--prompt` 文件。主机回放使用同一 C++ 调度器及 ONNX Runtime FP32 运算，不能覆盖 OMC 内部低精度或真机驱动。

原生 W4 探测需要把 DDK 6.1.1.0 的 `tools/tools_dopt/dopt_pytorch_py3` 加入 PYTHONPATH，去掉 `--portable` 后单独运行 vision、d0 或 h0。该组合使用旧 DOPT 的编码接口配合新 OMG，未证明其他 SDK 路径也会失败。检查 `compile_external.log` 的权重类型诊断和分区结果。不要把 LUT 索引当浮点模型执行。


## 9030 与 X90 的对照证据

仓库的 `results_w4a16_kirin9030.json` 记录了 mobi0402_2B_halfimage_rl 的 GPTQ W4/group64 构建，25 张图均为纯 NPU。旧的 Qwen3.5-2B-MTP-HiAI-MNN 则使用 CPU HQQ W4 主干及 FP16 NPU 视觉，两套模型需要区分。

本次 256×128 单层 MatMul 对照使用同一份 ONNX 与 DOPT 压缩参数。原始证据保存在主机的 `/temp/work/q35x90`。

| 文件 | 观察 |
| --- | --- |
| `test2d/compile_external.log` | X90 的权重输入 datatype 27 不在支持列表，MatMulV2 未在 TBE store 注册 |
| `control9030/compiler.log` | 9030 选中了 QuantBatchMatmulV3，NPU:1、CPU:0，生成图和外置权重 |
| `vision/compile_external.log` | X90 原生 W4 在 blocks.layers.0.attn.proj 的 BatchMatMul 失败 |
| `d0/compile_external.log` | X90 原生 W4 在 layers.0.linear_attn.in_proj_a 的 MatMul 失败 |
| `h0/compile_external.log` | X90 原生 W4 在首片输出头 BatchMatMul 失败 |
| `portable/d0/first.log` | 首版展开权重被分成超过 9 个 NPU 分区，编译器回退 CPU。已改用常量列乘、Pow 及批量矩阵乘并重新验证 |

两个平台都曾打印缺少 ccec_compiler 路径的警告。该环境的 X90 插件 npu_ascendc_opinfo.json 为空对象，9030 插件有矩阵算子注册。以上结论限定于本次工具链和编码方式，不能据此判断硬件的所有 INT4 能力。

## 本次主机结果

兼容版本实际生成 15 张单 NPU 分区图，共 292 个分组量化矩阵（含嵌入和输出头的两份布局）。图及外置权重约 5.08 GiB。6 组解码层逐组用浮点 HF 的中间值作为输入，20 个位置的相对 L2 均小于 0.000003。39 个量化 PyTorch 与 ONNX 样例输出中最大相对 L2 为 0.0000373。

量化本身的误差较大。单张视觉样例相对原始浮点输出 L2 约 47.86%，首组解码层最后位置的 hidden 相对 L2 约 34.11%。这两个指标反映权重量化的影响，与导出误差分别统计。当前实验只用于验证链路。

主机 ONNX 回放的文字提示为“你好，1加1等于多少？”，图文提示为“图片中的主要内容是什么？”。图像来自校准图目录的 main_AutoCollect_淘宝_Type-关注店铺_18_3.jpg。各取 16 个 token，文字答对 2，图文仅给出手机截图的概括。随包的 text.host.ids 和 image.host.ids 为回放输出，可用于定位真机首个分歧。它们不代表真机或浮点原模型的输出。

```sh
./x90_check . --generate text.ids 16 1024 > text16.out 2> text16.log
diff text.host.ids text16.out
./x90_check . --generate image.ids 16 1024 > image.out 2> image.log
diff image.host.ids image.out
```
