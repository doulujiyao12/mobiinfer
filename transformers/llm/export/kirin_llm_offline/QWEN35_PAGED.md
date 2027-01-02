# Qwen3.5-2B · Kirin X90 W4A16 / W4A8 分页推理

解包对应精度的 tar，或直接复制整个 `device/` 目录到允许执行程序的鸿蒙 ARM64 设备上。每套共 58 张内嵌权重的 OMC。查看 `models.json` 的 `activation_bits` 确认投影精度。W4A16 保留分组 INT4 权重，激活使用 FP16，去掉动态 INT8 量化。两种投影权重的物理排列不同，请勿混用目录。App 的独立模型使用 package_pc_npu.py 从这个目录导出。

## 真机第一次运行

```sh
cd device
sha256sum -c SHA256SUMS
chmod +x x90_check
export X90_KEEP_RESIDENT=1
./x90_check --devices-w4
./x90_check . --check-w4 e0 p0a att512 p0b d0a att1 d0b ma mb mp v0a att4 v0b h0 f0 vision
./x90_check . --check-w4 $(cat graphs.txt)
sh run.sh text block 24 2048
sh run.sh text mtp 24 2048
sh run.sh image mtp 16 2048
```

需要 NNRT 能枚举 HIAI_F，且进程能访问 libneural_network_core.so。若设备缺少 sha256sum，可在开发机校验再复制目录。逐图检查使用随包输入，按端口与主机参考比较，出现非有限值或相对 L2 超过 5% 会中止。建议保留出错图名及完整输出。全部 OMC 编译时均为单个 NPU 分区。实际驱动是否能加载、运行、分配内存和是否回退需真机确认。

## 检查不同输入长度

```sh
sh run.sh long511.ids block 8 2048
sh run.sh long511.ids mtp 8 2048
sh run.sh long512.ids mtp 8 2048
sh run.sh long513.ids block 8 2048
sh run.sh long1025.ids block 8 2048
sh run.sh long2051.ids mtp 8 2048
sh run.sh long4097.ids block 4 2048
```

这些输入在开头提供名字，最后要求只回答名字，主机参考为“小明”。4097 个 token 对应 9 个预填充块。日志中的 `chunks` 是预填充次数，`attention_pages` 是所有层和 MTP 累计调用页内注意力的次数。脚本最后两个参数控制最大生成 token 数和 OMC 驻留预算（MiB）。`X90_KEEP_RESIDENT=1` 与 PC App 一样保留成功加载的图，忽略文件预算。关闭该选项后，预算只计算模型文件，KV 和运行时工作区另计。

```sh
X90_TRACE=1 sh run.sh long513.ids mtp 8 2048
cat long513.mtp.log
```

- `block` 使用 512 token 分块预填充和单行贪心解码。与 MTP 对比时使用这个模式。
- `mtp` 使用相同预填充，原生 MTP 每次单行预测，最多提出 3 个候选。主模型一次以 4 行验证，第一行是上一个已确认的 token。
- `mtp1` 只提议一个候选，验证仍复用 4 行图。`lookup` 从已出现的文本提议候选。`greedy` 用于全程逐 token 的独立对照。
- 每轮只提交接受前缀，未采纳的 KV 槽位下轮覆盖，短卷积和递归状态恢复到接受位置。程序输出文字、`*.out` token ID 和 `*.log` 统计。相同输入、模式会覆盖同名结果。只比较相同生成上限的输出。

## 图尺寸与存储

- 批量为一条序列。调度器每次最多接收 512 个新 token。18 层 Gated DeltaNet 依次按 16 token 小块推进，尾部通过 active 掩码保持递归状态，只保留有效位置的最后三行卷积历史。每组全注意力层先汇集整块查询，再遍历全部历史页。
- 6 层全注意力各自拥有可增长的 FP16 KV 页。每页 512 个位置，查询行数选 1、4、16、64、128 或 512。每张注意力图只访问一页历史，NPU 计算页内注意力、最大值及归一化因子。主机按在线 softmax 公式用 FP32 合并各页。没有滑窗截断，也不需要按上下文总长另编一套图。
- `p0a/p0b` 至 `p5a/p5b` 用于预填充，`d` 用于单行解码，`v` 用于验证。`ma/mb` 是单行 MTP，`mp` 并行构建 MTP 提示词 KV。`vision` 为 ViT，`e` 为 W4 词嵌入，`h/f` 为单行及四行输出头。投影采用 64 元素一组的 INT4 权重，W4A16 使用 FP16 激活，W4A8 使用动态 INT8 激活。注意力、归一化、递归状态及小门控保留浮点。
- 模型文件和输入工作区之外，FP16 KV 每 512 个位置占用约 6 MiB，开启 MTP 时约 7 MiB。页按需申请并复用。全注意力仍需扫描所有历史，解码每步的工作量随上下文线性增长，长文本预填充总计算量近似二次增长。分页本身不保证长上下文的吞吐或质量。
- 调度器使用 64 位位置索引。超过本地 checkpoint 的 262144 个原生位置时会提醒并继续，仍使用原模型的 RoPE 参数，未做长上下文再训练。单张图片仍为 256×608、152 个视觉 token。

## 自定义输入和复现

从配套源码包的 source 目录执行以下命令。生成输入需要 Transformers、NumPy 和 Pillow。纯文本可去掉 --image。

```sh
L=transformers/llm/export/kirin_llm_offline
python "$L/replay_qwen35_x90.py" --model tokenizer --prompt mine.ids --image photo.jpg --text '图中是什么？' --limit 48
```

复制 `mine.ids` 和同名 `.patches` 文件到设备包，进入 device 执行 `sh run.sh mine.ids mtp 48 2048`。若要批量比较，把设备输出复制回开发机，执行 `python "$L/check_qwen35_paged.py" --model tokenizer compare /path/to/outputs`。

以下命令用于原开发机，在完整仓库的 transformers/llm/export/kirin_llm_offline 目录执行。需要 CANN Python 环境、X90 插件、Kit、移动端 tiling 注册头文件和原始 Qwen3.5-2B 权重。SDK 配置见 x90_ops/verify.py。

```sh
export OH=/home/ma-user/workspace/fdh/mobinfer-temp/ohos_sdk_60/native
export SDK=/temp/huawei-sdk/cann-9.2.0-7.0.1.1/sdk/cann-9.2.0
export PYTHONPATH=/temp/work/q35x90/deps:$PYTHONPATH
R=/temp/work/q35w4/paged
python replay_qwen35_x90.py --root "$R" --prompt "$R/device/long2051.ids" --limit 8 --replay --w4a8 mtp
# 如需从原始权重重建，使用新的空路径
bash build_qwen35_w4a8.sh /tmp/new-qwen35-paged /temp/models/Qwen3.5-2B
ACTIVATION_BITS=16 bash build_qwen35_w4a8.sh /tmp/new-qwen35-a16 /temp/models/Qwen3.5-2B
```

主机 ONNX Runtime 使用同一套 C++ 调度器，模拟量化投影。原 W4A8 主机回放覆盖 511、512、513、1025、2051、4097 个输入 token，另对包含图片的提示和普通文本比较了分块贪心与 MTP。W4A16 回放使用新导出目录和 `--w4a16 mtp`。不能用主机回放时间推断 X90 性能。
