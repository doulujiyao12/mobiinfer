# Kirin X90 的 W4A8 与 W4A16 线性层

本目录保存麒麟 NPU 算子迭代流程（RSI）和可运行的实验。本机真机包为 `/temp/work/x90_ops/rsi_decode/suite/x90-linear.tar.gz`。入口是 [verify.py](verify.py)、[compare.py](compare.py) 和 [rsi.py](rsi.py)。设备内核见 [linear.cpp](linear.cpp)，构建流程见 [omc.py](omc.py)，独立参考和物理布局见 [reference.py](reference.py)。

M=1 走单 token 解码，M=2 到 8 对应一次投机验证送入目标投影的行数。每个 M 独立编译静态 OMC，输入 [M, K]，输出 [M, N]，没有偏置。投影会复用权重，各行的激活量化、组内和与输出相互独立。投机实现中若还要带入上次已提交的一个 token，则 3 个草稿用 M=4，4 个草稿用 M=5。调用方按实际验证行数选图。

[完整 W4A8 模型和真机流程](../QWEN35_W4A8.md)已接入 ViT、W4 词嵌入、单行解码、4 行验证和原生 MTP。下表只记录独立算子仿真。

## W4A16 v7 复测

v6 在真实 X90 上的单行输出头通过，四行输出头失败。v7 替换了多行读权重路径，并新增文本和视觉的归一化内核。见 [实机错误复现与仿真方法](ASCENDC_RSI.md)。使用当前源码重新导出测试包，旧的预编译套件没有这些修改。

## 历史实测和使用建议（v7 之前）

使用本地 Qwen3.5-2B 第 0 层 mlp.up_proj 的 6144 × 2048 权重和最后 8 个提示词位置的真实 FFN 激活。宽度 M 取最后 M 行，激活和权重在各次实验间保持一致。每个 OMC 都是一个 NPU 分区。脚本逐字节核对内嵌的权重、分组参数与设备 ELF，再把同一个 ELF 交给 CAModelV300 仿真。下面是单个投影的仿真周期。加速比用相同行逐次运行 M=1 的周期之和除以合算周期，所有输出必须逐字节一致。

| M | W4A8 周期 | 相对逐行 | W4A16 周期 | 相对逐行 |
|---:|---:|---:|---:|---:|
| 1 | 326,778 | 1.000× | 668,697 | 1.000× |
| 2 | 329,790 | 1.982× | 988,615 | 1.353× |
| 3 | 330,690 | 2.965× | 1,350,612 | 1.485× |
| 4 | 332,094 | 3.936× | 1,597,685 | 1.674× |
| 5 | 334,236 | 4.889× | 2,282,566 | 1.465× |
| 6 | 335,184 | 5.850× | 2,600,502 | 1.543× |
| 7 | 336,839 | 6.791× | 2,936,200 | 1.594× |
| 8 | 337,948 | 7.736× | 3,187,807 | 1.678× |

旧版 M=1 为 329,136 和 709,336 周期。相同 OMC 入口、输入和输出字节下，新版单行分别减少 0.72% 和 5.73%。单行 W4A8 的收益有限，重复验证时每轮只读一遍权重才带来主要收益。详见 [本轮结果](decode_results.json)。真机上的时延、缓存、驱动回退、内存峰值、能耗和整模吞吐仍待验证。

- 对于 M=4，W4A8 这一层单轮约等于 1.02 次单行调用，W4A16 约等于 2.39 次。若每轮平均只提交两个 token，W4A16 在这一层就已不划算。优先在真机比较 W4A8 的 M=1、4、5 和 8，保留 W4A16 作对照。
- 设 T1 是完整目标模型常规单步延迟，Tverify 是完整的多行验证，Tdraft 和 Tstate 是草稿和状态维护的额外开销，A 是每轮实际提交的 token 数。只有 (Tverify + Tdraft + Tstate) / E[A] 小于 T1 才能加速。实际测试要统计总时间除以总提交数。表中的加速比不含上述其他模块。
- 与同量化方案的 FP64 参考舍入到 FP16 后比较，全部行中最大的相对 L2 为 1.55e-05，验收上限为 1e-4。与原始权重的 FP64 投影相比，M=8 的整体相对 L2 分别为 8.80% 和 8.76%。这部分误差主要来自量化，需要另测整模生成质量。
- 每个图的原始 FP16 矩阵为 24 MiB，现有打包权重为 6 MiB，元数据为 0.75 MiB。每个 M 都有一份独立 OMC。套件为方便验收打包全部宽度，设备程序逐个加载和释放。集成整模前需评估跨图的权重共享或仅保留常用宽度。

## 数据布局与优化

- 目标是本地 kirinx90.ini 的 dav-l300，单 AI Core，UB 可用 120 KiB，L1 为 1 MiB，L0A/B 各 64 KiB，L0C 为 128 KiB。K 为不超过 2048 的 64 倍数。W4A8 要求 N 为 256 的倍数，W4A16 要求 N 为 64 的倍数。尚未覆盖 K=6144 的 down_proj、任意尾列、偏置和 ViT 整图。9030 与 9050 需要另行编译复测。
- 每 64 个权重共用仿射尺度和零点。令无符号码为 u，零点为 z，实际存储二补码 q = u − 8，低半字节对应较小 K。每组的贡献为 scale × (dot(x, q) + (8 − z) × sum(x))。W4A8 使用量化后的激活并额外乘本行本组的激活尺度。FP32 累加，最终转为 FP16。此编码与 DOPT LUT 索引不兼容。
- W4A8 每行每组动态量化，使用 round_even(127 × x / max(abs(x)))，全零有保护。单行 GEMV 在 L0A 每 512 字节用前 64 字节。多行 GEMM 按每组两个 [16, 32] 块交错存放，指令实际 M 取有效行数。MMAD.s8s4 一次计算多行。L0B/C 交替使用两组缓冲区，通过事件等待相应的 Fixpipe 完成。INT32 结果以 [组, 行, 通道] 进入 L1，按行搬到同一块 UB 修正零点和尺度。
- W4A16 的 VCVTIF.s42f16 按 P0 到 P3 解开 8 个 K 位置、64 个输出通道。每次最多 4 行共用解包和扩展后的权重，每行保持 4 条 FP32 累加链。v7 所有行数都从 GM 分块读入 UB 双缓冲。M≤4 每块至多 16 组，M>4 至多 8 组。每块复用已扩展的激活，跨块保留 FP32 部分和，最后一个块按剩余组数处理。两种算子均无整矩阵 FP16 展开缓冲区。

## RSI 迭代记录

先用真实权重的前 512 个输出通道做快测，固定 K=2048。小图实验未启用尺度精调，独立入口的周期仅用于本组对比。M=4 时 W4A8 从 36,459 降到 31,991，W4A16 从 224,568 降到 137,523。M=8 时分别从 47,459 降到 38,257、444,255 降到 269,301。各组优化前后的输出逐字节相同。

1. 第一版复用 GM 读入的权重。W4A16 每行重复解包，M=8 的总周期仍达 444,255。第二版共享解包后降到 272,224。
2. W4A8 在 2048 通道测试中把 GM 搬运拆成 2 至 32 段，变化小于 0.3%。经 UB 中转从 113,926 增到 149,530。保留直接进 L1 的方式，重叠激活准备和首块预取，再用两套 L0 缓冲区减少尾部等待。
3. W4A16 试过所有宽度都分块直接进入 UB。单行有利，M=8 增到 292,968。按行数选择搬运路线后 M=8 为 269,301。小图收益不能直接外推到完整投影，发布前重跑全宽 OMC。
4. 本机保留了 `/temp/work/x90_ops/rsi_decode/` 下的 v1 至 v5 快测、full-m1 至 full-m8 完整实验、replay 逐行记录和 suite 设备包。每轮使用新目录。不要把真实权重或整份仿真日志加入版本库。

## 复现

在当前目录运行。使用 CANN Python 3.10 环境、g++、NumPy 和 ONNX。生成真实输入还需要 PyTorch、Transformers、safetensors 及本地模型。路径默认值见 verify.py 和 fixture.py。完整扫描需要数 GiB 日志空间。只需快测时可先取 M=1、4，去掉 --omc 并加 `--n 512`。

```bash
source /opt/conda/etc/profile.d/conda.sh
conda activate CANN
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
RUN=$(mktemp -d /temp/work/x90-run.XXXXXX)
python -m unittest -v test_reference
python verify.py --case edge --rows 3 --k 256 --n 256 --omc --pad-text --out "$RUN/square"
python verify.py --case edge --rows 2 --k 1088 --out "$RUN/edge"
python verify.py --case zero --rows 8 --k 2048 --out "$RUN/zero"
python verify.py --case random --rows 3 --k 192 --out "$RUN/random"
python fixture.py "$RUN/real8.npz" --rows 8
for m in {1..8}; do
    python verify.py --fixture "$RUN/real8.npz" --rows "$m" --omc --refine --out "$RUN/full-m$m"
done
python rsi.py "$RUN"/full-m* --out "$RUN/replay" --jobs 2
export OH=/home/ma-user/workspace/fdh/mobinfer-temp/ohos_sdk_60/native
bash package.sh --suite "$RUN/suite" "$RUN"/full-m*
```

- 对比两次同形状优化时运行 `python compare.py OLD NEW`。脚本在输入、参考值、输出、形状或入口类型不同时拒绝给出加速比。跨 SDK 和设备需重建基线。
- 对比各个验证宽度时使用 rsi.py。输入必须来自同一个连续窗口的后缀，参数和权重相同，且包含 M=1。脚本重放每个单行，核对每一行结果并将成本写入 w4a8.json 和 w4a16.json。
- 每轮构建隔离 SDK 可写文件和缓存。查看 project.log、omg.log、kernel.asm、camodel.log 和 metrics.json。--refine 采用固定零点的迭代最小二乘尺度精调，按组保留误差较低的结果。计算精度看 vs_rounded 和 row_relative_l2，量化误差看 quantization，对原始矩阵的总误差看 vs_original。
- 单宽度包用 `bash package.sh "$RUN/full-m4"`。套件和单宽度包均在对应目录下生成 x90-linear.tar.gz。按[真机验收与测速](DEVICE.md)检查。

## 工具链注意事项

- 小图若出现非法指令，核对报错 PC、分配基址和 ELF 的 .text 范围。对 M=3、K=N=256 的 W4A8，原 .text 长 0x460 字节，V300 在 0x464 等偏移报错。独立入口默认对齐。OMC 可显式加 `--pad-text`，在当前构建目录给最终链接加脚本，用 SEND 补齐到 256 字节边界。重建后前 0x460 字节逐字节相同，末尾为填充，连续 5 次重放无诊断，两算子各 768 个值与舍入参考全部相同。该选项保留了仿真错误检查，不能消除有效指令范围内的错误。上表的 16 个全宽 OMC 沿用 SDK 默认链接。

- [Ascend C 的 RSI 实验记录](ASCENDC_RSI.md)列出官方迁移约束、主机兼容问题、真机对照图和复测步骤。当前使用 CANN 9.2.0、Kit 7.0.1.1 和 kirinx90 插件，仅移动端 Host 注册预包含 DDK 6.1.1.0 的 `register/tilingdata_base.h`。
- OMG 日志会出现可选路径查找失败、未命中融合模式及退出清理信息。检查退出码、成功标记、纯 NPU 分区、内嵌权重和内核内容。仅看产物存在或单行日志容易误判。
- 本机启动器在该配置下复用第一个输入作为输出。独立入口提供专用输出缓冲区。OMC 入口先完整读入激活，再写结果。仿真时把输入按行连续展平后在末尾补至 M × N，额外位置填 NaN，因此这个启动方式要求 N ≥ K。真机 OMC 端口仍为 [M, K]，实际验证需走 NNRT。
- CAModel 需要工作目录下的 model/conf/modelVersion.txt 指定 CAModelV300。若选择了默认 V210、出现非法指令，或缺少最终 tick，不能把启动成功当作通过。

可参考华为的 [Ascend C 产品支持说明](https://developer.huawei.com/consumer/cn/doc/hiai-guides/cannkit-introduction-to-ascend-c-0000002122163424/)、[msOpGen 工程创建](https://developer.huawei.com/consumer/cn/doc/harmonyos-guides/cannkit-creating-operator-project-msopgen/)和 [ONNX 算子适配](https://developer.huawei.com/consumer/cn/doc/harmonyOS-guides/cannkit-onnx-framework/)。
