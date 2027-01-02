# Kirin Ascend C 算子迭代记录

## 先确认硬件、工具和验证范围

- 从华为[AscendC 算子开发](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-ascendc-operator-development)进入[开发环境](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-environment-preparation)和[算子工程](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-operator-development)。记录基础包、扩展包、目标插件、编译器路径与版本。把设备系统版本、SDK API、HiAI 版本、编译日志和输入形状放在同一份实验记录里。
- [迁移概述](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-migration-guidance-overview)给出 X90 为 `__NPU_ARCH__ == 3003`，9030 为 `3113`。二者都是单核耦合架构，不能照搬分离架构的 AIC/AIV 分工、核间同步或 GM 原子更新。优先从平台读取资源上限，校验 UB、L1 和每块数据的占用范围。
- [矩阵计算](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-basic-matrix-computation)指出 X90 的 Mmad 左矩阵用 ZZ，9030 用 ZN。移植前单独验证 LoadData、L0A 分形、符号扩展和分组位置。两者都不支持 MmadWithSparse。9050 需要独立确认，不能沿用这张映射表推导。
- 按[编译迁移](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-operator-compilation-migration-guide)对齐 `AddConfig("kirinx90")`、标准工程的 `ASCEND_COMPUTE_UNIT` 和目标平台。X90、9030 当前不支持异构编译。用[ONNX 适配](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-onnx-framework)核对算子注册名与属性映射，常量权重类型要在导出前对齐。查看最终 OMC 的端口和实际插入的 CastT。
- [调测工具](https://developer.huawei.com/consumer/cn/doc/doccenter-capabilities/cannkit-commissioning-tools)针对静态 shape。按单 token、投机验证、多行预填充分开采样，保留每行误差、指令、仿真周期与真机耗时。仿真通过后继续检查设备构图、创建执行器、运行和结果。

## 本地工具链实验

测试环境为 CANN 9.2.0、CANN Kit tools 7.0.1.1 和 kirinx90 插件。实际检查顺序如下。

1. 对内置 ReLU 使用 `atc --framework=5 --target=omc --soc_version=KirinX90` 成功生成 OMC。基础包 `op_build` 能用 X90 配置生成 AddCustom 的描述文件。本地尝试用标准自定义 OPP 和 ATC 入图时，未注册路径报 E13010，加载原型、解析器与 tiling 后在分图阶段报 E19999，缺少 `main_graph.air`。ReLU 分图日志也出现过 E19999，但有中间文件并完成后续编译。因此要同时检查进程退出码、分图产物、最终 OMC 和分区记录。
2. 本机扩展包的 `omg/ddk/ai_ddk_lib/include` 指向缺失目录。把基础包全部 Host 头文件直接交给移动端 `opbuild` 时，能写出 ini，进程最终却报 `free(): invalid pointer`。隐藏符号时 OMG 在预构建阶段报 `map::at`。去掉 tiling 数据注册后则明确提示 `no tiling data registered`。基础包与移动头文件的 tiling 注册表使用不同键类型和单例实现。这些是主机侧实验，无法单独解释设备报错。
3. [omc.py](omc.py) 在独立目录构建。Host、ONNX 解析器、编译器、链接器和工具库均选当前 CANN 套件。仅为移动端 Host 注册预包含 `register/tilingdata_base.h`，本机从 DDK 6.1.1.0 取该文件。每个 `project.log` 记录实际来源。旧包库不会打入 App。后续若新版补齐移动端头文件，先用同一组算子重复验证，再移除兼容路径。
4. 用官方[AddCustom 示例](https://gitcode.com/HarmonyOS_Samples/cannkit_samplecode_add_custom_cpp/tree/master/FrameworkLaunch/AddCustom)的 Host 与 Kernel，将平台改为 kirinx90，配合移动端 msopgen 自动映射、opbuild 和 OMG。输入为两个 [8,2048] FP32 张量，bias 为 1。生成 12556 字节的单 NPU 分区 OMC。W4A8、W4A16、W4 embedding e0 和混合图也均编译成功。保留了 OMG 作为 App 产物生成路径。

## 可重复的小图对照

在本目录用已配置的 CANN Python 环境执行，输出需指向新目录。

```sh
python -m unittest test_reference
python build_controls.py --sdk "$SDK" --out "$WORK/controls"
export X90_CONTROLS="$WORK/controls/device"
```

固定合成输入 M=3、K=N=256，包含全零组、正负边界和全部 16 种权重编码。单算子的 CAModel 输出对照各自的独立 FP64 参考舍入至 FP16，W4A8 和 W4A16 均为 768/768 一致。混合图用同一份 W4A8 指令和权重，额外包含边界转换及 Slice，保留前 240 列。生成器检查其内核指令、单 NPU 分区和端口。混合图的完整执行及精度要在设备上验证。

| 失败后的对照结果 | 下一步 |
|---|---|
| `w4a8=construct_null`，`w4a16=run_ok` | 核对 W4A8 特有的数据布局和内核装载记录。两种实现的差异包含多项变量，不能直接锁定某条 MMAD 指令 |
| `w4a8=run_ok`，`mixed=construct_null` | 分别去掉 Cast 和 Slice，检查混合图任务与类型转换 |
| 两张 W4A8 小图都能运行 | 优先缩小到实际 K、N、分组数和多投影组合，比较 h0、mp、p0b |
| `construct_null` 与 `att1=ok`、`e0=ok` 同时出现 | 记录版本、兼容性返回码、驻留量和同一时段系统 HiLog，避免单凭 nullptr 推断内存或指令问题 |
| `run_failed`、`mismatch`、`nonfinite` | 已进入执行或数值验证阶段，保留 RunSync 返回码和最大逐行相对 L2 |

## PC 备选图

[构建与复测](../../../../../project/harmony/pc_npu/README.md)使用原始 48 张投影图的转换边界指定 OMG 的输入输出精度。只移动已有的 FP32/FP16 转换，保留原生 FP32 端口。按名称解析 GraphOp 的输入输出，防止同尺寸 K/V、正余弦错位。核对权重分区、所有 W4A8 内核的可执行指令、输出别名以及完整重建字节。本次共移除 307 个外层 CastT。抽取 d0a、v0a、p0a 各一组 K=N=2048 投影，用真实样本做 CAModel 校验，舍入参考的相对 L2 分别为 0、7.79e-8、7.79e-8。这些结果覆盖抽样内核，完整 OMC 的装载及执行仍待真机验证。

## X90 实机记录与 W4A8 后续实验

同一台 PC 的 v4 日志为 `hiai_version=800.636.120.010 compatibility=0 resident=0`。冷启动先探测 p0a，文件、缓冲区和调整端口的 native_io 三条路径都完成 Build，随后 `OH_NNExecutor_Construct` 返回空指针。v0a、d0a、h0、mp、p0b 也在创建执行器时失败。att1 和 e0 仅确认创建成功。小图对照中 W4A16 为 `run_ok`，W4A8 与 mixed 均为 `construct_null`。兼容性返回值只按原值记录。

这组证据将排查范围缩小到 W4A8 特有的投影实现、任务描述或运行时支持。空缓存和小图复现降低了整体模型驻留量的嫌疑。mixed 仍含同一 W4A8 内核，无法独立判断 Cast/Slice 的影响。工具链可生成 `MMAD.s8s4` 且指令模拟器能运行，尚无证据确认该 PC 的 HiAI 能加载这条路径，也没有证据指向缺少某个 App 动态库。

### 下一轮按顺序控制变量

沿用 [build_controls.py](build_controls.py) 的输入、分组、权重、端口、工具版本和同一台设备。保留每个 OMC 的哈希、内核反汇编、任务描述、片上空间用量、同步事件及系统 HiLog。一次只改一项，无法独立改变的布局与精度组合要一起记录。

| 试验 | 观察与下一步 |
|---|---|
| 复跑 W4A16，增加纯 Vector 的 A8 量化与反量化 | 保留 Vector 权重解包和归约。单独检查激活量化、转换和寄存器压力 |
| 最小 FP16 Cube，随后 S8×S8 累加至 INT32 | 先验证通用矩阵任务、L0 和写回。若此处创建失败，核查任务类型、片上空间和目标平台配置 |
| S8×S8 与 S8×S4 做配对 | 尽量固定 M、N、K、累加类型、输出和同步，按输入类型分别校核布局。只在 S8×S4 失败时重点向厂商确认该系统支持范围 |
| 固定乘加，分别替换输出路径和流水 | 对照 [linear.cpp](linear.cpp) 的 `copy_matrix_cc_to_cbuf`、Fixpipe、MTE1/M/FIX 事件与双缓冲。先单缓冲，再恢复重叠 |
| 恢复真实矩阵与混合图 | 从 M=1、4、16 和 K=N=2048 开始，逐步加入 Cast、Slice、真实 h0、mp、p0b、整层与 ViT。每次记录首个失败阶段 |

每项区分 Build、Construct、RunSync 和逐行数值检查。若仍只得到空指针，提供最小可复现 OMC、同时间窗的 HiAI/NNRT 系统日志、OS/API、HiAI 和编译工具版本给厂商。通过后再比较同提示同预算下的预填充、单步解码、MTP 接受率和有效输出速度。保留冷启动和热缓存两组数据。

## W4A16 完整模型基线

v5 的 58 张 OMC 中，48 张使用 W4A16 投影，4 张 W4 词嵌入和 6 张分页注意力图原样复用。共 568 个逻辑投影，含 ViT 的 99 个。投影按 64 个值一组存储 INT4 和 FP16 参数，激活转 FP16 后直接计算。外部 FP32 端口、归一化、注意力和 KV 数据类型仍按各自的图定义执行。导出与复用方法见 [PC 插件说明](../../../../../project/harmony/pc_npu/README.md)。

- 每张图均为单 NPU 分区。检查了 130 个投影内核对象，包含 `VCVTIF.s42f16`，未见 `MMAD.s8s4`。用 C++ 重建 48 张图逐字节比对 OMG 产物，另 10 张图原样一致。
- CAModel 从 d0a、v0a、p0a 各抽取首个 K=N=2048 投影，使用对应真实样本和实际内核对象。对独立 FP64 参考舍入至 FP16 的相对 L2 分别为 0、5.14e-6、5.14e-6，最大绝对误差不超过 7.63e-6。样本只覆盖这三个投影。
- 主机 C++ 调度与 ONNX 参考回放中，文本、图片的 block 与 MTP 各生成 16 个 token，逐 token 一致。511、512、513、1025 token 的提示均找回“小明”。重置后相同文本第二次请求 `graph_loads=0`。主机耗时不能代替实机性能。
- v5 的 X90 真机日志确认首轮 42 张文本路径图均执行过，用户观察到错误英文片段和重复标点。`level=run_ok` 只说明首次同步调用和拷贝成功。`h2 cancelled` 记录取消时所在图。没有生成 token 或中间张量的数值证据，无法从该日志锁定具体算子。

## v6 真机精度对照

1. 固定同一份权重、聊天模板和贪心策略。「你是谁？」连同模板一共 14 个 token，W4A16 主机参考首个 token 为 109266，最高分 20.03125。v5 主机调度能正常回答。将常用浮点算子输出显式舍入到 FP16 后首选仍然一致。单独用 CAModel 抽查 e3、e0 的两个词向量，与对应反量化行一致。上述对照均无法覆盖 X90 系统实际执行。
2. 在因果前缀固定时，对比词嵌入、首层卷积前 QKV 和每组前后半图。固定问题额外检查第 14 行，区分前缀即错和递推过程出错。分别对照 16、4 和单行预填充。先以同一份主机末行隐藏向量独立测 h/f 输出头，再看整链输出。故障注入把 p0a 残差置零时应首先报该图，单行路径和独立输出头仍应通过。
3. 实测日志中从首个请求到第一次 h3 返回约 4.04 秒，之后到第一次 f3 返回约 3.51 秒。首轮 12 个 v 图的 RunSync 合计约 347 ms，4 个 f 图约 101 ms，还需计算草稿、注意力与数据拷贝。首 token 在投机验证前就选定。比较热请求的真实 token/s、图加载数和命中率，再决定投机策略。
4. 如自检仍有偏差，保留完整报告，按第一个偏离点缩小范围。检查输入和输出行、同规模矩阵的编译内核、布局和数据类型，再修改算子。报告的严格 token 对照和各图误差需要一起解读。

## v7 对照 v6 自检报告

### 设备上最先出现误差的位置

在 OpenHarmony 7.0.0.130、API 26、HiAI 800.636.120.010 的 2in1 上，v6 的分词、三个前缀词向量、六种注意力宽度及单行输出头通过。固定同一末行向量，单行 h 选中 109266，四行 f 却选中 89377。16 行 p 和 4 行 v 的首层 QKV 都偏离 3.836440，单行 d 从首 token 也已经偏离。热请求无新增加载，block 为 4.13 token/s，MTP 为 1.34 token/s，草稿接受 0/18。保留 block 默认值及图常驻策略。v7 速度需在同一台设备上重测。

在本目录运行下面的命令。`PAGED` 指向包含各图 ONNX、编译目录和 device 的 W4A16 工作区。`X90_PREFIX_PATH` 由 `build_x90_prefix.py` 生成。

```sh
python diagnose_prefix.py "$PAGED" "$X90_PREFIX_PATH" --fixed-gain 994.5
python verify_norm.py "$PAGED" "$X90_PREFIX_PATH" "$WORK/norm-v7" --sdk "$SDK"
python verify.py --rows 8 --k 2048 --n 256 --bits 16 --out "$WORK/m8-v7" --sdk "$SDK"
```

- 保留真实每组的尺度、零点校正与输入，令 INT4 点积为零。四个分片的抽样 logits 相对 L2 依次为 0.994256、0.974559、0.952989、0.972324，最大分数 6.171875，token 89377。这六个值都与 v6 一致。M=3、K=256 的小图只涉及 8192 字节的权重块，没有覆盖 K=2048 的 65536 字节搬运。复现能定位到点积贡献缺失，单凭这一结果无法确认错误发生在驱动、编译器还是搬运指令。
- 单行首层在完整点积下，把逆 RMS 固定为 994.5，三行误差为 11.093284、13.141419、19.461592，分别接近实测 11.093988、13.141603、19.461096。同时移除点积后最大误差为 3.836493。994.5 是接近 `1/sqrt(epsilon)` 的经验拟合值。这个对照支持检查平方均值归约。v7 实际使用完整归一化，不使用拟合常数。
- 自检中首个被检查的行会给出 `qkv_norm_ratio` 和 `qkv_cos`。若模长比偏大且余弦接近 1，先查缩放。若方向偏离，检查输入位置、权重分块、零点和点积。若 QKV 对齐且 `prefix_l2` 偏大，继续查该图的卷积、门控、递归状态与残差。不要从后几层的放大误差直接定位算子。

### v7 改动及本地验证范围

- W4A16 从 GM 直接读入两块 UB，每块最多 32 KiB，超过四行时每块最多 16 KiB。四行共用一次寄存器解包，跨块部分和按行分开。固定 K=2048、N=256，M=1 至 8 的独立内核逐行最大相对 L2 为 2.84e-6。M=8 在同一输入下从一次累计八行改为两组四行，输出逐字节一致，CAModel 约从 379k 降到 149k 周期。K=1344 也检查了不完整的末块。用 f1 的四块真实权重抽测 256 个候选词，四行都选中 109266，得分 20.03125，89377 降到约 -5.95。
- 仅替换设备图中结构匹配的归一化子图。RMSNorm、单位向量归一化及 ViT LayerNorm 使用 FP32 行归约、开方与除法，边界为 FP16。检查 OMG 记录的每个归一化对象，包括无 te_ 前缀的对象，核对指令和 OMC 内嵌字节。对 d0a、v0a、p0a、vision 的 16 个归一化内核进行仿真，最大逐行相对 L2 为 1.23e-4 以内。
- 58 张 OMC 均为单 NPU 分区。48 张投影图通过新版 X90A2 表从旧下载包重建，10 张原样复用，所有字节均与目标一致。旧独立 W4A16 包仍然直接执行其自带内核。
- 主机回放既测原参考，也单独在新归一化边界模拟 FP16 舍入。后者固定样例 block 和 MTP 均匹配前 8 个 token，单行匹配 4 个，MTP 接受 6/6，视觉抽样相对 L2 为 0.011475。注入 p0a 残差全零后自检正确报告首个失败点。以上均为本地测试，v7 的 X90 真机精度、视觉效果和吞吐待确认。
- 对相同前缀，用编译进 d0a、v0a、p0a 的 RMSNorm 和 K=2048、N=6144 的首层 QKV 内核分别仿真。中间用主机乘 FP16 增益。首行输出逐字节一致，4 行与 16 行的前三行逐字节一致，逐行相对 L2 为 0.000319、0.000341、0.000247。p0a 的该投影由本轮最初的 18,077,846 周期降至 7,056,772 周期。仿真启动器复用首输入作为输出，16 行图只比对第一个行块内的三个固定前缀位置。没有验证该图全部行的设备结果。
- 在带归一化舍入的主机回放中，511、512、513 和 1025 token 的检索样例均返回“小明”。文本及带图样例各生成 16 个 token，block 与 MTP 模式逐个一致。

## v8 对照 v7 真机执行失败

在同一台 X90 上，v7 的单行和四行独立输出头都选中 109266，得分 20.031250，视觉抽样相对 L2 降至 0.031821。分词、嵌入、独立线性层与六种注意力宽度也通过了检查。分块、单行和验证预填充分别在 p0a、d0a、v0a 的 `OH_NNExecutor_RunSync` 返回 `OH_NN_FAILED(1)`，没有生成 token。`incomplete_prefix` 表示未能跑完检查所需的前缀，不能当作新一轮数值偏差。

### 从编译日志检查调度

1. 在三张失败图的 `build/omg.log` 中都找到 `Node[x90_norm_16] input name num: 0 does not match input_desc num: 1`，后续记录为 `node=[x90_norm_16], kernel=[]`。18 张前半图和草稿 ma 的 `x90_norm_3` 同属这一模式。尽管日志末尾提示生成成功，OMC 也内嵌了可单独仿真的 `x90_rms_norm__kernel0`，这些证据仍不足以确认整图能调度该节点。
2. 固定 d0a 的输入及权重，只把 Slice 换成 Split 仍然失败。在归一化前显式物化输入或把归一化移到切片之前，缺失描述及空内核名都消失。选用后者，投影按 `[M,8,512]` 组织，每个头的 Q 和门控各占 256 个值。展开成 `[M*16,256]` 分行归一化，再恢复形状并取前 256 个值。原始门控继续读取未经归一化的后半行，舍弃多算的门控归一化结果。仅在匹配该结构的 W4A16 设备图启用。
3. 导出、审计和打包都检查编译日志中的输入描述与调度名称，重排器也拒绝包含上述旧符号的目标。复查时可在导出目录运行 `grep -En 'node=\[x90_norm_[0-9]+\], kernel=\[\]|Failed to get input desc json of op\[x90_norm_' */build/omg.log`，应无匹配。仍需真机执行确认该异常与系统返回码之间的因果关系。

### 验证范围

- 重新编译 19 张图，其余 39 张沿用 v7。使用相同样例输入并模拟 FP16 舍入，19 张图所有主机参考输出逐元素相等。用 CAModel 抽测 d0a、v0a、p0a 和 ma 中的 18 个归一化对象，最大逐行相对 L2 为 0.0001221 以内。原 W4A8 下载包通过新版插件重建 48 张图并复用 10 张图，58 张 OMC 与目标逐字节一致。
- 主机回放的分块及投机路径前 8 个 token、单行前 4 个 token 均与固定参考一致。注入首图执行错误，分别验证 4 行与 1 行重试、所有宽度失败、出字后禁止重试，以及自检保留失败状态。`isolated_p0b`、`isolated_mp`、`isolated_ma` 以合成输入分别检查前馈后半图、草稿 KV 路径和含 Q 的草稿路径是否能执行并返回有限值。
- 真机复查时先区分 `load_result=failed` 和 `load_result=ok execution=pending`。前者检查初始化阶段，后者结合 `graph_failed` 的图名、`unix_ms` 和 HiAI 日志排查执行。`call_ms` 包含后端首次准备等开销，不能用作纯内核耗时。最终仍以完整自检及真实输入为准。
