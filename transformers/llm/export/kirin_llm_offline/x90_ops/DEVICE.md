# Kirin X90 线性层验收与测速

每个图的输入是连续 M 行的 FP16 激活。M=1 对应单 token 解码，M>1 测量投机验证时目标模型的一次投影。输入在离线时已生成，测试不含生成草稿、判断接受长度、状态回滚或下一次采样。包内是模型权重，限在有权使用该模型的设备上运行。

将压缩包解到鸿蒙 ARM64 X90 电脑的可执行目录。在该目录运行以下命令。graphs.txt 每行是一个图目录，单宽度包使用 w4a8 和 w4a16，多宽度包使用 m1/w4a8 等名字。

```sh
sha256sum -c SHA256SUMS
chmod +x x90_check
cat graphs.txt
./x90_check --devices
./x90_check . --linear $(cat graphs.txt)
./x90_check . --bench-linear 50 $(cat graphs.txt) > timings.txt
cat timings.txt
```

只测试多宽度包的单 token 和 4 行 W4A8 时可以直接运行以下命令。

```sh
./x90_check . --bench-linear 100 m1/w4a8 m4/w4a8
```

- 需要系统提供 libneural_network_core.so，并能枚举 HIAI_F。设备探测还检查了完整模型的外置权重接口。若仅 HMS_HiAIExecutor_InitWeights 缺失，探测命令会返回非零，仍可单独验证内嵌权重的图。
- x.bin 和 y.bin 使用 FP32 存放可精确表示的 FP16 数值，程序按端口描述符转换并逐行比较。命令应以 0 退出，所有行的 relative_L2 都应小于等于 0.0001。各图的输入、参考输出和 ports.txt 应成套使用。
- 测速前先验算一次，再预热 3 次。取相同常驻图的重复调用，逐次检查输出是否稳定。P50 和 P95 包含主机拷贝、精度转换及同步执行，排除文件读取、首次加载与验算。p50_ms_per_row 按所有验证行均有效分摊。投入使用时，应以每轮真正提交的 token 数为分母，并把草稿、其他层和状态维护计入总耗时。
- 对比时使用同一设备、系统版本和功耗模式，检查换序复测是否受发热影响。需用真机性能工具确认实际执行单元、内存峰值和是否回退。加载失败时保留标准输出、标准错误及系统和驱动版本。
