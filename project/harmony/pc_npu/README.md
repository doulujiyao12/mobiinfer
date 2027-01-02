# HarmonyOS X90 PC-NPU plugin

The PC plugin shares the phone SDK v1 request layout and provides its own entry point, tokenizer, history and NNRT session. It reuses the X90 paged scheduler from `transformers/llm/export/kirin_llm_offline/runtime`. Keep the app's phone SDK and PC lock files independent.

## Build and stage

From the engine repository root, set `OH` to the OpenHarmony native SDK, `APP` to the app root and `OUT` to a writable staging directory. The device directory must come from the paged X90 export described in `QWEN35_PAGED.md`. The package directory must be new. For v8, prepare `X90_W4A16_PATH`, `X90_PREFIX_PATH` and `X90_CONTROLS` as described below before running build.sh. A build without the upgrade still supports standalone W4A16 models. It runs old W4A8 packages at their original precision.

```sh
export OUT="$(mktemp -d)"
bash project/harmony/pc_npu/build.sh
cp "$OUT/libmobi_pc_npu.so" "$APP/entry/libs/arm64-v8a/"
cp "$OUT/mobi_pc_npu.h" "$OUT/SHA256SUMS" "$APP/entry/src/main/cpp/pc_npu/"
export EXPORT=transformers/llm/export/kirin_llm_offline
python "$EXPORT/package_pc_npu.py" "$PAGED/device" "$OUT/model" --model "$QWEN35"
```

The staging script verifies graph asset digests and generates the app config and binary tokenizer. The app still downloads the [original W4A8 package](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-2B-X90-W4A8-Paged). Keep that release intact. Standalone W4A16 packages use `kirin_x90_paged_w4a16_v1` and load directly.

## X90 resident v8

For the original ModelScope W4A8 download, update the plugin and keep the downloaded files. Rebuild the embedded upgrade with `package_x90_w4a16.py`. Its `X90A2` span table accounts for changed constant offsets after device normalization fusion. Both builds reject obsolete `X90A1` blobs. A standalone W4A16 package uses its own kernels, so regenerate that package to get the fix if the log says `weights=direct`.

Regenerate the v8 upgrade even if the old table already says `X90A2`. In v7, OMG reported missing input descriptors and empty kernel names for query RMSNorm in the 18 front graphs and the draft query graph. v8 normalizes independent 256-wide rows before selecting Q. The gate keeps its original values. The exporter and packaging checks reject the affected output.

`preflight=ok scope=construct_only` and `load_result=ok execution=pending` confirm initialization. Check `level=run_ok` for execution. If loading itself fails, copy `load_result=failed` and the preceding lines. For `OH_NNExecutor_RunSync` failures, correlate `unix_ms` with NNRT and HiAI logs. `call_ms` covers the backend call including any first-use preparation.

On `OH_NN_FAILED(1)` during W4A16 prefill, a normal request may retry the matching target graph family at 4 and then 1 row with fresh request state. It keeps resident graphs and never retries after emitting a token. Self-test preserves each failing width. After a RunSync failure, `isolated_p0b`, `isolated_mp` and `isolated_ma` check execution and finite results on synthetic input for the FFN half, draft KV path and draft query path respectively. These three checks do not establish numerical accuracy.

W4A16 now streams packed weight chunks directly from GM to UB at every row count. The new X90 normalization kernels use FP32 reductions for RMSNorm, unit normalization and centered visual LayerNorm. The host reference, prefix fixture and acceptance thresholds are unchanged. See [X90 device evidence and simulator checks](../../../transformers/llm/export/kirin_llm_offline/x90_ops/ASCENDC_RSI.md).

For the fixed self-test, `qkv_norm_ratio` and `qkv_cos` compare the first checked row in each call with its reference. Both should be near one. `qkv_l2` remains the maximum relative error over all checked rows. Compare `isolated_f_top` with `isolated_h_top` on the same vector. Both should return token 109266. Include `vision` and the warm repeat cases in any follow-up report.

The PC plugin defaults to `block` for the shipped W4A16 path. It uses paged prefill with 16-row projection tiles and one-row greedy decode. Set `pc_decode` to `mtp` in a test configuration to opt into speculative decoding. The PC-only `MOBI_PC_SELF_TEST` request uses both schedules without changing the chat, agent prefix or selected schedule. Keep every loaded graph until unload.

Build the reference blob from the matching W4A16 host export. The full release needs this file. Without it, the host and device can still build but the self-test reports missing reference data. The reference is specific to this Qwen3.5-2B export. Regenerate it when changing the model or quantization.

- Ordinary chats with the matching three-token prefix compare the embeddings, first QKV projection and twelve causal residual rows. The stored reference contains three rows per layer. A tied-weight check compares a sampled output logit per available shard with the matching embedding dot product. Only aggregate errors are logged. A gross projection mismatch before streaming retries with one-row prefill and fresh state. A failed retry, embedding mismatch or output-head mismatch returns an error.
- The fixed self-test also checks the last prompt row, independently feeds the saved final vector to all vocabulary shards, exercises six attention widths with analytic inputs, and runs ViT on synthetic patches. A device build with embedded probes also runs the standalone W4A16 projection. The full report travels in the result callback independently of the bounded log window. Only the fixed fixture emits token IDs.
- Engineering thresholds are relative L2 of 0.02 for embeddings, 0.1 for first QKV, 0.3 for residuals or sampled vision features, 0.05 for isolated sampled logits, scaled absolute error 0.08 for tied logits and absolute error 0.02 for analytic attention. The greedy token check is exact. Check the first divergence before attributing small token differences to a kernel.
- Use `block_repeat` and `mtp_repeat` with `loads=0` to compare warm rates. `hot_*_ms` totals only previously executed graphs by family. First use can include graph conversion and executor creation. These short probes do not estimate long-context throughput.

## W4A16 package upgrade introduced in v5

The PC app defaults to W4A16 for the existing W4A8 download when the plugin includes the upgrade. Each projection graph is reconstructed once on demand in a temporary private buffer. The plugin stores instructions, descriptors and a table for rearranging the packed INT4 and FP16 metadata. Both source and output CRCs must match before NNRT sees the buffer. The token embeddings and attention graphs are shared. An incompatible download fails with `step=repack_w4a16`. The plugin never overwrites a downloaded file. For W4A8 experiments only, set `activation_bits` to 8 in a separate copy of the original W4A8 config. The W4A16 package rejects this override.

Use the original compiler workspace for `OLD_EXPORT`, its downloaded PC model for `OLD_MODEL`, the matching source checkpoint for `QWEN35`, and a new export path for `PAGED`. The new workspace references the original frozen graphs. The packaged device and app directories are self-contained. The controls come from x90_ops/build_controls.py as in the v4 section.

```bash
export EXPORT="$PWD/transformers/llm/export/kirin_llm_offline"
export OUT="$(mktemp -d)"
W4A8_EXPORT="$OLD_EXPORT" ACTIVATION_BITS=16 bash "$EXPORT/build_qwen35_w4a8.sh" "$PAGED" "$QWEN35"
python "$EXPORT/package_pc_npu.py" "$PAGED/device" "$OUT/model" --model "$QWEN35"
export X90_W4A16_PATH="$OUT/w4a16.bin"
python "$EXPORT/package_x90_w4a16.py" "$OLD_EXPORT" "$OLD_MODEL" "$OUT/model" "$X90_W4A16_PATH"
g++ -std=c++17 -O2 -I"$EXPORT/runtime" project/harmony/pc_npu/test_w4a16.cpp -lz -o "$OUT/compare"
"$OUT/compare" "$X90_W4A16_PATH" "$PAGED/device/graphs.txt" "$OLD_MODEL" "$OUT/model"
export X90_PREFIX_PATH="$OUT/quality.bin"
python "$EXPORT/build_x90_prefix.py" "$PAGED" "$X90_PREFIX_PATH"
bash project/harmony/pc_npu/build.sh
```

Use the copy commands above to update the App. Check `activation=w4a16 weights=repack_w4a8` for a reused download, or `weights=direct` for a standalone package. On rejection at every target width, only the W4A16 synthetic probe runs in W4A16 mode. The five real graph probes still test their executor construction. The first successful executor and first successful RunSync have separate log entries.

## Host verification

Use the same export's ONNX reference graphs and manifests under `PAGED`. The test library links the production PC plugin with an ONNX callback in place of NNRT. It checks loading the staged package, history, reservation, cancellation, UTF-8 streaming and final output. Test the compiled OMC graphs on X90 separately. With X90_W4A16_PATH set, use PC_TEST_REPACK=1 with the old config and PC_TEST_REPACK=0 with the direct config to check precision selection. The separate compare executable checks actual OMC reconstruction.

```sh
bash project/harmony/pc_npu/build_host_test.sh
PC_TEST_SELF=1 python "$EXPORT/replay_qwen35_x90.py" --root "$PAGED" --pc-library "$OUT/pc_test.so" \
  --pc-config "$OUT/model/config.json"
PC_TEST_CORRUPT=p0a python "$EXPORT/replay_qwen35_x90.py" --root "$PAGED" --pc-library "$OUT/pc_test.so" \
  --pc-config "$OUT/model/config.json" --text '你是谁？' --limit 12
python "$EXPORT/replay_qwen35_x90.py" --root "$PAGED" --pc-library "$OUT/pc_test.so" \
  --pc-config "$OUT/model/config.json" --limit 24
python "$EXPORT/replay_qwen35_x90.py" --root "$PAGED" --pc-library "$OUT/pc_test.so" \
  --pc-config "$OUT/model/config.json" --image "$IMAGE" --text '图片中的主要内容是什么？'
```

## Executor failures on X90

The App uses `keepResident` for all successfully loaded graphs, including across image, prefill and decode phases. It ignores the old file budget in existing downloads. Use `X90_KEEP_RESIDENT=1` with the rebuilt W4 CLI to exercise this cache policy. The app additionally selects the prefill tile width automatically. NNRT can retry the same embedded OMC through a read-only mapped buffer if file-based executor construction returned null. The phone backend retains its bounded cache.

With the host test library built, run the command below from the engine repository root. Failure injection exists only in the test library. The second request after chat reset should reuse the selected four-row path and report `graph_loads=0`.

```sh
PC_TEST_REJECT=p0a PC_TEST_REPEAT=1 python "$EXPORT/replay_qwen35_x90.py" \
  --root "$PAGED" --pc-library "$OUT/pc_test.so" --pc-config "$OUT/model/config.json" --limit 13
```

Set `PC_TEST_REJECT=p0a,v0a` for single-row prefill without MTP. Rejecting `p0a,v0a,d0a` should fail with the three graph names and the results of the five control probes. Real driver diagnostics require the device. In the app use the copy button below PC-NPU after loading. The optional `mobi_pc_logs_v1` symbol exposes a bounded in-memory snapshot even after a failed auto-load with Debug off. No prompt or generated text is included in the plugin's diagnostic lines.

## X90 resident v4

The v4 MTP session constructs `p0a` before loading embeddings. A null executor can trigger an original buffer retry with [HiAI NPU-only settings](https://developer.huawei.com/consumer/en/doc/harmonyos-references/cannkit-hiai-options-8h/) and then an alternate OMC. The [HiAI helper](https://developer.huawei.com/consumer/en/doc/harmonyos-references/cannkit-hiai-helper-8h/) provides the version and optional compatibility evidence. Successful probes remain resident under the scheduler's cache keys. A preflight success proves executor and tensor setup. Look for `level=run_ok` after the first RunSync and output copy, then `done rows=` for the request.

Use the original CANN export workspace for `PAGED`, the matching App model directory for `MODEL`, and the CANN 9.2 installation for `SDK`. Keep the original `build`, `manifest.json` and `model.onnx` for each graph. Use a new `REBUILT` directory. The two build directories must be separate.

```bash
export EXPORT="$PWD/transformers/llm/export/kirin_llm_offline"
export REBUILT="$(mktemp -d)"
export PAGED MODEL SDK
export X90_COMPACT_PATH="$REBUILT/native.bin"
export X90_CONTROLS="$REBUILT/controls/device"
python "$EXPORT/x90_ops/build_controls.py" --sdk "$SDK" --out "$REBUILT/controls" &&
(
    cd "$EXPORT" || exit 1
    python -c 'from package_x90_compact import NAMES; print(*NAMES, sep="\n")' |
        xargs -P 4 -n 1 python package_x90_compact.py "$PAGED" "$REBUILT" --sdk "$SDK" --native-io --compile
) &&
python "$EXPORT/package_x90_compact.py" "$PAGED" "$REBUILT" --sdk "$SDK" --native-io --model "$MODEL" --out "$X90_COMPACT_PATH" &&
bash project/harmony/pc_npu/build.sh
```

The v4 alternate uses the precision of the original NPU subgraph ports. It removes redundant outer CastT nodes, including eleven in p0a. Existing tensor copies perform float conversions. Inputs originally consumed as FP32 retain FP32. The packager compares tensor names, shapes, aliases, internal edge precision, weights and executable W4A8 code for every graph. X90C2 adds the original weight offset to X90C1 records so the loader can move the unmodified weights to the new offset inside a private mapping. The CRC checks cover both files. No model download or persistent weight copy is needed. The plugin reuses the first successful alternate for subsequent graphs where available.

After target construction fails at every width, the plugin runs two synthetic single-op graphs and one W4A8 graph with Cast and Slice. The mixed and isolated W4A8 kernels have matching instructions. Each check compares every output row with its own rounded reference at relative L2 tolerance 1e-4. Model controls h0, mp, p0b, att1 and e0 only probe loading. See [the Ascend C experiments](../../../transformers/llm/export/kirin_llm_offline/x90_ops/ASCENDC_RSI.md) for the compiler setup and how to interpret failures. The v4 alternate still requires validation on X90 hardware.
