# HarmonyOS X90 PC-NPU plugin

The PC plugin shares the phone SDK v1 request layout and provides its own entry point, tokenizer, history and NNRT session. It reuses the X90 paged scheduler from `transformers/llm/export/kirin_llm_offline/runtime`. Keep the app's phone SDK and PC lock files independent.

## Build and stage

From the engine repository root, set `OH` to the OpenHarmony native SDK, `APP` to the app root and `OUT` to a writable staging directory. The device directory must come from the paged X90 export described in `QWEN35_PAGED.md`. The package directory must be new.

```sh
export OUT="$(mktemp -d)"
bash project/harmony/pc_npu/build.sh
cp "$OUT/libmobi_pc_npu.so" "$APP/entry/libs/arm64-v8a/"
cp "$OUT/mobi_pc_npu.h" "$OUT/SHA256SUMS" "$APP/entry/src/main/cpp/pc_npu/"
export EXPORT=transformers/llm/export/kirin_llm_offline
python "$EXPORT/package_pc_npu.py" "$PAGED/device" "$OUT/model" --model "$QWEN35"
```

The staging script verifies graph asset digests and generates the app config and binary tokenizer. Only the contents of `model/` belong in [the ModelScope repository](https://www.modelscope.cn/models/fengerhu1/Qwen3.5-2B-X90-W4A8-Paged). The app accesses it anonymously.

## Host verification

Use the same export's ONNX reference graphs and manifests under `PAGED`. The test library links the production PC plugin with an ONNX callback in place of NNRT. It checks loading the staged package, history, reservation, cancellation, UTF-8 streaming and final output. Test the compiled OMC graphs on X90 separately.

```sh
bash project/harmony/pc_npu/build_host_test.sh
python "$EXPORT/replay_qwen35_x90.py" --root "$PAGED" --pc-library "$OUT/pc_test.so" \
  --pc-config "$OUT/model/config.json" --limit 24
python "$EXPORT/replay_qwen35_x90.py" --root "$PAGED" --pc-library "$OUT/pc_test.so" \
  --pc-config "$OUT/model/config.json" --image "$IMAGE" --text '图片中的主要内容是什么？'
```

## Executor failures on X90

The App uses `keepResident` for all successfully loaded graphs, including across image, prefill and decode phases. It ignores the old file budget in existing downloads. Use `X90_KEEP_RESIDENT=1` with the rebuilt W4A8 CLI to exercise this cache policy. The app additionally selects the prefill tile width automatically. NNRT can retry the same embedded OMC through a read-only mapped buffer if file-based executor construction returned null. The phone backend retains its bounded cache.

With the host test library built, run the command below from the engine repository root. Failure injection exists only in the test library. The second request after chat reset should reuse the selected four-row path and report `graph_loads=0`.

```sh
PC_TEST_REJECT=p0a PC_TEST_REPEAT=1 python "$EXPORT/replay_qwen35_x90.py" \
  --root "$PAGED" --pc-library "$OUT/pc_test.so" --pc-config "$OUT/model/config.json" --limit 13
```

Set `PC_TEST_REJECT=p0a,v0a` for single-row prefill without MTP. Rejecting `p0a,v0a,d0a` should fail with the three graph names and the results of two control probes. Real driver diagnostics require the device. In the App, enable Debug before loading, reproduce the failure, then use the copy button below PC-NPU. No prompt or generated text is included in the plugin's diagnostic lines.
