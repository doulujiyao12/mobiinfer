"""Build an isolated X90 CANN Kit project and verify the OMC payload."""
import configparser
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def run(command, folder, env, log, timeout=180):
    with log.open("a") as stream:
        result = subprocess.run(command, cwd=folder, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"{command[0]} exited {result.returncode}, see {log}")


def isolate(sdk, headers, root):
    # Keep all host, parser and device search paths inside the selected SDK.
    if not (sdk / "include/register/op_def_registry.h").is_file():
        raise FileNotFoundError(sdk / "include/register/op_def_registry.h")
    tools = sdk / "omg/tools"
    ddk = root / "ddk"
    platform = ddk / "tools/platform/kirinx90"
    hiai = ddk / "tools/tools_omg/master"
    package = tools / "tools_ascendc/package"
    for name in ("config", "lib64", "ops"):
        shutil.copytree(tools / "platform/kirinx90" / name, platform / name, symlinks=True)
    shutil.copytree(tools / "tools_omg/master", hiai, symlinks=True)
    for name, target in (("ddk/ai_ddk_lib/include", sdk / "include"), ("ddk/ccec_compiler", sdk / "tools/bisheng_compiler"),
                         ("ddk/tikcpp", sdk / "tools/tikcpp"), ("tools/tools_ascendc", tools / "tools_ascendc")):
        link = ddk / name
        link.parent.mkdir(exist_ok=True, parents=True)
        link.symlink_to(target, target_is_directory=True)
    home = root / "home"
    home.mkdir()
    env = dict(os.environ, HOME=str(home), DDK_PATH=str(ddk), TOOLCHAIN_HOME=str(ddk),
               HIAI_VERSION=str(hiai), CCE_LIB_DIR=str(hiai / "lib64"), SOC_VERSION="kirinx90",
               LD_LIBRARY_PATH=f"{hiai}/lib64:{platform}/lib64",
               PYTHONPATH=f"{package}/python:{platform}/ops/impl",
               PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python",
               PATH=f"{ddk}/ddk/ccec_compiler/bin:{package}:{os.environ['PATH']}")
    return platform, hiai, package, env


def mobile_host(sdk, headers, host, plugin, platform, hiai, package, root, build):
    # The mobile opbuild and OMG share libai_register's tiling registry.
    # CANN 9.2's inline StructSizeInfoBase uses a different map/key type.
    # Preinclude only the mobile registry header. Never add the old include
    # directory, its shared libraries or its compiler to the search paths.
    mobile = sdk / "omg/ddk/ai_ddk_lib/include/register/tilingdata_base.h"
    if not mobile.is_file():
        mobile = Path(headers) / "register/tilingdata_base.h"
    if not mobile.is_file() or mobile.samefile(sdk / "include/register/tilingdata_base.h"):
        raise ValueError("Mobile tiling registry required for Kit 7.0.1.1. Supply --headers with the mobile include root")
    inc = sdk / "include"
    dirs = ("", "experiment", "experiment/platform", "experiment/metadef", "experiment/runtime",
            "ascendc", "ascendc/highlevel_api", "ascendc/highlevel_api/tiling")
    library = platform / "lib64/libcustom_op.so"
    with (root / "project.log").open("a") as log:
        print(f"cann={sdk} host={inc} mobile_tiling={mobile.resolve()} opbuild={package / 'opbuild'}", file=log)
    build("g++", "-std=c++17", "-O2", "-shared", "-fPIC", "-include", mobile, host, plugin,
          *(f"-I{inc / sub}" for sub in dirs),
          "-L", hiai / "lib64", "-lai_register", "-lgraph_host", "-ltiling_api", "-lplatform", "-o", library)
    auto = root / "autogen"
    auto.mkdir()
    build(package / "opbuild", library, auto)
    return auto


def descriptor(name, dtype):
    return dict(name=name, param_type="required", format=["ND"], type=[dtype])


def project(sdk, headers, root, bits, m, k, n, embedding=False):
    platform, hiai, package, env = isolate(sdk, headers, root)
    op = "X90W4Embedding" if embedding else f"X90W4A{bits}"
    spec = dict(op=op, input_desc=[descriptor("x", "int32" if embedding else "fp16"), descriptor("w", "uint8"), descriptor("meta", "fp16")],
                output_desc=[descriptor("y", "fp16")])
    (root / "spec.json").write_text(json.dumps([spec], indent=2))
    log = root / "project.log"

    def build(*cmd):
        run(cmd, root, env, log)

    build(sys.executable, package / "msopgen", "gen", "-i", "spec.json", "-f", "onnx", "-c", "ai_core-kirinx90",
          "-out", "project", "-lan", "cpp")
    src = root / "project"
    host = next((src / "op_host").glob("*.cpp"))
    plugin = next((src / "framework/onnx_plugin").glob("*plugin.cc"))
    text = host.read_text()
    original = "*y_shape = *x1_shape;"
    if text.count(original) != 1:
        raise RuntimeError("Unexpected msopgen InferShape template")
    common = """const auto* w = context->GetInputShape(1);
    const auto* meta = context->GetInputShape(2);
    if (!x1_shape || !w || !meta || !y_shape || x1_shape->GetDimNum() != 2 ||
"""
    if embedding:
        guard = common + """        x1_shape->GetDim(0) != 1 || x1_shape->GetDim(1) != 1 ||
        w->GetDimNum() != 1 || w->GetDim(0) != 62080 * 1024 ||
        meta->GetDimNum() != 1 || meta->GetDim(0) != 62080 * 64) {
        return GRAPH_FAILED;
    }
    *y_shape = *x1_shape;
    y_shape->SetDim(1, 2048);"""
        text = text.replace("context->GetInputDataType(0)", "ge::DT_FLOAT16")
    elif m is not None:
        guard = common + f"""        x1_shape->GetDim(0) != {m} || x1_shape->GetDim(1) != {k} ||
        w->GetDimNum() != 1 || w->GetDim(0) != {n*k//2} ||
        meta->GetDimNum() != 1 || meta->GetDim(0) != {n*k//32}) {{
        return GRAPH_FAILED;
    }}
    *y_shape = *x1_shape;
    y_shape->SetDim(1, {n});"""
    else:
        guard = common + """        w->GetDimNum() != 1 || meta->GetDimNum() != 1) {
        return GRAPH_FAILED;
    }
    const auto rows = x1_shape->GetDim(0);
    const auto width = x1_shape->GetDim(1);
    const auto bytes = w->GetDim(0);
    if (rows <= 0 || (rows > 8 && rows % 8) || width <= 0 || width > 2048 || width % 64 ||
        bytes <= 0 || bytes % (width * 128) || bytes != meta->GetDim(0) * 16) {
        return GRAPH_FAILED;
    }
    *y_shape = *x1_shape;
    y_shape->SetDim(1, bytes / width * 2);"""
    host.write_text(text.replace(original, guard))
    auto = mobile_host(sdk, headers, host, plugin, platform, hiai, package, root, build)
    ini = auto / "aic-kirinx90-ops-info.ini"
    config = platform / "config"
    util = src / "cmake/util"
    build(sys.executable, package / "install_custom_opinfo.py", "-i", ini, "-t", config / "npu_custom_opinfo.json")
    build(sys.executable, util / "parse_ini_to_json.py", ini, config / "aic-kirinx90-ops-info.json")
    parsed = configparser.ConfigParser()
    parsed.read(ini)
    name = parsed[op]["opFile.value"]
    interface = parsed[op]["opInterface.value"]
    impl = platform / "ops/impl/custom"
    impl.mkdir(exist_ok=True)
    shutil.copyfile(auto / "op_proto.h", impl / "op_proto.h")
    (auto / "custom_compile_options.ini").touch()
    # The 7.0.1.1 generated wrapper uses a legacy include path. CANN 9.2's
    # kernel_operator.h supplies both workspace functions it references.
    (impl / "inner_interface").mkdir()
    (impl / "inner_interface/inner_kernel_operator_intf.h").write_text('#include "kernel_operator.h"\n')
    source = (root / ("embedding.cpp" if embedding else "linear.cpp")).read_text()
    defines = "" if m is None else f"#define X90_M {m}\n#define X90_K {k}\n#define X90_N {n}"
    (impl / f"{name}.cpp").write_text(f"""#include "kernel_operator.h"
#define X90_BITS {bits}
{defines}
#define X90_OMC_ENTRY {interface}
{source}
""")
    build(sys.executable, util / "ascendc_impl_build.py", ini, "", "", impl, impl, auto)
    adapter = (impl / "dynamic" / f"{name}.py").read_text()
    include = '    options.append("-I" + tikcpp_path)'
    if adapter.count(include) != 1:
        raise RuntimeError("Unexpected msopgen adapter")
    if m is None and not embedding:
        options = """    rows, width = (int(v) for v in __inputs__[0]["shape"])
    n = 2 * int(__inputs__[1]["shape"][0]) // width
    options.extend([f"-DX90_M={min(8, rows)}", f"-DX90_ROWS={rows}", f"-DX90_K={width}", f"-DX90_N={n}"])
    print("X90_PROJECTION", rows, width, n, kernel_name)
"""
        adapter = adapter.replace(include, options + include)
    (impl / f"{name}.py").write_text(adapter.replace(include, '    options.append("-I" + PYF_PATH)\n' + include))
    return op, hiai / "omg", env


def align_text(root):
    # V300 can fetch one more vector block after SEND. Fill the unused words
    # in the final 256-byte block with SEND at link time, before OMG packs it.
    script = root / "align.ld"
    script.write_text("SECTIONS { .text 0 : { *(.text*) . = ALIGN(256); } = 0x170000c0 }\n")
    return script


def configure_linker(root, sdk, env, compact=False):
    # Kit 7.0.1.1 resolves ld.lld via PATH. Limit the linker script to
    # the final device link of this isolated project. Leave -r links alone.
    linker = root / "linker"
    linker.mkdir()
    wrapper = linker / "ld.lld"
    wrapper.write_text("""#!/bin/sh
set -eu
case " $* " in
    *" -r "*) ;;
    *" -m aicorelinux "*)
        if [ "$X90_COMPACT_ELF" = 1 ]; then
            set -- "$@" -x -S -z max-page-size=16
        fi
        set -- "$@" -T "$X90_SCRIPT" ;;
esac
exec "$X90_LD" "$@"
""")
    wrapper.chmod(0o700)
    env.update(PATH=f"{linker}:{env['PATH']}", X90_LD=str(sdk / "tools/bisheng_compiler/bin/ld.lld"),
               X90_SCRIPT=str(align_text(root)), X90_COMPACT_ELF="1" if compact else "0")


def compile_model(sdk, headers, root, bits, m, k, n, packed, params, pad_text=False):
    import onnx
    from onnx import helper as h, numpy_helper as nh, TensorProto as tensor

    op, omg, env = project(sdk, headers, root, bits, m, k, n)
    node = h.make_node(op, ["x", "w", "meta"], ["y"], name="projection")
    graph = h.make_graph([node], "projection", [h.make_tensor_value_info("x", tensor.FLOAT16, [m, k])],
                         [h.make_tensor_value_info("y", tensor.FLOAT16, [m, n])],
                         [nh.from_array(packed.ravel(), "w"), nh.from_array(params.ravel(), "meta")])
    onnx.save(h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=8), root / "model.onnx")
    if pad_text:
        configure_linker(root, sdk, env)
    log = root / "omg.log"
    run([omg, f"--model={root}/model.onnx", "--framework=5", f"--output={root}/model",
         f"--input_shape=x:{m},{k}", "--target=omc", "--platform=kirinx90", "--weight_data_type=FP16"],
        root, env, log)
    text = log.read_text(errors="replace")
    partitions = re.findall(r"partition type NPU:(\d+), CPU:(\d+), GPU:(\d+), ISP:(\d+)", text)
    if (set(partitions) != {("1", "0", "0", "0")} or "SaveCompiledModelToFile SUCCESS" not in text
            or "OMG generate offline model success" not in text):
        raise RuntimeError(f"Missing single NPU partition or success markers in {log}")
    binary, = (root / "kernel_meta").glob("*.o")
    if pad_text:
        sections = subprocess.check_output([sdk / "tools/bisheng_compiler/bin/llvm-objdump", "-h", binary], text=True)
        match = re.search(r"\s\.text\s+([0-9a-fA-F]+)\s", sections)
        if not match or int(match[1], 16) % 256:
            raise RuntimeError("Expected 256-byte aligned device text section")
    kernel = json.loads(binary.with_suffix(".json").read_text())["kernelName"]
    omc = (root / "model.omc").read_bytes()
    for label, data in [("packed", packed.tobytes()), ("metadata", params.tobytes()), ("kernel", binary.read_bytes())]:
        if data not in omc:
            raise RuntimeError(f"{label} not found byte for byte in OMC")
    return binary, kernel
