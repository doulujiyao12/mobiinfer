"""Small host tests. No NPU, pretrained checkpoint or CANN installation needed."""

import tempfile
import unittest
from pathlib import Path

import torch
import numpy as np
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh

from qwen35_blocks import phase_mask
from qwen35_paged import page_sample
from qwen35_w4a8 import Lower, fuse_norms
from norm import normalize_before_query_slice, validate_norm_dispatch
from reference import golden, pack, quantize
from package_qwen35_w4a8 import activation_bits
from package_x90_w4a16 import reorder


def project_model(w, m, bias, device, bits=8):
    n, k = w.shape
    graph = h.make_graph(
        [h.make_node("Gemm", ["x", "weights", "bias"], ["y"], transB=1, name="head")],
        "test",
        [h.make_tensor_value_info("x", 1, [m, k])],
        [h.make_tensor_value_info("y", 1, [m, n])],
        [nh.from_array(w, "weights"), nh.from_array(bias, "bias")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 12)], ir_version=8)
    lower = Lower(model, device, bits)
    assert lower.convert() == [dict(name="head", m=m, k=k, n=n)]
    return model


class TestNormalization(unittest.TestCase):
    @staticmethod
    def graph(width, unit=False, eps=1.e-6):
        init = {"shape": np.array([-1, width]), "eps": np.float32(eps), "exp": np.float32(-0.5),
                "column": np.full((width, 1), 1 if unit else 1. / width, np.float32)}
        nodes = []
        x = "input"
        if width == 1024:
            nodes.extend([h.make_node("MatMul", [x, "column"], ["mu"]),
                          h.make_node("Sub", [x, "mu"], ["center"])])
            x = "center"
        nodes.extend([h.make_node("Reshape", [x, "shape"], ["rows"]),
                      h.make_node("Mul", ["rows", "rows"], ["sq"]),
                      h.make_node("MatMul", ["sq", "column"], ["sum"]),
                      h.make_node("Add", ["sum", "eps"], ["den"]),
                      h.make_node("Pow", ["den", "exp"], ["inv"]),
                      h.make_node("Mul", ["rows", "inv"], ["output"])])
        return h.make_graph(nodes, "norm", [h.make_tensor_value_info("input", 1, [4, width])],
                            [h.make_tensor_value_info("output", 1, [4, width])],
                            [nh.from_array(v, k) for k, v in init.items()])

    def test_row_norms(self):
        for width, op in [(2048, "X90RmsNorm"), (256, "X90RmsNorm"), (128, "X90UnitNorm"), (1024, "X90LayerNorm")]:
            with self.subTest(width=width):
                graph = self.graph(width, op == "X90UnitNorm")
                self.assertEqual(fuse_norms(graph), 1)
                self.assertEqual([n.op_type for n in graph.node], ["Reshape", "Cast", op, "Cast"])
                self.assertEqual(graph.node[0].input[0], "input")
                self.assertEqual(graph.node[-1].output[0], "output")
                self.assertEqual([p.name for p in graph.initializer], ["shape"])

    def test_query_norm_uses_dense_rows_and_raw_gate(self):
        for rows in (1, 4, 16):
            with self.subTest(rows=rows):
                graph = self.graph(256)
                graph.input[0].CopyFrom(h.make_tensor_value_info("input", 1, [rows, 4096]))
                graph.output[0].CopyFrom(h.make_tensor_value_info("output", 1, [rows * 8, 256]))
                graph.output.append(h.make_tensor_value_info("gate", 1, [rows, 8, 256]))
                for k, v in [("dims", [rows, 8, 512]), ("lo", [0]), ("mid", [256]), ("hi", [512]), ("axis", [-1])]:
                    graph.initializer.append(nh.from_array(np.array(v, np.int64), k))
                graph.node[0].input[0] = "query"
                graph.node.insert(0, h.make_node("Slice", ["pairs", "mid", "hi", "axis"], ["gate"]))
                graph.node.insert(0, h.make_node("Slice", ["pairs", "lo", "mid", "axis"], ["query"]))
                graph.node.insert(0, h.make_node("Reshape", ["input", "dims"], ["pairs"]))
                self.assertEqual(fuse_norms(graph), 1)
                self.assertEqual(normalize_before_query_slice(graph), 1)
                self.assertEqual(normalize_before_query_slice(graph), 0)
                x = np.random.default_rng(17).normal(size=(rows, 4096)).astype(np.float32)
                pairs = x.reshape(-1, 8, 512)
                pairs[:, :, 256:] *= 100
                q = pairs[:, :, :256].reshape(-1, 256).astype(np.float16).astype(np.float32)
                expected = (q / np.sqrt((q * q).mean(axis=1, keepdims=True) + 1.e-6)).astype(np.float16)
                # Substitute only the custom op. Execute the actual rewired ONNX edges.
                values = {"input": x}
                for node in graph.node:
                    if node.op_type == "X90RmsNorm":
                        a = values[node.input[0]].astype(np.float32)
                        self.assertEqual(a.shape, (rows * 16, 256))
                        values[node.output[0]] = (a / np.sqrt((a * a).mean(1, keepdims=True) + 1.e-6)).astype(np.float16)
                    else:
                        from onnx.reference import ReferenceEvaluator
                        feed = {v.name: nh.to_array(v) for v in graph.initializer}
                        feed.update(values)
                        values[node.output[0]] = ReferenceEvaluator(node).run(None, feed)[0]
                np.testing.assert_array_equal(values["gate"], pairs[:, :, 256:])
                np.testing.assert_array_equal(values["output"], expected)

    def test_reject_empty_norm_kernel_despite_omg_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "omg.log"
            for bad in ("node=[x90_norm_16], kernel=[].", "Node[x90_norm_3] input name num: 0",
                        "X90_NORM X90RmsNorm 8 256 x90_rms_norm"):
                log.write_text(bad + "\nOMG generate offline model success")
                with self.assertRaises(ValueError):
                    validate_norm_dispatch(log.parent)
            log.write_text("X90_NORM X90RmsNorm 16 256 te_x90rmsnorm_gen_42_1")
            validate_norm_dispatch(log.parent)

    def test_reject_changed_norms(self):
        graph = self.graph(128)
        graph.node.extend([h.make_node("Identity", ["sum"], ["used"])])
        bad_column = self.graph(256)
        bad_column.initializer[-1].CopyFrom(nh.from_array(np.full((256, 1), 0.5, np.float32), "column"))
        for bad in [graph, bad_column, self.graph(2048, eps=1.e-5), self.graph(1024, unit=True)]:
            with self.assertRaises(ValueError):
                fuse_norms(bad)


class TestW4A8(unittest.TestCase):
    def test_w4a16(self):
        rng = np.random.default_rng(16)
        n, k = 512, 192
        w = rng.normal(0, 0.04, (n, k)).astype(np.float32)
        x = rng.normal(size=(16, k)).astype(np.float32)
        x[0, :] = 0
        x[1, 0] = 32
        bias = np.zeros(n, np.float32)
        q, s, c = quantize(w, refine=True)
        host = project_model(w, 16, bias, False, 16)
        self.assertNotIn("Round", {op.op_type for op in host.graph.node})
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        y = ort.InferenceSession(host.SerializeToString(), opts, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
        expected = golden(x.astype(np.float16), q, s, c, 16).astype(np.float16).astype(np.float32)
        self.assertLess(np.linalg.norm(y - expected) / np.linalg.norm(expected), 1e-4)
        device = project_model(w, 16, bias, True, 16).graph
        tensors = {t.name: t.raw_data for t in device.initializer}
        op, = [node for node in device.node if node.op_type == "X90W4A16"]
        for name, old, stride in zip(op.input[1:], pack(q, s, c, 8), (32, 4), strict=True):
            self.assertEqual(tensors[name], reorder(old.tobytes(), k // 64, stride))

    def test_no_mixed_packages(self):
        manifest = {"e0": dict(projections=0), "h0": dict(projections=1)}
        self.assertEqual(activation_bits(manifest), 8)
        manifest["mp"] = dict(projections=3, activation_bits=16)
        with self.assertRaises(ValueError):
            activation_bits(manifest)
        manifest["h0"]["activation_bits"] = 16
        self.assertEqual(activation_bits(manifest), 16)

    def test_wide_input_and_partial_output_tile(self):
        # Three K pieces like down_proj, plus an incomplete N tile like lm_head.
        rng = np.random.default_rng(82)
        n, k = 384, 6144
        w = rng.normal(0.003, 0.014, (n, k)).astype(np.float32)
        w[0, :] = 0
        bias = rng.uniform(-1, 1, n).astype(np.float32)
        x = rng.normal(size=(4, k)).astype(np.float32)
        x[0, :] = 0
        host = project_model(w, 4, bias, False)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        y = ort.InferenceSession(host.SerializeToString(), opts, providers=["CPUExecutionProvider"]).run(
            None, {"x": x}
        )[0]
        ref = np.zeros_like(y)
        for i in range(0, k, 2048):
            q, s, c = quantize(w[:, i : i + 2048], refine=True)
            ref += golden(x[:, i : i + 2048].astype(np.float16), q, s, c, 8).astype(np.float16)
        ref += bias
        np.testing.assert_array_equal(y[0], bias)
        self.assertLess(np.linalg.norm(y - ref) / np.linalg.norm(ref), 1e-4)
        device = project_model(w, 4, bias, True).graph
        constants = {t.name: t for t in device.initializer}
        self.assertNotIn("weights", constants)
        parts = [op for op in device.node if op.op_type == "X90W4A8"]
        self.assertEqual(len(parts), 3)
        for op in parts:
            packed, scales = [nh.to_array(constants[name]) for name in op.input[1:]]
            self.assertEqual((packed.dtype, packed.size), (np.uint8, 512 * 2048 // 2))
            self.assertEqual((scales.dtype, scales.size), (np.float16, 512 * 2048 // 32))

    def test_split_attention(self):
        # Compare arbitrary nonaligned prefixes and a partial final page to a
        # single FP64 softmax. Distinct page offsets catch unweighted averaging.
        for rows in (1, 4, 16, 512):
            page, cases, _, _ = page_sample(rows)
            query, keys, values, mask = cases[0]
            past = keys.flip(1) + 1.25
            old = page(query, past, -values, torch.zeros_like(mask))
            new = page(query, keys, values, mask)
            pivot = torch.maximum(old[1], new[1])
            a, b = (old[1] - pivot).exp() * old[2], (new[1] - pivot).exp() * new[2]
            result = (a * old[0] + b * new[0]) / (a + b)
            logits = query.double() @ torch.cat([past, keys], 1).double().transpose(1, 2) / 16.0
            expected = (logits + torch.cat([torch.zeros_like(mask), mask], -1)).softmax(-1) @ torch.cat(
                [-values, values], 1
            ).double()
            torch.testing.assert_close(result.double(), expected, atol=2.0e-6, rtol=2.0e-5)

    def test_mask(self):
        cosine, sine, mask = phase_mask(510, 4)
        self.assertEqual(list(mask.shape), [1, 16, 516])
        self.assertTrue((mask[:, :, :510] == 0).all())
        self.assertTrue((mask[:, :, 510:512] < -1000).all())
        for i in range(4):
            self.assertTrue((mask[:, 4 * i : 4 * i + 4, 512 : 513 + i] == 0).all())
            self.assertTrue((mask[:, 4 * i : 4 * i + 4, 513 + i :] < -1000).all())
        np.testing.assert_allclose((cosine**2 + sine**2).numpy(), 1, atol=2e-7)


if __name__ == "__main__":
    unittest.main()
