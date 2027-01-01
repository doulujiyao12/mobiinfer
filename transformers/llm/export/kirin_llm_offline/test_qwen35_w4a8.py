"""Small host tests. No NPU, pretrained checkpoint or CANN installation needed."""

import unittest

import torch
import numpy as np
import onnxruntime as ort
from onnx import helper as h, numpy_helper as nh

from qwen35_blocks import phase_mask
from qwen35_paged import page_sample
from qwen35_w4a8 import Lower
from reference import golden, quantize


def project_model(w, m, bias, device):
    n, k = w.shape
    graph = h.make_graph(
        [h.make_node("Gemm", ["x", "weights", "bias"], ["y"], transB=1, name="head")],
        "test",
        [h.make_tensor_value_info("x", 1, [m, k])],
        [h.make_tensor_value_info("y", 1, [m, n])],
        [nh.from_array(w, "weights"), nh.from_array(bias, "bias")],
    )
    model = h.make_model(graph, opset_imports=[h.make_opsetid("", 12)], ir_version=8)
    lower = Lower(model, device)
    assert lower.convert() == [dict(name="head", m=m, k=k, n=n)]
    return model


class TestW4A8(unittest.TestCase):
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
