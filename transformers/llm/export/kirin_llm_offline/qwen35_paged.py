"""Split at each GQA so the same static OMC can visit any number of 512-token pages."""

import torch
from torch import nn
import qwen35_x90 as base
from qwen35_blocks import delta_block, predictor, predictor_prefill, target
from package_qwen35_w4a8 import PAGE, TARGET_ROWS


class Page(nn.Module):
    def forward(self, query, keys, values, mask):
        score = torch.matmul(query * 0.25, keys.transpose(1, 2) * 0.25) + mask
        # Three width-8 reductions avoid an unsupported dynamic ReduceMax.
        peak = score.reshape(1, 4 if query.shape[1] >= 2048 else 1, -1, PAGE)
        for _ in range(3):
            peak = nn.functional.max_pool2d(peak, (1, 8))
        weights = (score.reshape(-1, PAGE) - peak.reshape(-1, 1)).exp()
        peak = peak.reshape(2, -1, 1)
        mass = (weights.reshape(-1, PAGE) @ torch.ones(PAGE, 1)).reshape(2, -1, 1)
        mixed = torch.matmul(score.softmax(-1), values)
        return mixed, peak, mass


def page_sample(rows):
    rng = torch.Generator().manual_seed(35)
    query = torch.randn(2, rows * 4, 256, generator=rng)
    kv = [torch.randn(2, PAGE, 256, generator=rng) for _ in range(2)]
    positions = torch.arange(PAGE - rows, PAGE).repeat_interleave(4)
    mask = (torch.arange(PAGE)[None, :] > positions[:, None]).float().unsqueeze(0) * -10000.0
    return Page(), [(query, *kv, mask)], ["query", "keys", "values", "mask"], ["mixed", "peak", "mass"]


def qkv(layer, residual, cosine, sine):
    att = layer.self_attn
    x = base.rms(residual, layer.input_layernorm)
    rows = x.shape[1]

    def rotate(t):
        a, b, tail = torch.split(t, [32, 32, 192], dim=-1)
        c, s = cosine, sine
        if rows > 1:
            c, s = torch.cat([cosine] * t.shape[1], 1), torch.cat([sine] * t.shape[1], 1)
        return torch.cat((a * c - b * s, b * c + a * s, tail), -1)

    q, gate = att.q_proj(x).reshape(rows, 8, 512).chunk(2, dim=-1)
    q = rotate(base.rms(q, att.q_norm)).reshape(rows, 2, 4, 256).transpose(0, 1).reshape(2, rows * 4, 256)
    k = rotate(base.rms(att.k_proj(x).reshape(rows, 2, 256), att.k_norm)).transpose(0, 1)
    v = att.v_proj(x).reshape(rows, 2, 256).transpose(0, 1)
    return residual, gate.sigmoid(), q, k, v


class Front(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, hidden, conv, recurrent, cosine, sine, active=None):
        histories, states = [], []
        for i, layer in enumerate(self.block.layers[:3]):
            x = base.rms(hidden, layer.input_layernorm)
            y, c, s = delta_block(layer.linear_attn, x, conv[i : i + 1], recurrent[i], active)
            histories.append(c)
            states.append(s)
            hidden = hidden + y
            hidden = hidden + layer.mlp(base.rms(hidden, layer.post_attention_layernorm))
        return (*qkv(self.block.layers[3], hidden, cosine, sine), torch.cat(histories), torch.cat(states))


class DraftFront(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.block = block

    def forward(self, embedding, hidden, cosine, sine):
        return qkv(self.block.layers[0], self.block.inputs(embedding, hidden), cosine, sine)


class Back(nn.Module):
    def __init__(self, block, draft):
        super().__init__()
        self.layer = block.layers[-1]
        self.final = block.norm if draft else block.final

    def forward(self, residual, gate, mixed):
        rows = residual.shape[1]
        y = mixed.reshape(2, rows, 4, 256).transpose(0, 1).reshape(rows, 8, 256)
        x = residual + self.layer.self_attn.o_proj((y * gate).reshape(1, rows, 2048))
        x = x + self.layer.mlp(base.rms(x, self.layer.post_attention_layernorm))
        return base.rms(x, self.final) if self.final is not None else x


def sample(name, hf):
    if name.startswith("att"):
        return page_sample(int(name[3:]))
    if name == "mp":
        return predictor_prefill(hf)
    draft = name in ("ma", "mb")
    if draft:
        block, cases, _, _ = predictor(hf)
        front = DraftFront(block)
        ins = ["embedding", "hidden", "cosine", "sine"]
    else:
        rows = TARGET_ROWS[name[0]]
        block, cases, ins, _ = target(int(name[1]), rows, hf)
        front = Front(block)
        ins = [ins[i] for i in (0, 1, 2, 5, 6)] + ins[8:]
    args = cases[0]
    ref = base.tensors(block(*args))
    index = 2 if draft else 3
    keys, values, cosine, sine, mask = args[index : index + 5]
    inputs = (*args[:index], cosine, sine, *args[index + 5 :])
    residual, gate, q, k, v, *states = front(*inputs)
    full = torch.cat([keys, k], 1)
    score = (q * 0.25) @ (full.transpose(1, 2) * 0.25) + mask
    mixed = score.softmax(-1) @ torch.cat([values, v], 1)
    back = Back(block, draft)
    for a, b in zip((back(residual, gate, mixed), *states, k, v), ref):
        torch.testing.assert_close(a, b)
    if name.endswith("a"):
        outs = ["residual", "gate", "query", "key_next", "value_next"]
        return front, [inputs], ins, outs + ([] if draft else ["conv_next", "recurrent_next"])
    return back, [(residual, gate, mixed)], ["residual", "gate", "mixed"], ["result"]
