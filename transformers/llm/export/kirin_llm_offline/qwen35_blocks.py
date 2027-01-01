"""Causal target verification and native one-layer MTP for the X90 static export."""

import copy

import torch
from torch import nn

import qwen35_x90 as base

from package_qwen35_w4a8 import TILE as CHUNK

CAPACITY = base.CAPACITY
INPUTS = ["hidden", "conv", "recurrent", "keys", "values", "cosine", "sine", "mask"]
OUTPUTS = ["result", "conv_next", "recurrent_next", "key_next", "value_next"]


def delta_block(att, x, history, state, active=None):
    m = x.shape[1]
    buf = torch.cat((history, att.in_proj_qkv(x)), dim=1)
    mixed = sum(buf[:, i : i + m] * att.conv1d.weight[:, 0, i] for i in range(4))
    q, k, v = nn.functional.silu(mixed).reshape(m, 3, 16, 128).unbind(1)
    q = base.normalize(q, 1e-6, False)
    k = base.normalize(k, 1e-6, False)
    beta = att.in_proj_b(x).sigmoid().reshape(m, 16, 1, 1)
    t = att.in_proj_a(x) + att.dt_bias
    sp = t.relu() + torch.log(1 + torch.exp(-t.abs()))
    decays = torch.exp(-att.A_log.exp() * sp).reshape(m, 16, 1, 1)
    if active is not None:
        # A padded row must be an identity transition even when the four-tap
        # convolution is still producing nonzero values from the valid prefix.
        decays = decays * active + (1.0 - active)
        beta = beta * active
    outputs, states, histories = [], [], []
    for i in range(m):
        key = k[i].reshape(16, 1, 128)
        state = (state.reshape(1, 16, 128, 128) * decays[i : i + 1]).reshape(16, 128, 128)
        update = (v[i].reshape(16, 1, 128) - torch.matmul(key, state)) * beta[i]
        state = state + torch.matmul(key.transpose(1, 2), update)
        outputs.append(torch.matmul(q[i].reshape(16, 1, 128) * (128**-0.5), state).reshape(1, 1, 16, 128))
        if active is None:
            states.append(state.unsqueeze(0))
            histories.append(buf[:, i + 1 : i + 4])
    y = base.normalize(torch.cat(outputs, 1), att.norm.variance_epsilon) * att.norm.weight
    y = y * nn.functional.silu(att.in_proj_z(x).reshape(1, m, 16, 128))
    out = att.out_proj(y.reshape(1, m, 2048))
    if active is not None:
        # Select the correct 3-row history at the host, return just ONE recurrent state.
        return out, buf, state.unsqueeze(0)
    return out, torch.cat(histories), torch.cat(states)


def attention_block(att, x, keys, values, cos, sin, mask):
    def rotate(t):
        a, b, tail = torch.split(t, [32, 32, 192], dim=-1)
        # X90 cannot broadcast an interior dimension of a 3D Mul at M>1.
        if t.shape[0] > 1:
            c = torch.cat([cos] * t.shape[1], dim=1)
            s = torch.cat([sin] * t.shape[1], dim=1)
        else:
            c, s = cos, sin
        return torch.cat((a * c - b * s, b * c + a * s, tail), dim=-1)

    m = x.shape[1]
    q, gate = att.q_proj(x).reshape(m, 8, 512).chunk(2, dim=-1)
    q = rotate(base.rms(q, att.q_norm)).reshape(m, 2, 4, 256).transpose(0, 1).reshape(2, m * 4, 256)
    k = rotate(base.rms(att.k_proj(x).reshape(m, 2, 256), att.k_norm)).transpose(0, 1)
    v = att.v_proj(x).reshape(m, 2, 256).transpose(0, 1)
    kt, vt = torch.cat([keys, k], 1), torch.cat([values, v], 1)
    prob = (torch.matmul(q * 0.25, kt.transpose(1, 2) * 0.25) + mask).softmax(-1)
    y = torch.matmul(prob, vt).reshape(2, m, 4, 256).transpose(0, 1).reshape(m, 8, 256)
    return att.o_proj((y * gate.sigmoid()).reshape(1, m, 2048)), k, v


class VerifyBlock(base.Decoder):
    def forward(self, hidden, conv, recurrent, keys, values, cosine, sine, mask, active=None):
        histories, states = [], []
        for i, layer in enumerate(self.layers):
            x = base.rms(hidden, layer.input_layernorm)
            if i < 3:
                y, c, s = delta_block(layer.linear_attn, x, conv[i : i + 1], recurrent[i], active)
                histories.append(c)
                states.append(s)
            else:
                y, k, v = attention_block(layer.self_attn, x, keys, values, cosine, sine, mask)
            hidden = hidden + y
            hidden = hidden + layer.mlp(base.rms(hidden, layer.post_attention_layernorm))
        if self.final is not None:
            hidden = base.rms(hidden, self.final)
        # Only verification needs a snapshot per possible accepted prefix.
        return hidden, torch.cat(histories), torch.cat(states), k, v


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5DecoderLayer, Qwen3_5RMSNorm

        tc = copy.deepcopy(base.config.text_config)
        tc.layer_types = ["full_attention"]
        self.layers = nn.ModuleList([Qwen3_5DecoderLayer(tc, 0)])
        self.fc = nn.Linear(4096, 2048, bias=False)
        for name in ("norm", "pre_fc_norm_hidden", "pre_fc_norm_embedding"):
            setattr(self, name, Qwen3_5RMSNorm(2048, eps=tc.rms_norm_eps))
        base.load(self, "mtp.")

    def inputs(self, embedding, hidden):
        x = self.fc(
            torch.cat((base.rms(embedding, self.pre_fc_norm_embedding), base.rms(hidden, self.pre_fc_norm_hidden)), -1)
        )
        return x

    def forward(self, embedding, hidden, keys, values, cosine, sine, mask):
        x = self.inputs(embedding, hidden)
        layer = self.layers[0]
        y, k, v = attention_block(layer.self_attn, base.rms(x, layer.input_layernorm), keys, values, cosine, sine, mask)
        x = x + y
        x = x + layer.mlp(base.rms(x, layer.post_attention_layernorm))
        return base.rms(x, self.norm), k, v


def phase_mask(t, m):
    phase = torch.arange(t, t + m).reshape(m, 1, 1) / (1e7 ** (torch.arange(32) / 32))
    mask = torch.full((1, m * 4, CAPACITY + m), -10000.0)
    mask[:, :, :t] = 0
    for i in range(m):
        mask[:, i * 4 : i * 4 + 4, CAPACITY : CAPACITY + i + 1] = 0
    return phase.cos(), phase.sin(), mask


def target(index, m, hf):
    model = VerifyBlock(4 * index).eval()
    hidden = hf["hidden"]
    conv = torch.zeros(3, 3, 6144)
    states = torch.zeros(3, 16, 128, 128)
    keys = torch.zeros(2, CAPACITY, 256)
    values = torch.zeros_like(keys)
    results = []
    length = len(hf["ids"][0])
    if not 1 <= length <= CAPACITY or m not in (1, 4, CHUNK):
        raise ValueError("Invalid calibration length or block size")
    for t in range(0, length, m):
        x = hidden[4 * index][:, t : t + m]
        take = x.shape[1]
        if take != m:
            x = nn.functional.pad(x, (0, 0, 0, m - take))
        last = x, conv, states, keys.clone(), values.clone(), *phase_mask(t, m)
        if m == CHUNK:
            active = torch.zeros(m, 16, 1, 1)
            active[:take] = 1
            last = (*last, active)
        y, histories, snapshots, k, v = model(*last)
        if m == CHUNK:
            conv, states = histories[:, take : take + 3], snapshots
        else:
            conv, states = histories[take - 1 :: m], snapshots[take - 1 :: m]
        keys[:, t : t + take], values[:, t : t + take] = k[:, :take], v[:, :take]
        results.append(y[:, :take])
    ref = hidden[4 * index + 4]
    err = float((torch.cat(results, 1) - ref).norm() / ref.norm())
    print("HF recurrence", index, m, err, flush=True)
    if not err < 0.001:
        raise ValueError("Causal block differs from HF")
    return model, [last], INPUTS + (["active"] if m == CHUNK else []), OUTPUTS


def predictor(hf):
    keys = torch.zeros(2, CAPACITY, 256)
    sample = (hf["hidden"][0][:, 1:2], hf["hidden"][-1][:, :1], keys, keys.clone(), *phase_mask(0, 1))
    return Predictor().eval(), [sample], ["embedding", "hidden", *INPUTS[3:]], ["result", "key_next", "value_next"]


class PredictorPrefill(Predictor):
    """Only the K and V projections of the sole MTP layer survive teacher forcing."""

    def forward(self, embedding, hidden, cosine, sine):
        layer = self.layers[0]
        x = base.rms(self.inputs(embedding, hidden), layer.input_layernorm)
        att = layer.self_attn
        k = base.rms(att.k_proj(x).reshape(CHUNK, 2, 256), att.k_norm)
        a, b, tail = torch.split(k, [32, 32, 192], dim=-1)
        c, s = torch.cat([cosine] * 2, 1), torch.cat([sine] * 2, 1)
        k = torch.cat((a * c - b * s, b * c + a * s, tail), -1)
        return k.transpose(0, 1), att.v_proj(x).reshape(CHUNK, 2, 256).transpose(0, 1)


def predictor_prefill(hf):
    model = PredictorPrefill().eval()
    sample = (hf["hidden"][0][:, 1 : CHUNK + 1], hf["hidden"][-1][:, :CHUNK], *phase_mask(1, CHUNK)[:2])
    ref = predictor(hf)[0]
    cache = torch.zeros(2, CAPACITY, 256)
    expected = ref(*sample[:2], cache, cache, *phase_mask(1, CHUNK))[1:]
    for result, golden in zip(model(*sample), expected):
        torch.testing.assert_close(result, golden)
    return model, [sample], ["embedding", "hidden", "cosine", "sine"], ["key_next", "value_next"]
