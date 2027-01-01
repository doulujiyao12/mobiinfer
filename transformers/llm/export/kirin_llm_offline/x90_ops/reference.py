"""Group-64 affine W4. Keep mathematical reference independent of physical packing."""
import numpy as np


def validate(x, w):
    if w.ndim != 2:
        raise ValueError("Expected an N by K matrix")
    n, k = w.shape
    if x.ndim not in (1, 2) or x.shape[-1] != k or not 1 <= np.atleast_2d(x).shape[0] <= 8:
        raise ValueError("Expected one to eight tokens with matching K")
    if x.dtype != np.float16 or not 0 < k <= 2048 or k % 64 or n <= 0:
        raise ValueError("Expected FP16 tokens and K divisible by 64 in [64, 2048]")
    if not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError("Non-finite input")


def quantize(w, refine=False):
    # Match qwen35_x90.portable's grid. Only the stored scale is rounded to FP16.
    groups = w.astype(np.float32, copy=False).reshape(len(w), -1, 64)
    lo = np.minimum(groups.min(axis=-1), 0)
    hi = np.maximum(groups.max(axis=-1), 0)
    step = np.maximum((hi - lo) / 15, 1e-7)
    zero = np.rint(-lo / step)
    unsigned = np.rint(groups / step[..., None] + zero[..., None]).clip(0, 15)
    scale = step.astype(np.float16)
    if not np.isfinite(scale).all():
        raise ValueError("Group scale overflows FP16")
    if refine:
        # Alternate nearest codes and least-squares step sizes at a fixed zero point.
        # Score the actual rounded scale and retain the baseline if a group gets worse.
        centered = unsigned - zero[..., None]
        best = np.square(groups - centered * scale[..., None]).sum(axis=-1)
        for _ in range(6):
            numerator = (groups * centered).sum(axis=-1)
            denominator = np.square(centered).sum(axis=-1)
            candidate = np.clip(numerator / np.maximum(denominator, 1), 1e-7, 65504).astype(np.float16)
            code = np.rint(groups / candidate[..., None] + zero[..., None]).clip(0, 15)
            centered = code - zero[..., None]
            loss = np.square(groups - centered * candidate[..., None]).sum(axis=-1)
            better = loss < best
            if not better.any():
                break
            unsigned[better] = code[better]
            scale[better] = candidate[better]
            best[better] = loss[better]
    return unsigned.astype(np.int8) - 8, scale, (8 - zero).astype(np.float16)


def pack(q, scale, correction, bits):
    tile = {8: 256, 16: 64}[bits]
    n, groups, _ = q.shape
    if n % tile:
        raise ValueError(f"W4A{bits} requires N divisible by {tile}")
    rows = q.reshape(-1, tile, groups, 64).transpose(0, 2, 1, 3)
    if bits == 16:
        rows = rows.reshape(-1, tile, 8, 8).transpose(0, 2, 1, 3)
    packed = (rows[..., ::2] & 15) | ((rows[..., 1::2] & 15) << 4)
    metadata = np.stack((scale, correction)).reshape(2, -1, tile, groups).transpose(1, 3, 0, 2)
    return packed.view(np.uint8).flatten(), metadata.flatten()


def golden(x, q, scale, correction, bits):
    a = x.astype(np.float32).reshape(*x.shape[:-1], -1, 64)
    if bits == 8:
        maximum = np.maximum(np.abs(a).max(axis=-1, keepdims=True), 1e-10)
        a = np.rint((a * 127) / maximum).astype(np.float64) * (maximum * np.float32(1 / 127))
    # Independent FP64 dot products on unpacked, zero-point corrected weights.
    dot = np.einsum("...gk,ngk->...ng", a.astype(np.float64), q.astype(np.float32) + correction[..., None])
    y = (dot * scale).sum(axis=-1)
    if not np.isfinite(y.astype(np.float16)).all():
        raise ValueError("Output cannot be represented in FP16")
    return y


def metrics(actual, reference):
    ref = reference.astype(np.float64).ravel()
    value = actual.astype(np.float64).ravel()
    diff = value - ref
    a, b = np.linalg.norm(value), np.linalg.norm(ref)
    return dict(relative_l2=float(np.linalg.norm(diff) / max(b, 1e-12)), max_abs=float(np.max(abs(diff))),
                cosine=float(np.clip(value @ ref / (a * b), -1, 1)) if a and b else None)


def check(y, ref, original):
    if y.shape != ref.shape or original.shape != ref.shape or not np.isfinite(y).all():
        raise RuntimeError("Invalid simulated output")
    rounded = ref.astype(np.float16)
    error = metrics(y, rounded)
    # FP32 fused operations and reduction order can move a result across an FP16 midpoint.
    tolerance = np.abs(ref) * 1.1e-3 + 1e-6 * np.maximum(1, np.max(abs(ref), axis=-1, keepdims=True))
    errors = [metrics(a, b)["relative_l2"] for a, b in zip(np.atleast_2d(y), np.atleast_2d(rounded))]
    if max(errors) > 1e-4 or np.any(abs(y - ref) > tolerance):
        raise RuntimeError(f"Numerical gate failed, per-row relative L2 {errors}, overall {error}")
    return dict(row_relative_l2=errors, fp16_exact=int(np.count_nonzero(y == rounded)), vs_rounded=error, vs_quantized=metrics(y, ref),
                quantization=metrics(ref, original), vs_original=metrics(y, original))
