"""Fuse the exact Qwen row normalization pattern in W4A16 device graphs only."""
import re
from collections import Counter

import numpy as np
from onnx import helper as h, numpy_helper as nh

NORMS = ("X90RmsNorm", "X90UnitNorm", "X90LayerNorm")


def compiled_norms(folder):
    # OMG sometimes emits the default name (x90_rms_norm) instead of te_*.
    log = (folder / "omg.log").read_text(errors="replace")
    for kind, rows, width, name in sorted(set(re.findall(r"X90_NORM (\w+) (\d+) (\d+) (\w+)", log))):
        yield kind, int(rows), int(width), folder / "kernel_meta" / (name + ".o")


def fuse_norms(graph):
    params = {t.name: nh.to_array(t) for t in graph.initializer if np.prod(t.dims) <= 2048}
    nodes = {v: n for n in graph.node for v in n.output}
    uses = Counter(v for n in graph.node for v in n.input)
    uses.update(t.name for t in graph.output)
    replace, discard = {}, set()

    def source(key, op):
        node = nodes.get(key)
        if node is None or node.op_type != op or len(node.output) != 1:
            raise ValueError(f"Unexpected {op} input in X90 normalization at {key}")
        return node

    for node in graph.node:
        if node.op_type != "Mul" or node.input[1] not in nodes or nodes[node.input[1]].op_type != "Pow":
            continue
        flat, power = node.input
        inv = nodes[power]
        if not np.array_equal(params.get(inv.input[1]), np.float32(-0.5)):
            continue
        add = source(inv.input[0], "Add")
        mm = source(add.input[0], "MatMul")
        square = source(mm.input[0], "Mul")
        reshape = source(flat, "Reshape")
        coef = params[mm.input[1]]
        width = len(coef)
        if (list(square.input) != [flat, flat] or coef.shape != (width, 1)
                or width not in (128, 256, 1024, 2048)
                or not np.array_equal(params[reshape.input[1]], [-1, width])
                or not np.array_equal(params[add.input[1]], np.float32(1e-6))):
            raise ValueError(f"Unsupported normalization at {node.name}")
        op = "X90UnitNorm" if (coef == 1).all() else "X90RmsNorm"
        if op == "X90RmsNorm" and not (coef == 1.0 / width).all():
            raise ValueError(f"Non-uniform RMS reduction at {node.name}")
        chain = [square, mm, add, inv]
        if width == 1024:
            center = source(reshape.input[0], "Sub")
            mean = source(center.input[1], "MatMul")
            if (center.input[0] != mean.input[0] or op != "X90RmsNorm"
                    or not np.array_equal(params[mean.input[1]], coef) or uses[flat] != 3):
                raise ValueError(f"Unexpected visual centering at {node.name}")
            reshape.input[0] = center.input[0]
            op = "X90LayerNorm"
            chain += [center, mean]
        for part in chain:
            if uses[part.output[0]] != 1:
                raise ValueError(f"Shared normalization intermediate at {part.name}")
            discard.add(part.output[0])
        key = node.output[0]
        name = f"x90_norm_{len(replace)}"
        replace[key] = [
            h.make_node("Cast", [flat], [name + "_input"], name=name + "_cast", to=10),
            h.make_node(op, [name + "_input"], [name + "_result"], name=name),
            h.make_node("Cast", [name + "_result"], [key], name=node.name, to=1),
        ]
    new = [op for n in graph.node if n.output[0] not in discard for op in replace.get(n.output[0], [n])]
    used = {key for n in new for key in n.input} | {t.name for t in graph.output}
    if any(n.op_type == "MatMul" and n.input[1] in params and params[n.input[1]].shape[-1:] == (1,) for n in new):
        raise ValueError("Unlowered constant normalization column")
    if replace:
        del graph.node[:]
        graph.node.extend(new)
        for i in reversed(range(len(graph.initializer))):
            if graph.initializer[i].name not in used:
                del graph.initializer[i]
    return len(replace)


def normalize_before_query_slice(graph):
    """Give the RMS kernel dense 256-wide rows, preserving the original gate."""
    nodes = {v: n for n in graph.node for v in n.output}
    uses = Counter(v for n in graph.node for v in n.input)
    uses.update(t.name for t in graph.output)
    params = {t.name: nh.to_array(t) for t in graph.initializer if np.prod(t.dims) <= 8}
    remove, after = set(), {}
    for op in graph.node:
        if op.op_type != "X90RmsNorm":
            continue
        cast = nodes[op.input[0]]
        flat = nodes[cast.input[0]]
        query = nodes.get(flat.input[0])
        if query is None or query.op_type != "Slice":
            continue
        heads = nodes[query.input[0]]
        dims = params.get(heads.input[1]) if heads.op_type == "Reshape" else None
        out, = [n for n in graph.node if op.output[0] in n.input]
        if (dims is None or dims.shape != (3,) or list(dims[1:]) != [8, 512]
                or len(query.input) != 4 or not all(np.array_equal(params.get(k), [v])
                                                     for k, v in zip(query.input[1:], (0, 256, -1)))
                or flat.op_type != "Reshape" or not np.array_equal(params.get(flat.input[1]), [-1, 256])
                or cast.op_type != "Cast" or out.op_type != "Cast"
                or any(uses[n.output[0]] != 1 for n in (query, flat, cast, op))):
            raise ValueError(f"Unexpected sliced RMS input at {op.name}")

        # A direct Slice -> Reshape -> custom op gives OMG an empty kernel
        # name. Normalize Q and gate as separate rows, select only normalized Q.
        # The sibling gate slice still consumes the unmodified projection.
        flat.input[0] = heads.output[0]
        remove.add(query.output[0])
        result = out.output[0]
        out.output[0] = op.name + "_pairs"
        query.input[0] = op.name + "_heads"
        after[out.output[0]] = [
            h.make_node("Reshape", [out.output[0], heads.input[1]], [query.input[0]], name=op.name + "_restore"),
            query,
            h.make_node("Reshape", [query.output[0], flat.input[1]], [result], name=op.name + "_query"),
        ]
    if after:
        new = []
        for node in graph.node:
            if node.output[0] not in remove:
                new.append(node)
                new.extend(after.get(node.output[0], ()))
        del graph.node[:]
        graph.node.extend(new)
    return len(after)


def validate_norm_dispatch(folder):
    # OMG can report success and include a valid standalone ELF even when
    # the graph task has no kernel name. Check dispatch before packaging.
    log = (folder / "omg.log").read_text(errors="replace")
    failed = re.search(r"(?:node=\[x90_norm_\d+\], kernel=\[\]|Node\[x90_norm_\d+\] input name num:"
                       r"|Failed to get input desc json of op\[x90_norm_\d+\])", log)
    if failed:
        raise ValueError(f"Invalid X90 normalization dispatch in {folder}: {failed[0]}")
    for kind, _, _, binary in compiled_norms(folder):
        if not binary.stem.startswith("te_" + kind.lower() + "_"):
            raise ValueError(f"Missing generated name for {kind} in {folder}: {binary.name}")
