"""ONNX graph construction, ORT optimization diffing, and partitioning simulations."""

from __future__ import annotations

import math
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper, shape_inference

ONNX_IR_VERSION = 9
ONNX_OPSET_VERSION = 17


def _finalize_and_save(model: onnx.ModelProto, output_path: Path) -> Path:
    model.ir_version = ONNX_IR_VERSION
    inferred = shape_inference.infer_shapes(model)
    onnx.checker.check_model(inferred)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(inferred, str(output_path))
    return output_path


def build_mobile_conv_onnx(output_path: Path, seed: int = 42) -> Path:
    """Build a 3-stage Conv+BatchNorm+Relu mobile vision classifier (IR=9, opset=17)."""
    rng = np.random.default_rng(seed)
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []

    channels = [3, 16, 32, 32]
    prev = "input"
    for idx in range(len(channels) - 1):
        c_in, c_out = channels[idx], channels[idx + 1]
        stride = 2 if idx < 2 else 1
        w = rng.normal(0.0, math.sqrt(2.0 / (c_in * 9)), size=(c_out, c_in, 3, 3)).astype(
            np.float32
        )
        b = np.zeros((c_out,), dtype=np.float32)
        gamma = rng.uniform(0.8, 1.2, size=(c_out,)).astype(np.float32)
        beta = rng.normal(0.0, 0.05, size=(c_out,)).astype(np.float32)
        mean = rng.normal(0.0, 0.1, size=(c_out,)).astype(np.float32)
        var = rng.uniform(0.5, 1.5, size=(c_out,)).astype(np.float32)

        w_n, b_n = f"conv{idx}_w", f"conv{idx}_b"
        g_n, bt_n, m_n, v_n = f"bn{idx}_g", f"bn{idx}_b", f"bn{idx}_m", f"bn{idx}_v"
        initializers.extend(
            [
                numpy_helper.from_array(w, w_n),
                numpy_helper.from_array(b, b_n),
                numpy_helper.from_array(gamma, g_n),
                numpy_helper.from_array(beta, bt_n),
                numpy_helper.from_array(mean, m_n),
                numpy_helper.from_array(var, v_n),
            ]
        )

        conv_out = f"conv{idx}_out"
        bn_out = f"bn{idx}_out"
        relu_out = f"relu{idx}_out"
        nodes.append(
            helper.make_node(
                "Conv",
                inputs=[prev, w_n, b_n],
                outputs=[conv_out],
                kernel_shape=[3, 3],
                strides=[stride, stride],
                pads=[1, 1, 1, 1],
                name=f"Conv_{idx}",
            )
        )
        nodes.append(
            helper.make_node(
                "BatchNormalization",
                inputs=[conv_out, g_n, bt_n, m_n, v_n],
                outputs=[bn_out],
                epsilon=1e-5,
                name=f"BN_{idx}",
            )
        )
        nodes.append(
            helper.make_node("Relu", inputs=[bn_out], outputs=[relu_out], name=f"ReLU_{idx}")
        )
        prev = relu_out

    nodes.append(helper.make_node("GlobalAveragePool", inputs=[prev], outputs=["gap"], name="GAP"))
    nodes.append(helper.make_node("Flatten", inputs=["gap"], outputs=["flat"], axis=1, name="Flat"))

    fc_w = rng.normal(0.0, math.sqrt(2.0 / 32), size=(4, 32)).astype(np.float32)
    fc_b = rng.normal(0.0, 0.05, size=(4,)).astype(np.float32)
    initializers.extend(
        [numpy_helper.from_array(fc_w, "fc_w"), numpy_helper.from_array(fc_b, "fc_b")]
    )
    nodes.append(
        helper.make_node(
            "Gemm",
            inputs=["flat", "fc_w", "fc_b"],
            outputs=["logits"],
            transB=1,
            name="Classifier",
        )
    )

    graph = helper.make_graph(
        nodes=nodes,
        name="mobile_conv_net",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 3, 32, 32])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, 4])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET_VERSION)])
    return _finalize_and_save(model, output_path)


def build_smol_mlp_onnx(
    output_path: Path,
    input_dim: int = 64,
    hidden_dim: int = 128,
    num_classes: int = 8,
    seed: int = 42,
) -> Path:
    """Build a deterministic 3-layer MatMul+Add+ReLU smol MLP classifier (IR=9, opset=17)."""
    rng = np.random.default_rng(seed)
    dims = [(input_dim, hidden_dim), (hidden_dim, hidden_dim), (hidden_dim, num_classes)]
    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = []
    prev = "input"

    for idx, (d_in, d_out) in enumerate(dims):
        w = rng.normal(0.0, math.sqrt(2.0 / d_in), size=(d_in, d_out)).astype(np.float32)
        if idx == 0:
            # Mild channel scaling to mimic non-uniform feature variance before quantization.
            scale = np.ones((d_in, 1), dtype=np.float32)
            scale[0, 0] = 3.0
            scale[1, 0] = 2.5
            w = w * scale
        b = rng.normal(0.0, 0.05, size=(d_out,)).astype(np.float32)
        w_n, b_n = f"w{idx}", f"b{idx}"
        initializers.extend([numpy_helper.from_array(w, w_n), numpy_helper.from_array(b, b_n)])
        mm_out = f"mm{idx}"
        add_out = "logits" if idx == len(dims) - 1 else f"add{idx}"
        nodes.append(
            helper.make_node("MatMul", inputs=[prev, w_n], outputs=[mm_out], name=f"MM_{idx}")
        )
        nodes.append(
            helper.make_node("Add", inputs=[mm_out, b_n], outputs=[add_out], name=f"Add_{idx}")
        )
        if idx < len(dims) - 1:
            relu_out = f"relu{idx}"
            nodes.append(
                helper.make_node("Relu", inputs=[add_out], outputs=[relu_out], name=f"ReLU_{idx}")
            )
            prev = relu_out
        else:
            prev = add_out

    graph = helper.make_graph(
        nodes=nodes,
        name="smol_mlp_head",
        inputs=[helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, input_dim])],
        outputs=[helper.make_tensor_value_info("logits", TensorProto.FLOAT, [1, num_classes])],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET_VERSION)])
    return _finalize_and_save(model, output_path)


def inspect_onnx_graph(onnx_path: Path) -> dict[str, object]:
    """Summarize nodes, op counts, initializers, parameter count, and byte size."""
    model = onnx.load(str(onnx_path))
    op_counts = dict(sorted(Counter(node.op_type for node in model.graph.node).items()))
    total_params = int(sum(math.prod(init.dims) for init in model.graph.initializer))
    return {
        "num_nodes": len(model.graph.node),
        "op_counts": op_counts,
        "num_initializers": len(model.graph.initializer),
        "total_params": total_params,
        "file_bytes": onnx_path.stat().st_size,
    }


def optimize_and_compare_ort(
    onnx_path: Path,
    out_dir: Path,
    sample_input: np.ndarray,
) -> list[dict[str, object]]:
    """Compare ORT graph optimization levels and verify numerical output parity."""
    out_dir.mkdir(parents=True, exist_ok=True)
    levels = [
        ("DISABLE_ALL", ort.GraphOptimizationLevel.ORT_DISABLE_ALL),
        ("ENABLE_BASIC", ort.GraphOptimizationLevel.ORT_ENABLE_BASIC),
        ("ENABLE_ALL", ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
    ]

    ref_output: np.ndarray | None = None
    results: list[dict[str, object]] = []
    for label, level in levels:
        opt_path = out_dir / f"{onnx_path.stem}.{label.lower()}.onnx"
        opts = ort.SessionOptions()
        opts.graph_optimization_level = level
        opts.optimized_model_filepath = str(opt_path)
        sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        input_name = sess.get_inputs()[0].name
        out = sess.run(None, {input_name: sample_input})[0]
        if ref_output is None:
            ref_output = out
        max_abs_diff = float(np.max(np.abs(out - ref_output)))
        info = inspect_onnx_graph(opt_path)
        results.append(
            {
                "level": label,
                "num_nodes": info["num_nodes"],
                "op_counts": info["op_counts"],
                "file_kb": round(int(info["file_bytes"]) / 1024.0, 2),
                "max_abs_diff": max_abs_diff,
                "optimized_path": str(opt_path),
            }
        )
    return results


def simulate_partition_fragmentation(
    num_layers: int,
    fallback_indices: list[int],
    activation_bytes: int,
    transfer_bw_gbps: float = 25.0,
    per_boundary_sync_us: float = 120.0,
) -> dict[str, float | int]:
    """Model latency penalty when unsupported ops split an NPU graph into CPU islands."""
    if num_layers <= 0:
        raise ValueError("num_layers must be positive")
    if activation_bytes < 0:
        raise ValueError("activation_bytes must be non-negative")
    if transfer_bw_gbps <= 0:
        raise ValueError("transfer_bw_gbps must be positive")
    if per_boundary_sync_us < 0:
        raise ValueError("per_boundary_sync_us must be non-negative")

    valid_fallbacks = sorted({i for i in fallback_indices if 0 <= i < num_layers})
    cpu_layers = len(valid_fallbacks)
    npu_layers = num_layers - cpu_layers
    npu_offload_pct = round((npu_layers / float(num_layers)) * 100.0, 1)

    if not valid_fallbacks or cpu_layers == num_layers:
        return {
            "num_partitions": 1,
            "num_transitions": 0,
            "npu_layers": npu_layers,
            "cpu_fallback_layers": cpu_layers,
            "npu_offload_pct": npu_offload_pct,
            "transfer_ms": 0.0,
            "sync_ms": 0.0,
            "total_overhead_ms": 0.0,
        }

    # Each contiguous CPU fallback island creates up to two transitions (NPU->CPU, CPU->NPU).
    prev = -2
    transitions = 0
    for idx in valid_fallbacks:
        if idx != prev + 1 and idx > 0:
            transitions += 1
        prev = idx
    for pos, idx in enumerate(valid_fallbacks):
        is_end_of_island = pos == len(valid_fallbacks) - 1 or valid_fallbacks[pos + 1] != idx + 1
        if is_end_of_island and idx < num_layers - 1:
            transitions += 1

    num_partitions = 1 + transitions
    transfer_sec = (transitions * activation_bytes) / (transfer_bw_gbps * 1e9)
    sync_sec = transitions * (per_boundary_sync_us * 1e-6)
    return {
        "num_partitions": num_partitions,
        "num_transitions": transitions,
        "npu_layers": npu_layers,
        "cpu_fallback_layers": cpu_layers,
        "npu_offload_pct": npu_offload_pct,
        "transfer_ms": round(transfer_sec * 1e3, 4),
        "sync_ms": round(sync_sec * 1e3, 4),
        "total_overhead_ms": round((transfer_sec + sync_sec) * 1e3, 4),
    }


def compute_mmap_page_alignment(size_bytes: int, page_size: int = 16384) -> dict[str, int | float]:
    """Compute aligned mmap size and internal page-tail waste for 4 KB vs 16 KB pages."""
    if size_bytes < 0 or page_size <= 0:
        raise ValueError("Invalid size_bytes or page_size")
    pages = math.ceil(size_bytes / page_size) if size_bytes > 0 else 0
    aligned = pages * page_size
    waste = aligned - size_bytes
    return {
        "size_bytes": size_bytes,
        "page_size": page_size,
        "num_pages": pages,
        "aligned_bytes": aligned,
        "waste_bytes": waste,
        "waste_pct": round((waste / aligned) * 100.0, 4) if aligned > 0 else 0.0,
    }
