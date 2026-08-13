"""Fold DequantizeLinear(int8_weight, scale, zero_point) nodes into plain
float32 Conv weight initializers.

tf2onnx's conversion of the hybrid-quantized DS-CNN KWS TFLite model
produces 5 DequantizeLinear nodes feeding directly into Conv weight
inputs. Since the int8 weights, scale, and zero_point are all static
initializers (not runtime tensors), this is pure constant folding:

    float_weight = (int8_weight.astype(float32) - zero_point) * scale

This script performs that folding explicitly, replaces each Conv's
weight input with the resulting float32 initializer, and removes the
now-unused DequantizeLinear nodes (and their now-unused int8/scale/
zero_point initializers), producing a graph with only plain float32
Conv weights -- no quantization ops left at all.
"""
import numpy as np
import onnx
from onnx import numpy_helper

INPUT_MODEL = "ds_cnn_kws.onnx"
OUTPUT_MODEL = "ds_cnn_kws_folded.onnx"


def main():
    model = onnx.load(INPUT_MODEL)
    graph = model.graph

    initializers = {init.name: init for init in graph.initializer}

    dequant_nodes = [n for n in graph.node if n.op_type == "DequantizeLinear"]
    print(f"Found {len(dequant_nodes)} DequantizeLinear node(s) to fold.")

    # name -> new float32 TensorProto to add as initializer
    folded_initializers = {}
    nodes_to_remove = []
    initializer_names_to_remove = set()

    for node in dequant_nodes:
        x_name, scale_name, zp_name = node.input[0], node.input[1], node.input[2]
        out_name = node.output[0]

        x_init = initializers[x_name]
        scale_init = initializers[scale_name]
        zp_init = initializers.get(zp_name)

        x = numpy_helper.to_array(x_init).astype(np.float64)
        scale = numpy_helper.to_array(scale_init).astype(np.float64)
        zero_point = (
            numpy_helper.to_array(zp_init).astype(np.float64)
            if zp_init is not None
            else 0.0
        )

        folded = ((x - zero_point) * scale).astype(np.float32)

        folded_tensor = numpy_helper.from_array(folded, name=out_name)
        folded_initializers[out_name] = folded_tensor

        nodes_to_remove.append(node)
        initializer_names_to_remove.add(x_name)
        initializer_names_to_remove.add(scale_name)
        if zp_init is not None:
            initializer_names_to_remove.add(zp_name)

        print(
            f"  Folded '{node.name}': {x.shape} int8 -> float32 "
            f"(scale={scale.item() if scale.size == 1 else scale}, "
            f"zero_point={zero_point if np.isscalar(zero_point) else zero_point})"
        )

    # Remove the DequantizeLinear nodes
    for node in nodes_to_remove:
        graph.node.remove(node)

    # Remove now-unused int8/scale/zero_point initializers
    kept_initializers = [
        init for init in graph.initializer
        if init.name not in initializer_names_to_remove
    ]
    del graph.initializer[:]
    graph.initializer.extend(kept_initializers)

    # Add the new folded float32 initializers
    graph.initializer.extend(folded_initializers.values())

    onnx.checker.check_model(model)
    onnx.save(model, OUTPUT_MODEL)

    remaining_dequant = sum(
        1 for n in model.graph.node if n.op_type == "DequantizeLinear"
    )
    print(f"\nSaved folded model to {OUTPUT_MODEL}")
    print(f"Remaining DequantizeLinear nodes: {remaining_dequant}")

    conv_weight_dtypes = []
    inits_by_name = {i.name: i for i in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type == "Conv":
            w_name = node.input[1]
            if w_name in inits_by_name:
                conv_weight_dtypes.append(inits_by_name[w_name].data_type)
    print(f"Conv weight initializer dtypes (1=FLOAT): {conv_weight_dtypes}")


if __name__ == "__main__":
    main()
