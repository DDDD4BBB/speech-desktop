"""Pack the recurrent float states of a GigaAM streaming step into one ONNX port."""
from math import prod

import onnx
from onnx import TensorProto, helper


def pack_step(source, destination):
    model = onnx.load(source)
    graph = model.graph
    states = list(graph.input[4:])
    outputs = list(graph.output[4:])
    if len(states) != len(outputs) or not states:
        raise ValueError(f"Unexpected streaming state ports: {source}")

    # input_4 becomes the packed buffer. Rename the old tensor before defining it again.
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "input_4":
                node.input[i] = "speech_state_4"
    prefix = []
    suffix = []
    chunks = []
    flattened = []
    sizes = []
    graph.initializer.append(helper.make_tensor("speech_flat", TensorProto.INT64, [1], [-1]))
    for index, (state, output) in enumerate(zip(states, outputs, strict=True), 4):
        shape = [dim.dim_value for dim in state.type.tensor_type.shape.dim]
        if (state.type.tensor_type.elem_type != TensorProto.FLOAT
                or output.type.tensor_type.elem_type != TensorProto.FLOAT
                or state.name != f"input_{index}" or not shape or min(shape) <= 0):
            raise ValueError(f"Unsupported state {state.name} in {source}")
        sizes.append(prod(shape))
        size_name = f"speech_shape_{index}"
        graph.initializer.append(helper.make_tensor(size_name, TensorProto.INT64, [len(shape)], shape))
        chunks.append(f"speech_slice_{index}")
        name = state.name if index != 4 else "speech_state_4"
        prefix.append(helper.make_node("Reshape", [chunks[-1], size_name], [name]))
        flattened.append(f"speech_flat_{index}")
        suffix.append(helper.make_node("Reshape", [output.name, "speech_flat"], [flattened[-1]]))

    graph.initializer.append(helper.make_tensor("speech_sizes", TensorProto.INT64, [len(sizes)], sizes))
    prefix.insert(0, helper.make_node("Split", ["input_4", "speech_sizes"], chunks, axis=0))
    suffix.append(helper.make_node("Concat", flattened, ["speech_next_state"], axis=0))
    original = list(graph.node)
    del graph.node[:]
    graph.node.extend([*prefix, *original, *suffix])
    del graph.input[4:]
    del graph.output[4:]
    graph.input.append(helper.make_tensor_value_info("input_4", TensorProto.FLOAT, [sum(sizes)]))
    graph.output.append(helper.make_tensor_value_info("speech_next_state", TensorProto.FLOAT, [sum(sizes)]))
    onnx.save(model, destination)
