import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

from stream_states import pack_step


class PackedStatesTest(unittest.TestCase):
    def test_preserves_state_order_shapes_and_values(self):
        # More than ten outputs reproduce the Windows provider's naming boundary.
        shapes = [[1], [1], [1], [1], [2, 1], [1, 3], [4], [2, 2], [5], [3, 2], [7]]
        types = [TensorProto.FLOAT, *([TensorProto.INT64] * 3), *([TensorProto.FLOAT] * 7)]
        inputs, outputs, nodes, feed = [], [], [], {}
        for i, (shape, dtype) in enumerate(zip(shapes, types, strict=True)):
            name, out = f"input_{i}", f"output_{i}"
            inputs.append(helper.make_tensor_value_info(name, dtype, shape))
            outputs.append(helper.make_tensor_value_info(out, dtype, shape))
            nodes.append(helper.make_node("Add", [name, name], [out]))
            element = np.int64 if dtype == TensorProto.INT64 else np.float32
            feed[name] = (np.arange(np.prod(shape), dtype=element) + i).reshape(shape)
        model = helper.make_model(helper.make_graph(nodes, "step", inputs, outputs),
                                  opset_imports=[helper.make_opsetid("", 17)])
        with tempfile.TemporaryDirectory() as tmp:
            source, packed = Path(tmp) / "step.onnx", Path(tmp) / "step_packed.onnx"
            onnx.save(model, source)
            pack_step(source, packed)
            onnx.checker.check_model(str(packed))
            expected = ReferenceEvaluator(model).run(None, feed)
            packed_feed = {name: feed[name] for name in list(feed)[:4]}
            packed_feed["input_4"] = np.concatenate([value.ravel() for value in list(feed.values())[4:]])
            actual = ReferenceEvaluator(str(packed)).run(None, packed_feed)
            for value, reference in zip(actual[:4], expected[:4], strict=True):
                np.testing.assert_array_equal(value, reference)
            np.testing.assert_array_equal(actual[4], np.concatenate([value.ravel() for value in expected[4:]]))


if __name__ == "__main__":
    unittest.main()
