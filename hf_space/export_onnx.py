"""
Export the ConvNeXt-Tiny U-Net to ONNX for the browser app (ONNX Runtime Web).

The graph is the network plus the sigmoids: input x (B, 1, 256, 800) normalised, upscaled window ->
seg (B, 4, 256, 800) pixel probabilities, cls (B, 4) presence probabilities. Weights are stored as float16
(half the download) and cast to float32 inside the graph, so all arithmetic stays float32.

    python hf_space/export_onnx.py <weights.pth> <out.onnx>
"""
import sys

import numpy as np
import onnx
import torch
from onnx import helper, numpy_helper

sys.path.insert(0, __file__.rsplit("hf_space", 1)[0] + "hf_space")
import inference as inf  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]


class Wrapped(torch.nn.Module):
    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        s, c = self.net(x)
        return torch.sigmoid(s), torch.sigmoid(c)


net = inf.build_model()
state = torch.load(src, map_location="cpu", weights_only=True)
net.load_state_dict({k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}, strict=True)
model = Wrapped(net).eval()
x = torch.randn(1, 1, 64, 192)          # tiny trace input; height and width are dynamic
tmp = dst + ".fp32.onnx"
torch.onnx.export(model, (x,), tmp, input_names=["x"], output_names=["seg", "cls"], opset_version=17,
                  dynamic_axes={"x": {0: "batch", 2: "h", 3: "w"}, "seg": {0: "batch", 2: "h", 3: "w"}, "cls": {0: "batch"}}, dynamo=False)

# float32 initializers -> float16 storage + Cast back to float32 at the start of the graph
m = onnx.load(tmp)
g = m.graph
casts, new_inits = [], []
for init in list(g.initializer):
    if init.data_type == onnx.TensorProto.FLOAT and int(np.prod(init.dims)) >= 16:
        arr = numpy_helper.to_array(init)
        half = numpy_helper.from_array(arr.astype(np.float16), name=init.name + "__fp16")
        new_inits.append(half)
        casts.append(helper.make_node("Cast", [half.name], [init.name], to=onnx.TensorProto.FLOAT,
                                      name=init.name + "__cast"))
        g.initializer.remove(init)
g.initializer.extend(new_inits)
for node in reversed(casts):
    g.node.insert(0, node)
onnx.checker.check_model(m)
onnx.save(m, dst)
print(f"saved {dst}: {len(casts)} weight tensors stored as float16")
