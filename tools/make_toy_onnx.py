import onnx, numpy as np
from onnx import helper, TensorProto

def mlp(path="graphs/toy_mlp.onnx", N=1024):
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [N, N])
    W = np.random.randn(N, N).astype(np.float32) * (1.0 / (2*N))
    W_init = helper.make_tensor('W', TensorProto.FLOAT, [N, N], W.flatten())
    mat = helper.make_node('MatMul', ['x','W'], ['y'])
    relu = helper.make_node('Relu', ['y'], ['z'])
    z = helper.make_tensor_value_info('z', TensorProto.FLOAT, [N, N])
    g = helper.make_graph([mat, relu], 'toy_mlp', [x], [z], [W_init])
    m = helper.make_model(g, producer_name='zw-toy')
    onnx.save(m, path)

def conv(path="graphs/toy_conv.onnx", H=512, W=512):
    x = helper.make_tensor_value_info('x', TensorProto.FLOAT, [1,1,H,W])
    k = np.random.randn(1,1,3,3).astype(np.float32)
    W_init = helper.make_tensor('w', TensorProto.FLOAT, [1,1,3,3], k.flatten())
    conv = helper.make_node('Conv', ['x','w'], ['y'], pads=[1,1,1,1], strides=[1,1])
    relu = helper.make_node('Relu', ['y'], ['z'])
    z = helper.make_tensor_value_info('z', TensorProto.FLOAT, [1,1,H,W])
    g = helper.make_graph([conv,relu], 'toy_conv', [x], [z], [W_init])
    m = helper.make_model(g, producer_name='zw-toy')
    onnx.save(m, path)

if __name__ == "__main__":
    mlp()
    conv()
    print("Wrote graphs/toy_mlp.onnx and graphs/toy_conv.onnx")
